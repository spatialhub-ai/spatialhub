"""GPU-resident image preprocessing via ONNX subgraphs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort

from spatialhub.core import blocks
from spatialhub.core.graph import GraphBuilder
from spatialhub.core.runtime import GraphOp
from spatialhub.core.tensor import DeviceTensor, as_device_tensor


class ImagePreprocessor(GraphOp):
    """Converts HWC/NHWC uint8 or float frames to normalized NCHW float16/float32 on GPU."""

    def __init__(
        self,
        *,
        channels: int = 3,
        mean: tuple[float, ...] | None = None,
        std: tuple[float, ...] | None = None,
        pixel_scale: float = 1.0 / 255.0,
        resize_hw: tuple[int, int] | None = None,
        resize_mode: Literal["resize", "letterbox"] = "resize",
        pad_to_multiple: int | None = None,
        pad_value: float = 0.0,
        input_dtype: np.dtype | type = np.uint8,
        output_dtype: np.dtype | type = np.float32,
        providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
        session_options: ort.SessionOptions | None = None,
        trt_cache_dir: str | Path | None = None,
        trt_fp16: bool = True,
    ) -> None:
        """Build an in-memory ONNX preprocessing subgraph bound through IOBindingRunner.

        Args:
            channels: Expected channel count in the input frame (default: 3).
            mean: Per-channel mean subtracted after scaling by `pixel_scale`.
                Defaults to zeros matching `channels`.
            std: Per-channel standard deviation dividing centered values.
                Defaults to ones matching `channels`.
            pixel_scale: Scalar applied to raw input values before subtracting `mean` (default: 1/255).
            resize_hw: Optional `(height, width)` target spatial size.
            resize_mode: `"resize"` for direct bilinear scaling or `"letterbox"` for
                aspect-preserving resize with symmetric constant padding (default: `"resize"`).
            pad_to_multiple: Optional positive integer; right/bottom pads output spatial
                dimensions up to the nearest multiple (e.g., `32` or `14`).
            pad_value: Constant fill value (in pre-normalization pixel scale) for letterbox
                or alignment padding (default: `0.0`).
            input_dtype: Expected input element dtype (`np.uint8`, `np.float16`, or `np.float32`).
            output_dtype: Output element dtype (`np.float32` or `np.float16`).
            providers: Execution provider specification forwarded to `resolve_execution_providers`.
            session_options: Optional custom ONNX Runtime SessionOptions.
            trt_cache_dir: Optional TensorRT engine cache directory.
            trt_fp16: Enable FP16 when TensorRT caching is configured.
        """
        # Validate channel count, resize options, and per-channel normalization vectors
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        if resize_mode not in ("resize", "letterbox"):
            raise ValueError(f"resize_mode must be 'resize' or 'letterbox', got {resize_mode!r}")

        ch = int(channels)
        resolved_mean = (0.0,) * ch if mean is None else tuple(float(v) for v in mean)
        resolved_std = (1.0,) * ch if std is None else tuple(float(v) for v in std)

        if len(resolved_mean) != ch or len(resolved_std) != ch:
            raise ValueError(
                f"mean and std must match channels={ch}, "
                f"got {len(resolved_mean)} and {len(resolved_std)}"
            )
        if any(s <= 0 for s in resolved_std):
            raise ValueError(f"std values must be positive, got {resolved_std}")

        # Validate supported input and output tensor element dtypes
        in_np_dtype = np.dtype(input_dtype)
        out_np_dtype = np.dtype(output_dtype)
        if in_np_dtype not in (np.dtype(np.uint8), np.dtype(np.float32), np.dtype(np.float16)):
            raise ValueError(f"Unsupported input_dtype {in_np_dtype}. Expected uint8, float16, or float32.")
        if out_np_dtype not in (np.dtype(np.float32), np.dtype(np.float16)):
            raise ValueError(f"Unsupported output_dtype {out_np_dtype}. Expected float32 or float16.")

        self._channels = ch
        self._input_dtype = in_np_dtype
        self._output_dtype = out_np_dtype
        self._resize_hw = (int(resize_hw[0]), int(resize_hw[1])) if resize_hw is not None else None
        self._resize_mode = resize_mode
        if self._resize_hw is not None and (self._resize_hw[0] <= 0 or self._resize_hw[1] <= 0):
            raise ValueError(f"resize_hw dimensions must be positive, got {self._resize_hw}")
        if resize_mode == "letterbox" and self._resize_hw is None:
            raise ValueError("resize_mode='letterbox' requires resize_hw to be specified.")
        if pad_to_multiple is not None and int(pad_to_multiple) <= 0:
            raise ValueError(f"pad_to_multiple must be positive, got {pad_to_multiple}")
        self._pad_to_multiple = int(pad_to_multiple) if pad_to_multiple is not None else None

        # Assemble the GPU ONNX preprocessing pipeline from composable GraphBuilder blocks
        gb = GraphBuilder("gpu_image_preprocessor")
        cur = gb.input("image_nhwc", in_np_dtype, ("N", "H", "W", ch))
        cur = blocks.transpose(gb, cur, (0, 3, 1, 2))
        cur = blocks.cast(gb, cur, out_np_dtype)
        if self._resize_hw is not None:
            if resize_mode == "resize":
                cur = blocks.resize(gb, cur, self._resize_hw)
            else:
                cur = blocks.letterbox(gb, cur, self._resize_hw, pad_value=pad_value)
        if self._pad_to_multiple is not None:
            cur = blocks.pad_to_multiple(gb, cur, self._pad_to_multiple, pad_value=pad_value)
        cur = blocks.normalize(gb, cur, mean=resolved_mean, std=resolved_std, scale=pixel_scale)

        super().__init__(
            gb.build({"image_nchw": cur}),
            providers=providers,
            session_options=session_options,
            trt_cache_dir=trt_cache_dir,
            trt_fp16=trt_fp16,
        )

    def run(
        self,
        image: DeviceTensor | np.ndarray,
        *,
        sync: bool = False,
    ) -> DeviceTensor:
        """Convert and normalize an `(H, W, C)` or `(N, H, W, C)` image to `(N, C, H, W)` on device.

        Args:
            image: Input `uint8` or float image array/`DeviceTensor` in HWC or NHWC layout.
            sync: Whether to synchronize device execution before returning.

        Returns:
            Preprocessed `(N, C, H_out, W_out)` `DeviceTensor` in `"nchw"` memory format.
        """
        # Promote single-frame (H, W, C) inputs to (1, H, W, C) without copying backing data
        dt = as_device_tensor(image, memory_format="hwc")
        if dt.ndim == 3:
            dt = dt.unsqueeze_batch()
        elif dt.ndim != 4:
            raise ValueError(f"Expected 3D (H, W, C) or 4D (N, H, W, C) image, got shape {dt.shape}")
        if dt.shape[-1] != self._channels:
            raise ValueError(f"Expected {self._channels} channels, got shape {dt.shape}")
        if dt.dtype != self._input_dtype:
            raise TypeError(f"Expected dtype {self._input_dtype}, got {dt.dtype}")

        out = self._runner.run({"image_nhwc": dt}, sync=sync)["image_nchw"]
        return out.view(out.shape, memory_format="nchw")


__all__ = [
    "ImagePreprocessor",
]

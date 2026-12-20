"""GPU-resident image preprocessing and dynamic ROI batching via ONNX subgraphs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort

from ._onnx_builder import (
    attr_float,
    attr_int,
    attr_ints,
    attr_str,
    build_onnx_model,
    make_initializer,
    make_node,
    make_value_info,
)
from .runtime import GraphOp, IOBindingRunner
from .tensor import DeviceTensor, as_device_tensor
from .view import Transform2D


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

        mean_arr = np.asarray(resolved_mean, dtype=np.float32).reshape(1, ch, 1, 1)
        std_arr = np.asarray(resolved_std, dtype=np.float32).reshape(1, ch, 1, 1)
        # fold pixel_scale / std and mean / std into one Mul + Sub pair
        scale_arr = (np.float32(pixel_scale) / std_arr).astype(out_np_dtype)
        bias_arr = (mean_arr / std_arr).astype(out_np_dtype)

        nodes: list[bytes] = []
        initializers: list[bytes] = [
            make_initializer("norm_scale", scale_arr),
            make_initializer("norm_bias", bias_arr),
        ]

        # NHWC -> NCHW
        nodes.append(
            make_node(
                "Transpose",
                ["image_nhwc"],
                ["image_nchw_raw"],
                [
                    attr_ints("perm", [0, 3, 1, 2]),
                ],
            )
        )
        cur_name = "image_nchw_raw"

        if in_np_dtype != out_np_dtype:
            cast_to = 10 if out_np_dtype == np.dtype(np.float16) else 1
            nodes.append(make_node("Cast", [cur_name], ["image_nchw_cast"], [attr_int("to", cast_to)]))
            cur_name = "image_nchw_cast"

        needs_pad_const = (resize_mode == "letterbox") or (self._pad_to_multiple is not None)
        if needs_pad_const:
            initializers.append(make_initializer("pad_const", np.array(pad_value, dtype=out_np_dtype)))

        if self._resize_hw is not None:
            out_h, out_w = self._resize_hw
            initializers.append(make_initializer("roi_empty", np.empty((0,), dtype=np.float32)))
            initializers.append(make_initializer("scales_empty", np.empty((0,), dtype=np.float32)))
            initializers.append(make_initializer("idx_0", np.array([0], dtype=np.int64)))
            initializers.append(make_initializer("idx_1", np.array([1], dtype=np.int64)))
            nodes.append(make_node("Shape", [cur_name], ["in_shape"]))
            nodes.append(make_node("Slice", ["in_shape", "idx_0", "idx_1"], ["batch_dim"]))

            if resize_mode == "resize":
                # keep batch dim dynamic by extracting N from input shape and concatenating with [C, out_h, out_w]
                initializers.append(make_initializer("chw_tail", np.array([ch, out_h, out_w], dtype=np.int64)))
                nodes.append(make_node("Concat", ["batch_dim", "chw_tail"], ["dyn_sizes"], [attr_int("axis", 0)]))
                nodes.append(
                    make_node(
                        "Resize",
                        [cur_name, "roi_empty", "scales_empty", "dyn_sizes"],
                        ["image_resized"],
                        [
                            attr_str("coordinate_transformation_mode", "half_pixel"),
                            attr_str("mode", "linear"),
                        ],
                    )
                )
                cur_name = "image_resized"
            else:
                initializers.append(make_initializer("idx_2", np.array([2], dtype=np.int64)))
                initializers.append(make_initializer("idx_4", np.array([4], dtype=np.int64)))
                initializers.append(make_initializer("dst_hw_f32", np.array([out_h, out_w], dtype=np.float32)))
                initializers.append(make_initializer("dst_hw_i64", np.array([out_h, out_w], dtype=np.int64)))
                initializers.append(make_initializer("c_dim", np.array([ch], dtype=np.int64)))
                initializers.append(make_initializer("one_i64", np.array([1], dtype=np.int64)))
                initializers.append(make_initializer("two_i64", np.array([2], dtype=np.int64)))
                initializers.append(make_initializer("zero_pair", np.array([0, 0], dtype=np.int64)))

                nodes.append(make_node("Slice", ["in_shape", "idx_2", "idx_4"], ["src_hw_i64"]))
                nodes.append(make_node("Cast", ["src_hw_i64"], ["src_hw_f32"], [attr_int("to", 1)]))
                nodes.append(make_node("Div", ["dst_hw_f32", "src_hw_f32"], ["hw_ratios"]))
                nodes.append(make_node("ReduceMin", ["hw_ratios"], ["lb_scale"], [attr_int("keepdims", 1)]))
                nodes.append(make_node("Mul", ["src_hw_f32", "lb_scale"], ["scaled_hw_f32"]))
                nodes.append(make_node("Round", ["scaled_hw_f32"], ["rounded_hw_f32"]))
                nodes.append(make_node("Cast", ["rounded_hw_f32"], ["rounded_hw_i64"], [attr_int("to", 7)]))
                nodes.append(make_node("Max", ["rounded_hw_i64", "one_i64"], ["clamped_hw_low"]))
                nodes.append(make_node("Min", ["clamped_hw_low", "dst_hw_i64"], ["new_hw_i64"]))
                nodes.append(
                    make_node("Concat", ["batch_dim", "c_dim", "new_hw_i64"], ["lb_sizes"], [attr_int("axis", 0)])
                )
                nodes.append(
                    make_node(
                        "Resize",
                        [cur_name, "roi_empty", "scales_empty", "lb_sizes"],
                        ["image_resized"],
                        [
                            attr_str("coordinate_transformation_mode", "half_pixel"),
                            attr_str("mode", "linear"),
                        ],
                    )
                )
                nodes.append(make_node("Sub", ["dst_hw_i64", "new_hw_i64"], ["total_pad_hw"]))
                nodes.append(make_node("Div", ["total_pad_hw", "two_i64"], ["pad_before_hw"]))
                nodes.append(make_node("Sub", ["total_pad_hw", "pad_before_hw"], ["pad_after_hw"]))
                nodes.append(
                    make_node(
                        "Concat",
                        ["zero_pair", "pad_before_hw", "zero_pair", "pad_after_hw"],
                        ["lb_pads"],
                        [attr_int("axis", 0)],
                    )
                )
                nodes.append(
                    make_node(
                        "Pad",
                        ["image_resized", "lb_pads", "pad_const"],
                        ["image_letterboxed"],
                        [attr_str("mode", "constant")],
                    )
                )
                cur_name = "image_letterboxed"

        if self._pad_to_multiple is not None:
            m = self._pad_to_multiple
            # only emit dynamic Mod/Pad when resize_hw is unset or not already divisible by m
            emit_align_pad = self._resize_hw is None or (
                self._resize_hw[0] % m != 0 or self._resize_hw[1] % m != 0
            )
            if emit_align_pad:
                if self._resize_hw is None or resize_mode != "letterbox":
                    initializers.append(make_initializer("idx_2", np.array([2], dtype=np.int64)))
                    initializers.append(make_initializer("idx_4", np.array([4], dtype=np.int64)))
                    initializers.append(make_initializer("zero_pair", np.array([0, 0], dtype=np.int64)))
                initializers.append(make_initializer("align_mult", np.array([m], dtype=np.int64)))
                initializers.append(make_initializer("zero_quad", np.array([0, 0, 0, 0], dtype=np.int64)))
                nodes.append(make_node("Shape", [cur_name], ["align_in_shape"]))
                nodes.append(make_node("Slice", ["align_in_shape", "idx_2", "idx_4"], ["cur_hw_i64"]))
                nodes.append(make_node("Mod", ["cur_hw_i64", "align_mult"], ["hw_rem"]))
                nodes.append(make_node("Sub", ["align_mult", "hw_rem"], ["hw_diff"]))
                nodes.append(make_node("Mod", ["hw_diff", "align_mult"], ["pad_rem_hw"]))
                nodes.append(
                    make_node(
                        "Concat",
                        ["zero_quad", "zero_pair", "pad_rem_hw"],
                        ["align_pads"],
                        [attr_int("axis", 0)],
                    )
                )
                nodes.append(
                    make_node(
                        "Pad",
                        [cur_name, "align_pads", "pad_const"],
                        ["image_aligned"],
                        [attr_str("mode", "constant")],
                    )
                )
                cur_name = "image_aligned"

        nodes.append(make_node("Mul", [cur_name, "norm_scale"], ["image_scaled"]))
        nodes.append(make_node("Sub", ["image_scaled", "norm_bias"], ["image_nchw"]))

        if self._resize_hw is not None:
            out_h, out_w = self._resize_hw
            if self._pad_to_multiple is not None:
                m = self._pad_to_multiple
                out_h = ((out_h + m - 1) // m) * m
                out_w = ((out_w + m - 1) // m) * m
            out_dims: list[int | str] = ["N", ch, out_h, out_w]
        else:
            out_dims = ["N", ch, "H_out", "W_out"]

        model_bytes = build_onnx_model(
            "gpu_image_preprocessor",
            nodes=nodes,
            inputs=[make_value_info("image_nhwc", in_np_dtype, ["N", "H", "W", self._channels])],
            outputs=[make_value_info("image_nchw", out_np_dtype, out_dims)],
            initializers=initializers,
        )
        super().__init__(
            model_bytes,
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
        """Convert and normalize an `(H, W, C)` or `(N, H, W, C)` image to `(N, C, H, W)` on device."""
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

    def transform_for(self, source_hw: tuple[int, int]) -> Transform2D:
        """Return the `Transform2D` mapping `(height, width)` source pixels into preprocessed coordinates."""
        src_h, src_w = int(source_hw[0]), int(source_hw[1])
        if src_h <= 0 or src_w <= 0:
            raise ValueError(f"source_hw dimensions must be positive, got {source_hw}")
        if self._resize_hw is None:
            return Transform2D.identity((src_h, src_w))
        if self._resize_mode == "resize":
            return Transform2D.from_resize((src_h, src_w), self._resize_hw)

        dst_h, dst_w = self._resize_hw
        scale = min(dst_h / float(src_h), dst_w / float(src_w))
        new_h = min(dst_h, max(1, int(round(src_h * scale))))
        new_w = min(dst_w, max(1, int(round(src_w * scale))))
        pad_y = float((dst_h - new_h) // 2)
        pad_x = float((dst_w - new_w) // 2)
        return Transform2D(
            source_hw=(src_h, src_w),
            target_hw=(dst_h, dst_w),
            scale_xy=(new_w / float(src_w), new_h / float(src_h)),
            offset_xy=(pad_x, pad_y),
        )


class RoiBatcher(GraphOp):
    """Extracts and resizes K bounding-box ROIs (with optional masks) from an NCHW tensor on GPU."""

    def __init__(
        self,
        output_hw: tuple[int, int],
        *,
        channels: int = 3,
        dtype: np.dtype | type = np.float32,
        sampling_ratio: int = 1,
        spatial_scale: float = 1.0,
        mask_threshold: float = 0.5,
        mean: tuple[float, ...] | None = None,
        std: tuple[float, ...] | None = None,
        providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
        session_options: ort.SessionOptions | None = None,
        trt_cache_dir: str | Path | None = None,
        trt_fp16: bool = True,
    ) -> None:
        """Build an in-memory RoiAlign (+ optional mask & renormalization) ONNX subgraph.

        Args:
            output_hw: Target `(height, width)` for each cropped ROI.
            channels: Channel count of the input NCHW tensor.
            dtype: Tensor element dtype (`np.float32` or `np.float16`).
            sampling_ratio: RoiAlign sampling grid density per bin (default: 1).
            spatial_scale: Scale from input box coordinates to feature-map coordinates (default: 1.0).
            mask_threshold: Threshold applied to aligned masks; pixels <= threshold are zeroed (default: 0.5).
            mean: Optional per-channel mean subtracted after RoiAlign (and masking).
            std: Optional per-channel std dividing centered ROI outputs.
            providers: Execution provider specification forwarded to `resolve_execution_providers`.
            session_options: Optional custom ONNX Runtime SessionOptions.
            trt_cache_dir: Optional TensorRT engine cache directory.
            trt_fp16: Enable FP16 when TensorRT caching is configured.
        """
        out_h, out_w = int(output_hw[0]), int(output_hw[1])
        if out_h <= 0 or out_w <= 0:
            raise ValueError(f"output_hw dimensions must be positive, got {output_hw}")
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")

        np_dtype = np.dtype(dtype)
        if np_dtype not in (np.dtype(np.float32), np.dtype(np.float16)):
            raise ValueError(f"Unsupported dtype {np_dtype}. Expected float32 or float16.")

        self._output_hw = (out_h, out_w)
        self._channels = int(channels)
        self._dtype = np_dtype
        self._sampling_ratio = int(sampling_ratio)
        self._spatial_scale = float(spatial_scale)
        self._mask_threshold = float(mask_threshold)
        self._providers = providers
        self._session_options = session_options
        self._trt_cache_dir = trt_cache_dir
        self._trt_fp16 = trt_fp16

        self._mean_vals: tuple[float, ...] | None = None
        self._std_vals: tuple[float, ...] | None = None
        if mean is not None or std is not None:
            mean_vals = tuple(float(v) for v in (mean if mean is not None else (0.0,) * self._channels))
            std_vals = tuple(float(v) for v in (std if std is not None else (1.0,) * self._channels))
            if len(mean_vals) != self._channels or len(std_vals) != self._channels:
                raise ValueError(f"mean and std must match channels={self._channels}")
            if any(s <= 0 for s in std_vals):
                raise ValueError(f"std values must be positive, got {std_vals}")
            self._mean_vals = mean_vals
            self._std_vals = std_vals

        model_bytes, out_name = self._build_subgraph(with_masks=False)
        self._output_name = out_name
        super().__init__(
            model_bytes,
            providers=providers,
            session_options=session_options,
            trt_cache_dir=trt_cache_dir,
            trt_fp16=trt_fp16,
        )
        self._mask_runner: IOBindingRunner | None = None
        self._mask_output_name: str = out_name
        self._gs_runner: IOBindingRunner | None = None
        self._gs_output_name: str = out_name
        self._gs_mask_runner: IOBindingRunner | None = None
        self._gs_mask_output_name: str = out_name

    def _build_gridsample_subgraph(self, *, with_masks: bool) -> tuple[bytes, str]:
        """Build a fast GridSample ROI subgraph for single-frame (N == 1, sampling_ratio == 1) inputs."""
        out_h, out_w = self._output_hw
        is_fp16 = self._dtype == np.dtype(np.float16)
        # ORT CUDAExecutionProvider lacks a fast FP16 GridSample kernel, so run GridSample in float32
        work_dtype = np.float32

        u_bin = (np.arange(out_w, dtype=np.float32) + 0.5) / float(out_w)
        v_bin = (np.arange(out_h, dtype=np.float32) + 0.5) / float(out_h)
        gv, gu = np.meshgrid(v_bin, u_bin, indexing="ij")
        base_grid = np.stack((gu, gv), axis=-1)[None, ...].astype(work_dtype)

        initializers: list[bytes] = [
            make_initializer("base_grid", base_grid),
            make_initializer("idx_0", np.array([0], dtype=np.int64)),
            make_initializer("idx_2", np.array([2], dtype=np.int64)),
            make_initializer("idx_4", np.array([4], dtype=np.int64)),
            make_initializer("axis_1", np.array([1], dtype=np.int64)),
            make_initializer("axis_4", np.array([4], dtype=np.int64)),
            make_initializer("p_shape", np.array([-1, 1, 1, 2], dtype=np.int64)),
            make_initializer("grid_flat_shape", np.array([1, -1, out_w, 2], dtype=np.int64)),
            make_initializer("out_5d_shape", np.array([1, self._channels, -1, out_h, out_w], dtype=np.int64)),
            make_initializer("one_const", np.array(1.0, dtype=work_dtype)),
        ]
        nodes: list[bytes] = []
        img_name = "image_nchw"
        rois_name = "rois"
        inv_wh_name = "inv_wh"
        if is_fp16:
            nodes.extend(
                [
                    make_node("Cast", ["image_nchw"], ["image_f32"], [attr_int("to", 1)]),
                    make_node("Cast", ["rois"], ["rois_f32"], [attr_int("to", 1)]),
                    make_node("Cast", ["inv_wh"], ["inv_wh_f32"], [attr_int("to", 1)]),
                ]
            )
            img_name = "image_f32"
            rois_name = "rois_f32"
            inv_wh_name = "inv_wh_f32"

        nodes.extend(
            [
                make_node("Slice", [rois_name, "idx_0", "idx_2", "axis_1"], ["p1_2d"]),
                make_node("Slice", [rois_name, "idx_2", "idx_4", "axis_1"], ["p2_2d"]),
                make_node("Reshape", ["p1_2d", "p_shape"], ["p1"]),
                make_node("Reshape", ["p2_2d", "p_shape"], ["p2"]),
                make_node("Sub", ["p2", "p1"], ["wh"]),
                make_node("Mul", ["base_grid", "wh"], ["scaled_grid"]),
                make_node("Add", ["scaled_grid", "p1"], ["pts_px"]),
                make_node("Mul", ["pts_px", inv_wh_name], ["pts_norm_2"]),
                make_node("Sub", ["pts_norm_2", "one_const"], ["grid_k"]),
                make_node("Reshape", ["grid_k", "grid_flat_shape"], ["grid_flat"]),
                make_node(
                    "GridSample",
                    [img_name, "grid_flat"],
                    ["sampled_flat"],
                    [
                        attr_str("mode", "bilinear"),
                        attr_str("padding_mode", "zeros"),
                        attr_int("align_corners", 0),
                    ],
                ),
                make_node("Reshape", ["sampled_flat", "out_5d_shape"], ["sampled_5d"]),
                make_node("Transpose", ["sampled_5d"], ["sampled_5d_t"], [attr_ints("perm", [2, 1, 3, 4, 0])]),
                make_node("Squeeze", ["sampled_5d_t", "axis_4"], ["roi_raw"]),
            ]
        )
        inputs = [
            make_value_info("image_nchw", self._dtype, [1, self._channels, "H", "W"]),
            make_value_info("rois", self._dtype, ["K", 4]),
            make_value_info("inv_wh", self._dtype, [1, 1, 1, 2]),
        ]
        cur_out = "roi_raw"

        if with_masks:
            inputs.append(make_value_info("masks", self._dtype, ["K", 1, "Hm", "Wm"]))
            initializers.append(make_initializer("mask_thresh", np.array(self._mask_threshold, dtype=work_dtype)))
            masks_name = "masks"
            if is_fp16:
                nodes.append(make_node("Cast", ["masks"], ["masks_f32"], [attr_int("to", 1)]))
                masks_name = "masks_f32"
            nodes.extend(
                [
                    make_node(
                        "GridSample",
                        [masks_name, "grid_k"],
                        ["roi_mask_raw"],
                        [
                            attr_str("mode", "bilinear"),
                            attr_str("padding_mode", "zeros"),
                            attr_int("align_corners", 0),
                        ],
                    ),
                    make_node("Greater", ["roi_mask_raw", "mask_thresh"], ["roi_mask_bool"]),
                    make_node("Cast", ["roi_mask_bool"], ["roi_mask_bin"], [attr_int("to", 1)]),
                    make_node("Mul", [cur_out, "roi_mask_bin"], ["roi_masked"]),
                ]
            )
            cur_out = "roi_masked"

        if self._mean_vals is not None and self._std_vals is not None:
            mean_arr = np.asarray(self._mean_vals, dtype=work_dtype).reshape(1, self._channels, 1, 1)
            std_arr = np.asarray(self._std_vals, dtype=work_dtype).reshape(1, self._channels, 1, 1)
            initializers.extend([make_initializer("roi_mean", mean_arr), make_initializer("roi_std", std_arr)])
            nodes.append(make_node("Sub", [cur_out, "roi_mean"], ["roi_centered"]))
            nodes.append(make_node("Div", ["roi_centered", "roi_std"], ["roi_batch"]))
            cur_out = "roi_batch"

        if is_fp16:
            nodes.append(make_node("Cast", [cur_out], ["roi_out_fp16"], [attr_int("to", 10)]))
            cur_out = "roi_out_fp16"

        model_bytes = build_onnx_model(
            "roi_batcher_gs_masked" if with_masks else "roi_batcher_gs",
            nodes=nodes,
            inputs=inputs,
            outputs=[make_value_info(cur_out, self._dtype, ["K", self._channels, out_h, out_w])],
            initializers=initializers,
        )
        return model_bytes, cur_out

    def _build_subgraph(self, *, with_masks: bool) -> tuple[bytes, str]:
        """Build the box-only or masked RoiAlign ONNX subgraph."""
        out_h, out_w = self._output_hw
        roi_attrs = [
            attr_str("coordinate_transformation_mode", "half_pixel"),
            attr_str("mode", "avg"),
            attr_int("output_height", out_h),
            attr_int("output_width", out_w),
            attr_int("sampling_ratio", self._sampling_ratio),
            attr_float("spatial_scale", self._spatial_scale),
        ]
        nodes: list[bytes] = [
            make_node("RoiAlign", ["image_nchw", "rois", "batch_indices"], ["roi_raw"], roi_attrs)
        ]
        initializers: list[bytes] = []
        inputs = [
            make_value_info("image_nchw", self._dtype, ["N", self._channels, "H", "W"]),
            make_value_info("rois", self._dtype, ["K", 4]),
            make_value_info("batch_indices", np.int64, ["K"]),
        ]
        cur_out = "roi_raw"

        if with_masks:
            inputs.extend(
                [
                    make_value_info("masks", self._dtype, ["K", 1, "Hm", "Wm"]),
                    make_value_info("mask_batch_indices", np.int64, ["K"]),
                ]
            )
            cast_to = 10 if self._dtype == np.dtype(np.float16) else 1
            initializers.extend(
                [
                    make_initializer("hw_starts", np.array([2], dtype=np.int64)),
                    make_initializer("hw_ends", np.array([4], dtype=np.int64)),
                    make_initializer("whwh_idx", np.array([1, 0, 1, 0], dtype=np.int64)),
                    make_initializer("mask_thresh", np.array(self._mask_threshold, dtype=self._dtype)),
                ]
            )
            # scale rois from image (H, W) into mask (Hm, Wm) so arbitrary mask resolutions align
            nodes.extend(
                [
                    make_node("Shape", ["image_nchw"], ["img_shape"]),
                    make_node("Shape", ["masks"], ["mask_shape"]),
                    make_node("Slice", ["img_shape", "hw_starts", "hw_ends"], ["img_hw_i64"]),
                    make_node("Slice", ["mask_shape", "hw_starts", "hw_ends"], ["mask_hw_i64"]),
                    make_node("Cast", ["img_hw_i64"], ["img_hw"], [attr_int("to", cast_to)]),
                    make_node("Cast", ["mask_hw_i64"], ["mask_hw"], [attr_int("to", cast_to)]),
                    make_node("Div", ["mask_hw", "img_hw"], ["hw_ratio"]),
                    make_node("Gather", ["hw_ratio", "whwh_idx"], ["roi_scale"], [attr_int("axis", 0)]),
                    make_node("Mul", ["rois", "roi_scale"], ["mask_rois"]),
                    make_node("RoiAlign", ["masks", "mask_rois", "mask_batch_indices"], ["roi_mask_raw"], roi_attrs),
                    make_node("Greater", ["roi_mask_raw", "mask_thresh"], ["roi_mask_bool"]),
                    make_node("Cast", ["roi_mask_bool"], ["roi_mask_bin"], [attr_int("to", cast_to)]),
                    make_node("Mul", [cur_out, "roi_mask_bin"], ["roi_masked"]),
                ]
            )
            cur_out = "roi_masked"

        if self._mean_vals is not None and self._std_vals is not None:
            mean_arr = np.asarray(self._mean_vals, dtype=self._dtype).reshape(1, self._channels, 1, 1)
            std_arr = np.asarray(self._std_vals, dtype=self._dtype).reshape(1, self._channels, 1, 1)
            initializers.extend([make_initializer("roi_mean", mean_arr), make_initializer("roi_std", std_arr)])
            nodes.append(make_node("Sub", [cur_out, "roi_mean"], ["roi_centered"]))
            nodes.append(make_node("Div", ["roi_centered", "roi_std"], ["roi_batch"]))
            cur_out = "roi_batch"

        model_bytes = build_onnx_model(
            "roi_batcher_masked" if with_masks else "roi_batcher",
            nodes=nodes,
            inputs=inputs,
            outputs=[make_value_info(cur_out, self._dtype, ["K", self._channels, out_h, out_w])],
            initializers=initializers,
        )
        return model_bytes, cur_out

    def run(
        self,
        image_nchw: DeviceTensor | np.ndarray,
        boxes_xyxy: DeviceTensor | np.ndarray,
        *,
        masks: DeviceTensor | np.ndarray | None = None,
        batch_indices: DeviceTensor | np.ndarray | None = None,
        sync: bool = False,
    ) -> DeviceTensor | None:
        """Crop and resize `K` boxes `(K, 4)` from `image_nchw`; returns None when `K == 0`.

        Args:
            image_nchw: Source image tensor of shape `(N, C, H, W)`.
            boxes_xyxy: Bounding boxes of shape `(K, 4)` in `[x1, y1, x2, y2]` order.
            masks: Optional per-ROI masks of shape `(K, Hm, Wm)` or `(K, 1, Hm, Wm)`.
                Pixels with aligned mask value `<= mask_threshold` are zeroed out.
            batch_indices: Optional `(K,)` int64 array mapping each box to its batch image in `[0, N - 1]`.
            sync: Whether to synchronize GPU outputs before returning.
        """
        img_dt = as_device_tensor(image_nchw, memory_format="nchw")
        if img_dt.ndim != 4 or img_dt.shape[1] != self._channels:
            raise ValueError(f"Expected (N, {self._channels}, H, W) image tensor, got shape {img_dt.shape}")
        if img_dt.dtype != self._dtype:
            raise TypeError(f"Expected image dtype {self._dtype}, got {img_dt.dtype}")

        boxes_dt = as_device_tensor(boxes_xyxy)
        if boxes_dt.ndim != 2 or boxes_dt.shape[1] != 4:
            raise ValueError(f"Expected boxes_xyxy of shape (K, 4), got {boxes_dt.shape}")
        num_rois = boxes_dt.shape[0]

        mask_dt: DeviceTensor | None = None
        if masks is not None:
            mask_dt = as_device_tensor(masks)
            if mask_dt.ndim == 3:
                if mask_dt.shape[0] != num_rois:
                    raise ValueError(f"Expected {num_rois} masks matching boxes, got shape {mask_dt.shape}")
                mask_dt = mask_dt.view((num_rois, 1, mask_dt.shape[1], mask_dt.shape[2]), memory_format="nchw")
            elif mask_dt.ndim == 4:
                if mask_dt.shape[0] != num_rois or mask_dt.shape[1] != 1:
                    raise ValueError(f"Expected masks of shape ({num_rois}, 1, H, W), got {mask_dt.shape}")
            else:
                raise ValueError(f"Expected 3D (K, H, W) or 4D (K, 1, H, W) masks, got shape {mask_dt.shape}")

        if num_rois == 0:
            return None

        if boxes_dt.dtype != self._dtype:
            if boxes_dt.is_cpu:
                boxes_dt = DeviceTensor.from_numpy(boxes_dt.numpy().astype(self._dtype, copy=False))
            else:
                raise TypeError(f"Expected boxes dtype {self._dtype}, got {boxes_dt.dtype}")

        if batch_indices is None and img_dt.shape[0] == 1 and self._sampling_ratio == 1:
            if mask_dt is not None and mask_dt.dtype != self._dtype:
                if mask_dt.is_cpu:
                    mask_dt = DeviceTensor.from_numpy(mask_dt.numpy().astype(self._dtype, copy=False))
                else:
                    raise TypeError(f"Expected masks dtype {self._dtype}, got {mask_dt.dtype}")

            inv_wh = np.array(
                [
                    [
                        [
                            [
                                2.0 * self._spatial_scale / float(img_dt.shape[3]),
                                2.0 * self._spatial_scale / float(img_dt.shape[2]),
                            ]
                        ]
                    ]
                ],
                dtype=self._dtype,
            )
            if mask_dt is None:
                if self._gs_runner is None:
                    gs_bytes, gs_out = self._build_gridsample_subgraph(with_masks=False)
                    self._gs_output_name = gs_out
                    self._gs_runner = IOBindingRunner.from_bytes(
                        model_bytes=gs_bytes,
                        providers=self._providers,
                        session_options=self._session_options,
                        trt_cache_dir=self._trt_cache_dir,
                        trt_fp16=self._trt_fp16,
                    )
                out = self._gs_runner.run(
                    {"image_nchw": img_dt, "rois": boxes_dt, "inv_wh": inv_wh},
                    sync=sync,
                )[self._gs_output_name]
                return out.view(out.shape, memory_format="nchw")

            if self._gs_mask_runner is None:
                gsm_bytes, gsm_out = self._build_gridsample_subgraph(with_masks=True)
                self._gs_mask_output_name = gsm_out
                self._gs_mask_runner = IOBindingRunner.from_bytes(
                    model_bytes=gsm_bytes,
                    providers=self._providers,
                    session_options=self._session_options,
                    trt_cache_dir=self._trt_cache_dir,
                    trt_fp16=self._trt_fp16,
                )
            out = self._gs_mask_runner.run(
                {"image_nchw": img_dt, "rois": boxes_dt, "inv_wh": inv_wh, "masks": mask_dt},
                sync=sync,
            )[self._gs_mask_output_name]
            return out.view(out.shape, memory_format="nchw")

        if batch_indices is None:
            bidx_dt = DeviceTensor.from_numpy(np.zeros((num_rois,), dtype=np.int64))
        else:
            bidx_dt = as_device_tensor(batch_indices)
            if bidx_dt.shape != (num_rois,):
                raise ValueError(f"Expected batch_indices of shape ({num_rois},), got {bidx_dt.shape}")
            if bidx_dt.dtype != np.dtype(np.int64):
                if bidx_dt.is_cpu:
                    bidx_dt = DeviceTensor.from_numpy(bidx_dt.numpy().astype(np.int64, copy=False))
                else:
                    raise TypeError(f"Expected batch_indices dtype int64, got {bidx_dt.dtype}")

        if mask_dt is None:
            out = self._runner.run(
                {
                    "image_nchw": img_dt,
                    "rois": boxes_dt,
                    "batch_indices": bidx_dt,
                },
                sync=sync,
            )[self._output_name]
            return out.view(out.shape, memory_format="nchw")

        if mask_dt.dtype != self._dtype:
            if mask_dt.is_cpu:
                mask_dt = DeviceTensor.from_numpy(mask_dt.numpy().astype(self._dtype, copy=False))
            else:
                raise TypeError(f"Expected masks dtype {self._dtype}, got {mask_dt.dtype}")

        if self._mask_runner is None:
            mask_bytes, mask_out_name = self._build_subgraph(with_masks=True)
            self._mask_output_name = mask_out_name
            self._mask_runner = IOBindingRunner.from_bytes(
                model_bytes=mask_bytes,
                providers=self._providers,
                session_options=self._session_options,
                trt_cache_dir=self._trt_cache_dir,
                trt_fp16=self._trt_fp16,
            )

        mask_bidx_dt = DeviceTensor.from_numpy(np.arange(num_rois, dtype=np.int64))
        out = self._mask_runner.run(
            {
                "image_nchw": img_dt,
                "rois": boxes_dt,
                "batch_indices": bidx_dt,
                "masks": mask_dt,
                "mask_batch_indices": mask_bidx_dt,
            },
            sync=sync,
        )[self._mask_output_name]
        return out.view(out.shape, memory_format="nchw")

    def close(self) -> None:
        """Release the primary and secondary `IOBindingRunner` instances."""
        super().close()
        if self._mask_runner is not None:
            self._mask_runner.close()
            self._mask_runner = None
        if self._gs_runner is not None:
            self._gs_runner.close()
            self._gs_runner = None
        if self._gs_mask_runner is not None:
            self._gs_mask_runner.close()
            self._gs_mask_runner = None


__all__ = [
    "ImagePreprocessor",
    "RoiBatcher",
]

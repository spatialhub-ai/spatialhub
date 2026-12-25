"""GPU-resident depth map unprojection to 3D point clouds via ONNX subgraphs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from spatialhub.core.blocks.geometry import unproject_depth
from spatialhub.core.graph import GraphBuilder
from spatialhub.core.runtime import GraphOp
from spatialhub.core.tensor import DeviceTensor, as_device_tensor


class DepthUnprojector(GraphOp):
    """Unprojects `(N, 1, H, W)` / `(N, H, W)` / `(H, W)` depth maps to 3D points on GPU."""

    def __init__(
        self,
        height: int,
        width: int,
        intrinsics: np.ndarray,
        *,
        z_min: float = 0.001,
        z_max: float = 1e9,
        flatten: bool = False,
        input_dtype: np.dtype | type = np.float32,
        providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
        session_options: ort.SessionOptions | None = None,
        trt_cache_dir: str | Path | None = None,
        trt_fp16: bool = True,
    ) -> None:
        """Build an in-memory ONNX depth-unprojection subgraph bound through IOBindingRunner.

        Args:
            height: Depth map height in pixels.
            width: Depth map width in pixels.
            intrinsics: Camera intrinsic matrix `K` of shape `(3, 3)`.
            z_min: Minimum valid depth threshold in meters; values below map to `(0, 0, 0)`.
            z_max: Maximum valid depth threshold in meters; values above map to `(0, 0, 0)`.
            flatten: When True, reshapes output from `(N, H, W, 3)` to `(N, H*W, 3)` for VBO upload.
            input_dtype: Expected input depth dtype (`np.float32` or `np.float16`).
            providers: Execution provider specification forwarded to `resolve_execution_providers`.
            session_options: Optional custom ONNX Runtime SessionOptions.
            trt_cache_dir: Optional TensorRT engine cache directory.
            trt_fp16: Enable FP16 when TensorRT caching is configured.
        """
        # Validate static positive dimensions and supported floating-point input dtype
        if height <= 0 or width <= 0:
            raise ValueError(f"height and width must be positive, got {height}x{width}")
        in_np_dtype = np.dtype(input_dtype)
        if in_np_dtype not in (np.dtype(np.float32), np.dtype(np.float16)):
            raise ValueError(f"Unsupported input_dtype {in_np_dtype}. Expected float32 or float16.")

        self._height = int(height)
        self._width = int(width)
        self._flatten = bool(flatten)
        self._input_dtype = in_np_dtype

        # Build a static-H/W ONNX graph embedding the precomputed pinhole ray grid
        gb = GraphBuilder("gpu_depth_unprojector")
        depth_in = gb.input("depth_n1hw", in_np_dtype, ("N", 1, self._height, self._width))
        out = unproject_depth(
            gb,
            depth_in,
            intrinsics,
            z_min=z_min,
            z_max=z_max,
            flatten=self._flatten,
        )
        self._output_name = out.name
        super().__init__(
            gb.build(out),
            providers=providers,
            session_options=session_options,
            trt_cache_dir=trt_cache_dir,
            trt_fp16=trt_fp16,
        )

    def run(
        self,
        depth: DeviceTensor | np.ndarray,
        *,
        sync: bool = False,
    ) -> DeviceTensor:
        """Unproject `(H, W)`, `(N, H, W)`, or `(N, 1, H, W)` depth into `(N, H, W, 3)` or `(N, H*W, 3)`.

        Args:
            depth: Input metric depth tensor matching configured `(H, W)` and `input_dtype`.
            sync: Whether to synchronize device execution before returning.

        Returns:
            `float32` camera-frame 3D point cloud `DeviceTensor` of shape `(N, H, W, 3)`
            or `(N, H*W, 3)` when `flatten=True`.
        """
        dt = as_device_tensor(depth)
        if dt.dtype != self._input_dtype:
            raise TypeError(f"Expected depth dtype {self._input_dtype}, got {dt.dtype}")

        # Normalize 2D/3D/4D depth layouts into (N, 1, H, W) using zero-copy tensor views
        if dt.ndim == 2:
            if dt.shape != (self._height, self._width):
                raise ValueError(f"Expected depth shape {(self._height, self._width)}, got {dt.shape}")
            dt = dt.view((1, 1, self._height, self._width), memory_format="nchw")
        elif dt.ndim == 3:
            if dt.shape[1:] != (self._height, self._width):
                raise ValueError(f"Expected depth shape (N, {self._height}, {self._width}), got {dt.shape}")
            dt = dt.view((dt.shape[0], 1, self._height, self._width), memory_format="nchw")
        elif dt.ndim == 4:
            if dt.shape[1:] != (1, self._height, self._width):
                raise ValueError(f"Expected depth shape (N, 1, {self._height}, {self._width}), got {dt.shape}")
        else:
            raise ValueError(f"Expected 2D, 3D, or 4D depth tensor, got shape {dt.shape}")

        return self._runner.run({"depth_n1hw": dt}, sync=sync)[self._output_name]


__all__ = [
    "DepthUnprojector",
]

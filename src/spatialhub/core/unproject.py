"""GPU-resident depth map unprojection to 3D point clouds via ONNX subgraphs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from ._onnx_builder import (
    attr_int,
    attr_ints,
    build_onnx_model,
    make_initializer,
    make_node,
    make_value_info,
)
from .runtime import IOBindingRunner
from .tensor import DeviceTensor, as_device_tensor


def normalized_ray_grid(
    height: int,
    width: int,
    intrinsics: np.ndarray,
) -> np.ndarray:
    """Build a `(1, 3, height, width)` float32 normalized camera ray grid `[(u-cx)/fx, (v-cy)/fy, 1]`."""
    K = np.asarray(intrinsics, dtype=np.float32)
    if K.shape != (3, 3):
        raise ValueError(f"Expected intrinsics of shape (3, 3), got {K.shape}")
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"Focal lengths must be positive, got fx={fx}, fy={fy}")

    vs, us = np.meshgrid(
        np.arange(0, height, dtype=np.float32),
        np.arange(0, width, dtype=np.float32),
        indexing="ij",
    )
    x_norm = (us - cx) / fx
    y_norm = (vs - cy) / fy
    z_ones = np.ones((height, width), dtype=np.float32)
    return np.stack((x_norm, y_norm, z_ones), axis=0)[None, ...].astype(np.float32, copy=False)


class DepthUnprojector:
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
        if height <= 0 or width <= 0:
            raise ValueError(f"height and width must be positive, got {height}x{width}")
        in_np_dtype = np.dtype(input_dtype)
        if in_np_dtype not in (np.dtype(np.float32), np.dtype(np.float16)):
            raise ValueError(f"Unsupported input_dtype {in_np_dtype}. Expected float32 or float16.")

        self._height = int(height)
        self._width = int(width)
        self._flatten = bool(flatten)
        self._input_dtype = in_np_dtype

        ray_grid = normalized_ray_grid(self._height, self._width, intrinsics)
        nodes: list[bytes] = []
        initializers: list[bytes] = [
            make_initializer("ray_grid", ray_grid),
            make_initializer("z_min", np.array(z_min, dtype=np.float32)),
            make_initializer("z_max", np.array(z_max, dtype=np.float32)),
            make_initializer("zero", np.array(0.0, dtype=np.float32)),
        ]

        cur_name = "depth_n1hw"
        if in_np_dtype == np.dtype(np.float16):
            nodes.append(make_node("Cast", [cur_name], ["depth_f32"], [attr_int("to", 1)]))
            cur_name = "depth_f32"

        nodes.append(make_node("GreaterOrEqual", [cur_name, "z_min"], ["ge_min"]))
        nodes.append(make_node("LessOrEqual", [cur_name, "z_max"], ["le_max"]))
        nodes.append(make_node("And", ["ge_min", "le_max"], ["valid_mask"]))
        nodes.append(make_node("Where", ["valid_mask", cur_name, "zero"], ["depth_masked"]))
        nodes.append(make_node("Mul", ["depth_masked", "ray_grid"], ["xyz_nchw"]))
        nodes.append(make_node("Transpose", ["xyz_nchw"], ["xyz_nhwc"], [attr_ints("perm", [0, 2, 3, 1])]))

        out_name = "xyz_nhwc"
        out_dims: list[int | str] = ["N", self._height, self._width, 3]
        if self._flatten:
            initializers.append(make_initializer("flat_shape", np.array([0, self._height * self._width, 3], dtype=np.int64)))
            nodes.append(make_node("Reshape", ["xyz_nhwc", "flat_shape"], ["points_flat"]))
            out_name = "points_flat"
            out_dims = ["N", self._height * self._width, 3]

        model_bytes = build_onnx_model(
            "gpu_depth_unprojector",
            nodes=nodes,
            inputs=[make_value_info("depth_n1hw", in_np_dtype, ["N", 1, self._height, self._width])],
            outputs=[make_value_info(out_name, np.float32, out_dims)],
            initializers=initializers,
        )
        self._output_name = out_name
        self._runner = IOBindingRunner.from_bytes(
            model_bytes=model_bytes,
            providers=providers,
            session_options=session_options,
            trt_cache_dir=trt_cache_dir,
            trt_fp16=trt_fp16,
        )

    @property
    def runner(self) -> IOBindingRunner:
        """Underlying IOBindingRunner executing the unprojection subgraph."""
        return self._runner

    def run(
        self,
        depth: DeviceTensor | np.ndarray,
        *,
        sync: bool = False,
    ) -> DeviceTensor:
        """Unproject `(H, W)`, `(N, H, W)`, or `(N, 1, H, W)` depth into `(N, H, W, 3)` or `(N, H*W, 3)`."""
        dt = as_device_tensor(depth)
        if dt.dtype != self._input_dtype:
            raise TypeError(f"Expected depth dtype {self._input_dtype}, got {dt.dtype}")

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

    def close(self) -> None:
        """Release the underlying IOBindingRunner."""
        self._runner.close()

    def __enter__(self) -> DepthUnprojector:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


__all__ = [
    "DepthUnprojector",
    "normalized_ray_grid",
]

"""Composable 3D camera geometry ONNX graph blocks."""

from __future__ import annotations

import numpy as np

from spatialhub.core.graph import GraphBuilder, GraphTensor, attr_ints
from .tensor import cast


def normalized_ray_grid(
    height: int,
    width: int,
    intrinsics: np.ndarray,
) -> np.ndarray:
    """Build a `(1, 3, height, width)` float32 normalized camera ray grid `[(u-cx)/fx, (v-cy)/fy, 1]`.

    Args:
        height: Image height in pixels.
        width: Image width in pixels.
        intrinsics: Camera intrinsic matrix `K` of shape `(3, 3)`.

    Returns:
        Array of shape `(1, 3, height, width)` with `float32` normalized camera rays.

    Raises:
        ValueError: If `intrinsics` is not `(3, 3)` or focal lengths are non-positive.
    """
    # Validate intrinsics shape and strictly positive focal lengths before dividing
    K = np.asarray(intrinsics, dtype=np.float32)
    if K.shape != (3, 3):
        raise ValueError(f"Expected intrinsics of shape (3, 3), got {K.shape}")
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"Focal lengths must be positive, got fx={fx}, fy={fy}")

    # Build OpenCV-convention pixel ray coordinates [(u-cx)/fx, (v-cy)/fy, 1]
    vs, us = np.meshgrid(
        np.arange(0, height, dtype=np.float32),
        np.arange(0, width, dtype=np.float32),
        indexing="ij",
    )
    x_norm = (us - cx) / fx
    y_norm = (vs - cy) / fy
    z_ones = np.ones((height, width), dtype=np.float32)
    return np.stack((x_norm, y_norm, z_ones), axis=0)[None, ...].astype(np.float32, copy=False)


def unproject_depth(
    gb: GraphBuilder,
    depth: GraphTensor,
    intrinsics: np.ndarray,
    *,
    z_min: float = 0.001,
    z_max: float = 1e9,
    flatten: bool = False,
) -> GraphTensor:
    """Unproject `(N, 1, H, W)` depth maps into 3D camera-frame point clouds in `float32`.

    Pixels outside `[z_min, z_max]` are masked to `(0.0, 0.0, 0.0)`.

    Args:
        gb: `GraphBuilder` instance for constructing the graph.
        depth: Depth map `GraphTensor` of shape `(N, 1, H, W)` with static integer `(H, W)`
            and dtype `float32` or `float16`.
        intrinsics: Camera intrinsic matrix `K` of shape `(3, 3)`.
        z_min: Minimum valid depth in meters; values below are zeroed.
        z_max: Maximum valid depth in meters; values above are zeroed.
        flatten: If True, reshape output from `(N, H, W, 3)` to `(N, H*W, 3)`.

    Returns:
        `float32` `GraphTensor` of 3D camera-space coordinates `(N, H, W, 3)` or `(N, H*W, 3)`.

    Raises:
        ValueError: If `depth` shape is not `(N, 1, H, W)` with static positive `(H, W)`.
        TypeError: If `depth.dtype` is not `float32` or `float16`.
    """
    if len(depth.shape) != 4 or depth.shape[1] != 1:
        raise ValueError(f"Expected depth shape (N, 1, H, W), got {depth.shape}")
    height, width = depth.shape[2], depth.shape[3]
    if not isinstance(height, int) or not isinstance(width, int) or height <= 0 or width <= 0:
        raise ValueError(f"unproject_depth requires static positive (H, W), got {(height, width)}")
    if depth.dtype not in (np.dtype(np.float32), np.dtype(np.float16)):
        raise TypeError(f"Expected depth dtype float32 or float16, got {depth.dtype}")

    # Cast fp16 depth to fp32 so ray multiplication maintains sub-millimeter metric precision
    work = cast(gb, depth, np.float32)

    # Zero out depth samples outside [z_min, z_max] before ray scaling
    ge_min = gb.node("GreaterOrEqual", [work, gb.const(np.array(z_min, dtype=np.float32), "z_min")], [("ge_min", np.bool_, work.shape)])
    le_max = gb.node("LessOrEqual", [work, gb.const(np.array(z_max, dtype=np.float32), "z_max")], [("le_max", np.bool_, work.shape)])
    valid = gb.node("And", [ge_min, le_max], [("valid_mask", np.bool_, work.shape)])
    depth_masked = gb.node("Where", [valid, work, gb.const(np.array(0.0, dtype=np.float32), "zero")], [("depth_masked", np.float32, work.shape)])

    # Scale precomputed normalized ray grid [(u-cx)/fx, (v-cy)/fy, 1] by valid depth
    ray_grid = gb.const(normalized_ray_grid(height, width, intrinsics), "ray_grid")
    xyz_nchw = gb.node("Mul", [depth_masked, ray_grid], [("xyz_nchw", np.float32, (work.shape[0], 3, height, width))])
    xyz_nhwc = gb.node(
        "Transpose",
        [xyz_nchw],
        [("xyz_nhwc", np.float32, (work.shape[0], height, width, 3))],
        [attr_ints("perm", [0, 2, 3, 1])],
    )

    if not flatten:
        return xyz_nhwc  # type: ignore[return-value]

    # Reshape (N, H, W, 3) into contiguous (N, H*W, 3) vertices when uploading directly to VBOs
    flat_shape = gb.const(np.array([0, height * width, 3], dtype=np.int64), "flat_shape")
    return gb.node("Reshape", [xyz_nhwc, flat_shape], [("points_flat", np.float32, (work.shape[0], height * width, 3))])  # type: ignore[return-value]

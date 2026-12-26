"""Composable ONNX ROI cropping, masking, and renormalization graph blocks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from spatialhub.core.graph import GraphBuilder, GraphTensor, attr_float, attr_int, attr_ints, attr_str
from .image import normalize
from .tensor import cast


def _apply_roi_norm(
    gb: GraphBuilder,
    x: GraphTensor,
    mean: Sequence[float] | None,
    std: Sequence[float] | None,
) -> GraphTensor:
    """Apply optional per-channel `(x - mean) / std` normalization to cropped ROI tensors."""
    if mean is None and std is None:
        return x
    ch = x.shape[1]
    if not isinstance(ch, int):
        raise ValueError(f"Expected static channel count for ROI normalization, got {x.shape}")
    resolved_mean = tuple(float(v) for v in (mean if mean is not None else (0.0,) * ch))
    resolved_std = tuple(float(v) for v in (std if std is not None else (1.0,) * ch))
    return normalize(gb, x, mean=resolved_mean, std=resolved_std, scale=1.0)


def roi_align(
    gb: GraphBuilder,
    image: GraphTensor,
    rois: GraphTensor,
    batch_indices: GraphTensor,
    output_hw: tuple[int, int],
    *,
    sampling_ratio: int = 1,
    spatial_scale: float = 1.0,
    masks: GraphTensor | None = None,
    mask_batch_indices: GraphTensor | None = None,
    mask_threshold: float = 0.5,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> GraphTensor:
    """Crop and resize `K` ROIs from an NCHW `image` via ONNX `RoiAlign`, with optional masks.

    Args:
        gb: `GraphBuilder` instance for constructing the graph.
        image: Source NCHW `GraphTensor` of shape `(N, C, H, W)` (`float32` or `float16`).
        rois: Bounding box `GraphTensor` of shape `(K, 4)` in `[x1, y1, x2, y2]` order.
        batch_indices: `int64` `GraphTensor` of shape `(K,)` mapping each box to its batch frame.
        output_hw: Target `(height, width)` for each cropped ROI.
        sampling_ratio: RoiAlign sampling grid density per bin.
        spatial_scale: Scale from `rois` coordinates to `image` feature-map coordinates.
        masks: Optional `(K, 1, Hm, Wm)` mask `GraphTensor`; pixels `<= mask_threshold` are zeroed.
        mask_batch_indices: Optional `(K,)` `int64` indices for `masks` (defaults to `batch_indices`).
        mask_threshold: Threshold applied to aligned masks before zeroing background pixels.
        mean: Optional per-channel mean subtracted after cropping and masking.
        std: Optional per-channel standard deviation dividing centered ROI outputs.

    Returns:
        Cropped ROI `GraphTensor` of shape `(K, C, out_h, out_w)` matching `image.dtype`.
    """
    # Validate NCHW layout and positive target ROI spatial dimensions
    out_h, out_w = int(output_hw[0]), int(output_hw[1])
    if len(image.shape) != 4:
        raise ValueError(f"Expected 4D NCHW image tensor, got {image.shape}")
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"output_hw must be positive, got {output_hw}")

    # Crop and average-pool each ROI box into (K, C, out_h, out_w)
    roi_attrs = [
        attr_str("coordinate_transformation_mode", "half_pixel"),
        attr_str("mode", "avg"),
        attr_int("output_height", out_h),
        attr_int("output_width", out_w),
        attr_int("sampling_ratio", int(sampling_ratio)),
        attr_float("spatial_scale", float(spatial_scale)),
    ]
    roi_shape = (rois.shape[0], image.shape[1], out_h, out_w)
    cur = gb.node("RoiAlign", [image, rois, batch_indices], [("roi_raw", image.dtype, roi_shape)], roi_attrs)  # type: ignore[assignment]

    if masks is not None:
        m_bidx = mask_batch_indices if mask_batch_indices is not None else batch_indices
        # Scale box coordinates from image (H, W) into mask (Hm, Wm) so arbitrary mask resolutions align
        img_shape = gb.node("Shape", [image], [("img_shape", np.int64, (4,))])
        mask_shape = gb.node("Shape", [masks], [("mask_shape", np.int64, (4,))])
        s2, e4 = gb.const(np.array([2], np.int64), "hw_s2"), gb.const(np.array([4], np.int64), "hw_e4")
        img_hw_i = gb.node("Slice", [img_shape, s2, e4], [("img_hw_i", np.int64, (2,))])
        mask_hw_i = gb.node("Slice", [mask_shape, s2, e4], [("mask_hw_i", np.int64, (2,))])
        img_hw = cast(gb, img_hw_i, image.dtype)  # type: ignore[arg-type]
        mask_hw = cast(gb, mask_hw_i, image.dtype)  # type: ignore[arg-type]
        hw_ratio = gb.node("Div", [mask_hw, img_hw], [("hw_ratio", image.dtype, (2,))])
        roi_scale = gb.node("Gather", [hw_ratio, gb.const(np.array([1, 0, 1, 0], np.int64), "whwh_idx")], [("roi_scale", image.dtype, (4,))], [attr_int("axis", 0)])
        mask_rois = gb.node("Mul", [rois, roi_scale], [("mask_rois", image.dtype, rois.shape)])

        # Threshold aligned soft masks and zero out background pixels in each cropped ROI
        mask_out_shape = (rois.shape[0], 1, out_h, out_w)
        roi_mask = gb.node("RoiAlign", [masks, mask_rois, m_bidx], [("roi_mask_raw", masks.dtype, mask_out_shape)], roi_attrs)
        mask_bool = gb.node("Greater", [roi_mask, gb.const(np.array(mask_threshold, dtype=masks.dtype), "mask_thresh")], [("roi_mask_bool", np.bool_, mask_out_shape)])
        mask_bin = cast(gb, mask_bool, image.dtype)  # type: ignore[arg-type]
        cur = gb.node("Mul", [cur, mask_bin], [("roi_masked", image.dtype, roi_shape)])  # type: ignore[assignment]

    return _apply_roi_norm(gb, cur, mean, std)


def roi_grid_sample(
    gb: GraphBuilder,
    image: GraphTensor,
    rois: GraphTensor,
    inv_wh: GraphTensor,
    output_hw: tuple[int, int],
    *,
    masks: GraphTensor | None = None,
    mask_threshold: float = 0.5,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> GraphTensor:
    """Crop and resize `K` ROIs from a single `(1, C, H, W)` image via `GridSample`.

    Executes `GridSample` internally in `float32` (then casts back to `image.dtype`)
    because ONNX Runtime CUDA lacks an FP16 `GridSample` kernel.

    Args:
        gb: `GraphBuilder` instance for constructing the graph.
        image: Single-frame NCHW `GraphTensor` of shape `(1, C, H, W)`.
        rois: Bounding box `GraphTensor` of shape `(K, 4)` in `[x1, y1, x2, y2]` order.
        inv_wh: Inverse frame scale `GraphTensor` of shape `(1, 1, 1, 2)` holding `[2/W, 2/H]`.
        output_hw: Target `(height, width)` for each cropped ROI.
        masks: Optional `(K, 1, Hm, Wm)` mask `GraphTensor` thresholded at `mask_threshold`.
        mask_threshold: Threshold applied to sampled masks before zeroing background pixels.
        mean: Optional per-channel mean subtracted after cropping and masking.
        std: Optional per-channel standard deviation dividing centered ROI outputs.

    Returns:
        Cropped ROI `GraphTensor` of shape `(K, C, out_h, out_w)` matching `image.dtype`.
    """
    out_h, out_w = int(output_hw[0]), int(output_hw[1])
    if len(image.shape) != 4 or not isinstance(image.shape[1], int):
        raise ValueError(f"Expected 4D NCHW image tensor with static channels, got {image.shape}")
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"output_hw must be positive, got {output_hw}")

    ch = image.shape[1]
    work_dtype = np.dtype(np.float32)

    # Precompute normalized bin centers in [0, 1]^2 for bilinear ROI grid mapping
    u_bin = (np.arange(out_w, dtype=np.float32) + 0.5) / float(out_w)
    v_bin = (np.arange(out_h, dtype=np.float32) + 0.5) / float(out_h)
    gv, gu = np.meshgrid(v_bin, u_bin, indexing="ij")
    base_grid = gb.const(np.stack((gu, gv), axis=-1)[None, ...].astype(work_dtype), "base_grid")

    img_f32 = cast(gb, image, work_dtype)
    rois_f32 = cast(gb, rois, work_dtype)
    inv_wh_f32 = cast(gb, inv_wh, work_dtype)

    # Map [0, 1]^2 grid points into pixel boxes [p1, p2] and normalize into [-1, 1] for GridSample
    ax1 = gb.const(np.array([1], dtype=np.int64), "axis_1")
    p1_2d = gb.node("Slice", [rois_f32, gb.const(np.array([0], np.int64), "gs_s0"), gb.const(np.array([2], np.int64), "gs_e2"), ax1], [("p1_2d", work_dtype, (rois.shape[0], 2))])
    p2_2d = gb.node("Slice", [rois_f32, gb.const(np.array([2], np.int64), "gs_s2"), gb.const(np.array([4], np.int64), "gs_e4"), ax1], [("p2_2d", work_dtype, (rois.shape[0], 2))])
    p_shape = gb.const(np.array([-1, 1, 1, 2], dtype=np.int64), "p_shape")
    p1 = gb.node("Reshape", [p1_2d, p_shape], [("p1", work_dtype, (rois.shape[0], 1, 1, 2))])
    p2 = gb.node("Reshape", [p2_2d, p_shape], [("p2", work_dtype, (rois.shape[0], 1, 1, 2))])
    wh = gb.node("Sub", [p2, p1], [("wh", work_dtype, (rois.shape[0], 1, 1, 2))])
    scaled_grid = gb.node("Mul", [base_grid, wh], [("scaled_grid", work_dtype, (rois.shape[0], out_h, out_w, 2))])
    pts_px = gb.node("Add", [scaled_grid, p1], [("pts_px", work_dtype, (rois.shape[0], out_h, out_w, 2))])
    pts_norm_2 = gb.node("Mul", [pts_px, inv_wh_f32], [("pts_norm_2", work_dtype, (rois.shape[0], out_h, out_w, 2))])
    grid_k = gb.node("Sub", [pts_norm_2, gb.const(np.array(1.0, dtype=work_dtype), "one_const")], [("grid_k", work_dtype, (rois.shape[0], out_h, out_w, 2))])

    # Flatten K ROI grids along height into (1, K*out_h, out_w, 2) so one GridSample crops all ROIs
    grid_flat = gb.node("Reshape", [grid_k, gb.const(np.array([1, -1, out_w, 2], np.int64), "grid_flat_shape")], [("grid_flat", work_dtype, (1, "K_H", out_w, 2))])
    gs_attrs = [attr_str("mode", "bilinear"), attr_str("padding_mode", "zeros"), attr_int("align_corners", 0)]
    sampled_flat = gb.node("GridSample", [img_f32, grid_flat], [("sampled_flat", work_dtype, (1, ch, "K_H", out_w))], gs_attrs)
    sampled_5d = gb.node("Reshape", [sampled_flat, gb.const(np.array([1, ch, -1, out_h, out_w], np.int64), "out_5d_shape")], [("sampled_5d", work_dtype, (1, ch, rois.shape[0], out_h, out_w))])
    sampled_5d_t = gb.node("Transpose", [sampled_5d], [("sampled_5d_t", work_dtype, (rois.shape[0], ch, out_h, out_w, 1))], [attr_ints("perm", [2, 1, 3, 4, 0])])
    roi_shape = (rois.shape[0], ch, out_h, out_w)
    cur = gb.node("Squeeze", [sampled_5d_t, gb.const(np.array([4], np.int64), "axis_4")], [("roi_raw", work_dtype, roi_shape)])  # type: ignore[assignment]

    if masks is not None:
        # Sample each (K, 1, Hm, Wm) mask with the exact same [-1, 1] ROI grid and zero background
        masks_f32 = cast(gb, masks, work_dtype)
        mask_out_shape = (rois.shape[0], 1, out_h, out_w)
        roi_mask = gb.node("GridSample", [masks_f32, grid_k], [("roi_mask_raw", work_dtype, mask_out_shape)], gs_attrs)
        mask_bool = gb.node("Greater", [roi_mask, gb.const(np.array(mask_threshold, dtype=work_dtype), "mask_thresh")], [("roi_mask_bool", np.bool_, mask_out_shape)])
        mask_bin = cast(gb, mask_bool, work_dtype)
        cur = gb.node("Mul", [cur, mask_bin], [("roi_masked", work_dtype, roi_shape)])  # type: ignore[assignment]

    cur = _apply_roi_norm(gb, cur, mean, std)
    return cast(gb, cur, image.dtype)

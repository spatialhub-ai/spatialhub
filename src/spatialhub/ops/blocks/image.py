"""Composable NCHW/channel-axis ONNX image preprocessing graph blocks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from spatialhub.core.graph import GraphBuilder, GraphTensor, attr_int, attr_str
from .tensor import cast, cast_clamped

_COLOR_CHANNELS: dict[str, tuple[str, ...]] = {
    "RGB": ("R", "G", "B"),
    "BGR": ("B", "G", "R"),
    "RGBA": ("R", "G", "B", "A"),
    "BGRA": ("B", "G", "R", "A"),
    "GRAY": ("Y",),
}


def _replace_axis(shape: tuple[int | str, ...], axis: int, new_dim: int) -> tuple[int | str, ...]:
    """Return a shape tuple with the dimension at `axis` replaced by `new_dim`."""
    return tuple(new_dim if i == axis else dim for i, dim in enumerate(shape))


def _opaque_alpha_like(gb: GraphBuilder, single_ch: GraphTensor, alpha_val: int | float | None = None) -> GraphTensor:
    """Create an opaque alpha channel tensor matching `single_ch` spatial dimensions."""
    dtype = single_ch.dtype
    if alpha_val is None:
        alpha_val = 255 if dtype == np.dtype(np.uint8) else 1.0
    alpha_arr = np.array([alpha_val], dtype=dtype)
    target_shape = gb.node("Shape", [single_ch], [("alpha_shape", np.int64, (len(single_ch.shape),))])
    return gb.node("Expand", [gb.const(alpha_arr, "alpha_val"), target_shape], [("alpha", dtype, single_ch.shape)])  # type: ignore[return-value]


def _hw_arg_to_tensor(gb: GraphBuilder, size: tuple[int, int] | GraphTensor) -> tuple[GraphTensor, tuple[int | str, int | str]]:
    """Normalize a static `(H, W)` tuple or dynamic `(2,)` int64 `GraphTensor` into a shape wire."""
    if isinstance(size, GraphTensor):
        if size.dtype != np.dtype(np.int64) or size.shape != (2,):
            raise ValueError(f"Dynamic size tensor must have shape (2,) and dtype int64, got {size}")
        return size, ("H_out", "W_out")

    out_h, out_w = int(size[0]), int(size[1])
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"Target size dimensions must be positive, got {size}")
    return gb.const(np.array([out_h, out_w], dtype=np.int64), "dst_hw"), (out_h, out_w)


def convert_color(
    gb: GraphBuilder,
    x: GraphTensor,
    src: str,
    dst: str,
    *,
    channel_axis: int = 1,
    dtype: np.dtype | type | None = None,
) -> GraphTensor:
    """
    Convert color format along `channel_axis` across RGB, BGR, RGBA, BGRA, and GRAY.
    Args:
        gb: GraphBuilder instance for constructing the graph.
        x: Input GraphTensor to be converted.
        src: Source color format (e.g., `"RGB"`, `"BGR"`, `"GRAY"`).
        dst: Destination color format (e.g., `"GRAY"`, `"RGBA"`).
        channel_axis: Axis along which color channels lie.
        dtype: Optional target dtype for the output tensor.
    Returns:
        A GraphTensor in the requested color format and dtype.
    """
    # Validate source and destination color formats
    src_mode, dst_mode = src.upper(), dst.upper()
    if src_mode not in _COLOR_CHANNELS or dst_mode not in _COLOR_CHANNELS:
        raise ValueError(f"Unsupported color conversion {src!r} -> {dst!r}")

    src_ch, dst_ch = _COLOR_CHANNELS[src_mode], _COLOR_CHANNELS[dst_mode]

    # Validate channel_axis is within the bounds of the tensor's rank
    rank = len(x.shape)
    if channel_axis < -rank or channel_axis >= rank:
        raise ValueError(f"channel_axis {channel_axis} out of bounds for rank {rank}")

    # Determine the actual axis index, accounting for negative indices
    axis = channel_axis % rank
    if isinstance(x.shape[axis], int) and x.shape[axis] != len(src_ch):
        raise ValueError(f"Expected {len(src_ch)} channels for {src_mode}, got {x.shape[axis]}")

    out_dtype = x.dtype if dtype is None else np.dtype(dtype)
    out_shape = _replace_axis(x.shape, axis, len(dst_ch))
    if src_mode == dst_mode:
        return cast(gb, x, out_dtype)

    if dst_mode == "GRAY":
        base = x
        # Drop the alpha channel first when converting RGBA/BGRA to grayscale
        if len(src_ch) == 4:
            idx3 = gb.const(np.array([0, 1, 2], dtype=np.int64), "rgb3_idx")
            base = gb.node("Gather", [x, idx3], [("drop_alpha", x.dtype, _replace_axis(x.shape, axis, 3))], [attr_int("axis", axis)])  # type: ignore[assignment]

        # Fractional luminance weights require floating-point arithmetic even for uint8 outputs
        calc_dtype = out_dtype if np.issubdtype(out_dtype, np.floating) else np.dtype(np.float32)
        work = cast(gb, base, calc_dtype)

        # BT.601 luminance weights ordered to match RGB or BGR input channels
        rgb_w = [0.299, 0.587, 0.114] if src_ch[0] == "R" else [0.114, 0.587, 0.299]
        w_shape = [1] * rank
        w_shape[axis] = 3
        weighted = gb.node("Mul", [work, gb.const(np.array(rgb_w, dtype=calc_dtype).reshape(w_shape), "luma_w")], [("luma_mul", calc_dtype, work.shape)])
        gray = gb.node("ReduceSum", [weighted, gb.const(np.array([axis], dtype=np.int64), "luma_ax")], [("gray", calc_dtype, out_shape)], [attr_int("keepdims", 1)])
        return cast_clamped(gb, gray, out_dtype)  # type: ignore[arg-type]

    # Expand single-channel GRAY to 3-channel RGB/BGR or 4-channel RGBA/BGRA with opaque alpha
    if src_mode == "GRAY":
        g = cast(gb, x, out_dtype)
        parts = [g, g, g] if len(dst_ch) == 3 else [g, g, g, _opaque_alpha_like(gb, g)]
        return gb.node("Concat", parts, [("gray_expand", out_dtype, out_shape)], [attr_int("axis", axis)])  # type: ignore[return-value]

    # Reorder or drop channels in one Gather when every target channel exists in the source
    cur = cast(gb, x, out_dtype)
    if all(ch in src_ch for ch in dst_ch):
        perm = gb.const(np.array([src_ch.index(ch) for ch in dst_ch], dtype=np.int64), "ch_perm")
        return gb.node("Gather", [cur, perm], [("color_cvt", out_dtype, out_shape)], [attr_int("axis", axis)])  # type: ignore[return-value]

    # 3-channel RGB/BGR -> 4-channel RGBA/BGRA: reorder RGB if needed then append opaque alpha
    if src_ch[:3] != dst_ch[:3]:
        perm3 = gb.const(np.array([src_ch.index(ch) for ch in dst_ch[:3]], dtype=np.int64), "ch_swap3")
        cur = gb.node("Gather", [cur, perm3], [("rgb_swap", out_dtype, _replace_axis(cur.shape, axis, 3))], [attr_int("axis", axis)])  # type: ignore[assignment]
    ch0 = gb.node("Slice", [cur, gb.const(np.array([0], dtype=np.int64), "s0"), gb.const(np.array([1], dtype=np.int64), "e1"), gb.const(np.array([axis], dtype=np.int64), "ax")], [("ch0", out_dtype, _replace_axis(cur.shape, axis, 1))])  # type: ignore[assignment]
    alpha = _opaque_alpha_like(gb, ch0)
    return gb.node("Concat", [cur, alpha], [("color_rgba", out_dtype, out_shape)], [attr_int("axis", axis)])  # type: ignore[return-value]


def resize(
    gb: GraphBuilder,
    x: GraphTensor,
    size: tuple[int, int] | GraphTensor,
    *,
    mode: Literal["linear", "nearest"] = "linear",
) -> GraphTensor:
    """
    Resize an NCHW tensor `(N, C, H, W)` to static or dynamic `(out_h, out_w)`.
    Args:
        gb: GraphBuilder instance for constructing the graph.
        x: Input 4D NCHW GraphTensor.
        size: Target `(height, width)` tuple or dynamic `(2,)` int64 `GraphTensor`.
        mode: Interpolation mode, either `"linear"` or `"nearest"`.
    Returns:
        A resized 4D NCHW GraphTensor preserving `x.dtype`.
    """
    # Validate tensor rank and interpolation mode
    if len(x.shape) != 4:
        raise ValueError(f"Expected 4D NCHW tensor, got shape {x.shape}")
    if mode not in ("linear", "nearest"):
        raise ValueError(f"mode must be 'linear' or 'nearest', got {mode!r}")

    hw_tensor, out_hw = _hw_arg_to_tensor(gb, size)

    # Bilinear interpolation requires float tensors; cast integer inputs temporarily
    work = cast(gb, x, np.float32) if (mode == "linear" and np.issubdtype(x.dtype, np.integer)) else x

    # Extract dynamic `(N, C)` dims and concatenate with `[out_h, out_w]` for ONNX Resize
    shape = gb.node("Shape", [work], [("shape", np.int64, (4,))])
    nc = gb.node("Slice", [shape, gb.const(np.array([0], np.int64), "s0"), gb.const(np.array([2], np.int64), "e2")], [("nc", np.int64, (2,))])
    sizes = gb.node("Concat", [nc, hw_tensor], [("sizes", np.int64, (4,))], [attr_int("axis", 0)])

    # Empty `roi` and `scales` inputs are required by opset-17 Resize when specifying `sizes`
    out_shape = (x.shape[0], x.shape[1], out_hw[0], out_hw[1])
    resized = gb.node(
        "Resize",
        [work, gb.const(np.empty((0,), np.float32), "roi"), gb.const(np.empty((0,), np.float32), "scales"), sizes],
        [("resized", work.dtype, out_shape)],
        [attr_str("coordinate_transformation_mode", "half_pixel"), attr_str("mode", mode)],
    )
    return cast_clamped(gb, resized, x.dtype)  # type: ignore[arg-type]


def letterbox(
    gb: GraphBuilder,
    x: GraphTensor,
    size: tuple[int, int] | GraphTensor,
    *,
    pad_value: float = 0.0,
) -> GraphTensor:
    """
    Aspect-preserving bilinear resize with symmetric constant padding for NCHW tensors.
    Args:
        gb: GraphBuilder instance for constructing the graph.
        x: Input 4D NCHW GraphTensor.
        size: Target `(height, width)` tuple or dynamic `(2,)` int64 `GraphTensor`.
        pad_value: Constant fill value in `x`'s pixel scale.
    Returns:
        A letterboxed 4D NCHW GraphTensor preserving `x.dtype`.
    """
    # Validate tensor rank before inspecting spatial dims
    if len(x.shape) != 4:
        raise ValueError(f"Expected 4D NCHW tensor, got shape {x.shape}")

    dst_hw, out_hw = _hw_arg_to_tensor(gb, size)

    # Bilinear resize requires floating-point values; cast integer inputs temporarily
    work = cast(gb, x, np.float32) if np.issubdtype(x.dtype, np.integer) else x
    shape = gb.node("Shape", [work], [("shape", np.int64, (4,))])
    nc = gb.node("Slice", [shape, gb.const(np.array([0], np.int64), "s0"), gb.const(np.array([2], np.int64), "e2")], [("nc", np.int64, (2,))])
    src_hw = gb.node("Slice", [shape, gb.const(np.array([2], np.int64), "s2"), gb.const(np.array([4], np.int64), "e4")], [("src_hw", np.int64, (2,))])

    # Compute aspect-preserving scaled height and width clamped to [1, dst_hw]
    src_f32 = gb.node("Cast", [src_hw], [("src_f32", np.float32, (2,))], [attr_int("to", 1)])
    dst_f32 = gb.node("Cast", [dst_hw], [("dst_f32", np.float32, (2,))], [attr_int("to", 1)])
    ratios = gb.node("Div", [dst_f32, src_f32], [("ratios", np.float32, (2,))])
    scale = gb.node("ReduceMin", [ratios], [("lb_scale", np.float32, (1,))], [attr_int("keepdims", 1)])
    scaled = gb.node("Mul", [src_f32, scale], [("scaled", np.float32, (2,))])
    rounded = gb.node("Round", [scaled], [("rounded", np.float32, (2,))])
    new_hw = gb.node("Cast", [rounded], [("new_i64", np.int64, (2,))], [attr_int("to", 7)])
    new_hw = gb.node("Max", [new_hw, gb.const(np.array([1], np.int64), "one")], [("low", np.int64, (2,))])
    new_hw = gb.node("Min", [new_hw, dst_hw], [("new_hw", np.int64, (2,))])
    lb_sizes = gb.node("Concat", [nc, new_hw], [("lb_sizes", np.int64, (4,))], [attr_int("axis", 0)])

    # Resize the image to the rounded aspect-preserving inner size
    resized = gb.node(
        "Resize",
        [work, gb.const(np.empty((0,), np.float32), "roi"), gb.const(np.empty((0,), np.float32), "scales"), lb_sizes],
        [("lb_resized", work.dtype, (x.shape[0], x.shape[1], "H_lb", "W_lb"))],
        [attr_str("coordinate_transformation_mode", "half_pixel"), attr_str("mode", "linear")],
    )

    # Split remaining border padding evenly across top/bottom and left/right (extra pixel goes after)
    total_pad = gb.node("Sub", [dst_hw, new_hw], [("total_pad", np.int64, (2,))])
    pad_before = gb.node("Div", [total_pad, gb.const(np.array([2], np.int64), "two")], [("pad_before", np.int64, (2,))])
    pad_after = gb.node("Sub", [total_pad, pad_before], [("pad_after", np.int64, (2,))])

    # Format ONNX 8-element pads vector [N_pre, C_pre, H_pre, W_pre, N_post, C_post, H_post, W_post]
    zp = gb.const(np.array([0, 0], np.int64), "zp")
    pads = gb.node("Concat", [zp, pad_before, zp, pad_after], [("lb_pads", np.int64, (8,))], [attr_int("axis", 0)])
    pad_c = gb.const(np.array(pad_value, dtype=work.dtype), "pad_val")
    out_shape = (x.shape[0], x.shape[1], out_hw[0], out_hw[1])
    padded = gb.node("Pad", [resized, pads, pad_c], [("letterboxed", work.dtype, out_shape)], [attr_str("mode", "constant")])
    return cast_clamped(gb, padded, x.dtype)  # type: ignore[arg-type]


def pad_to_multiple(
    gb: GraphBuilder,
    x: GraphTensor,
    multiple: int | GraphTensor,
    *,
    pad_value: float = 0.0,
) -> GraphTensor:
    """
    Right/bottom pad NCHW spatial dimensions to a multiple of `multiple` (no-op if already aligned).
    Args:
        gb: GraphBuilder instance for constructing the graph.
        x: Input 4D NCHW GraphTensor.
        multiple: Positive integer divisor or dynamic `(1,)` int64 `GraphTensor`.
        pad_value: Constant fill value for padded borders.
    Returns:
        An aligned 4D NCHW GraphTensor preserving `x.dtype`.
    """
    # Validate tensor rank and alignment multiple
    if len(x.shape) != 4:
        raise ValueError(f"Expected 4D NCHW tensor, got shape {x.shape}")

    if isinstance(multiple, GraphTensor):
        if multiple.dtype != np.dtype(np.int64) or multiple.shape != (1,):
            raise ValueError(f"Dynamic multiple tensor must have shape (1,) and dtype int64, got {multiple}")
        mult_t = multiple
        out_hw: tuple[int | str, int | str] = ("H_aligned", "W_aligned")
    else:
        m = int(multiple)
        if m <= 0:
            raise ValueError(f"pad_to_multiple must be positive, got {multiple}")
        if m == 1:
            return x
        h_dim, w_dim = x.shape[2], x.shape[3]
        # Skip padding nodes when static dimensions are already divisible by m
        if isinstance(h_dim, int) and isinstance(w_dim, int):
            if h_dim % m == 0 and w_dim % m == 0:
                return x
            out_hw = (((h_dim + m - 1) // m) * m, ((w_dim + m - 1) // m) * m)
        else:
            out_hw = ("H_aligned", "W_aligned")
        mult_t = gb.const(np.array([m], dtype=np.int64), "align_mult")

    # Compute bottom/right padding as (m - (dim % m)) % m so aligned dims are never over-padded
    shape = gb.node("Shape", [x], [("align_shape", np.int64, (4,))])
    cur_hw = gb.node("Slice", [shape, gb.const(np.array([2], np.int64), "s2"), gb.const(np.array([4], np.int64), "e4")], [("cur_hw", np.int64, (2,))])
    rem = gb.node("Mod", [cur_hw, mult_t], [("hw_rem", np.int64, (2,))])
    diff = gb.node("Sub", [mult_t, rem], [("hw_diff", np.int64, (2,))])
    pad_rem = gb.node("Mod", [diff, mult_t], [("pad_rem", np.int64, (2,))])

    # Build 8-element ONNX pads [0, 0, 0, 0, 0, 0, pad_h, pad_w] applying padding only to bottom/right
    pads = gb.node("Concat", [gb.const(np.array([0, 0, 0, 0], np.int64), "z4"), gb.const(np.array([0, 0], np.int64), "z2"), pad_rem], [("align_pads", np.int64, (8,))], [attr_int("axis", 0)])
    pad_c = gb.const(np.array(pad_value, dtype=x.dtype), "pad_val")
    out_shape = (x.shape[0], x.shape[1], out_hw[0], out_hw[1])
    return gb.node("Pad", [x, pads, pad_c], [("aligned", x.dtype, out_shape)], [attr_str("mode", "constant")])  # type: ignore[return-value]


def normalize(
    gb: GraphBuilder,
    x: GraphTensor,
    *,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    scale: float = 1.0,
) -> GraphTensor:
    """
    Scale and channel-normalize a floating-point NCHW tensor (`x * (scale / std) - (mean / std)`).
    Args:
        gb: GraphBuilder instance for constructing the graph.
        x: Input 4D floating-point NCHW GraphTensor with static channel count.
        mean: Per-channel mean values subtracted after scaling.
        std: Per-channel standard deviations dividing centered values.
        scale: Scalar multiplier applied before subtracting `mean`.
    Returns:
        A normalized 4D NCHW GraphTensor preserving `x.dtype`.
    """
    # Validate NCHW layout, static channel count, and floating-point dtype
    if len(x.shape) != 4 or not isinstance(x.shape[1], int):
        raise ValueError(f"Expected 4D NCHW tensor with static channel count, got shape {x.shape}")
    if not np.issubdtype(x.dtype, np.floating):
        raise TypeError(f"normalize requires floating-point tensor, got {x.dtype}")

    # Validate per-channel mean/std counts and ensure std values are strictly positive
    ch = x.shape[1]
    resolved_mean = (0.0,) * ch if mean is None else tuple(float(v) for v in mean)
    resolved_std = (1.0,) * ch if std is None else tuple(float(v) for v in std)
    if len(resolved_mean) != ch or len(resolved_std) != ch:
        raise ValueError(f"mean and std must match channels={ch}, got {len(resolved_mean)} and {len(resolved_std)}")
    if any(s <= 0.0 for s in resolved_std):
        raise ValueError(f"std values must be positive, got {resolved_std}")

    mean_arr = np.asarray(resolved_mean, dtype=np.float32).reshape(1, ch, 1, 1)
    std_arr = np.asarray(resolved_std, dtype=np.float32).reshape(1, ch, 1, 1)

    # Fold scale / std and mean / std into at most one Mul + Sub pair, skipping identity ops
    scale_arr = (np.float32(scale) / std_arr).astype(x.dtype)
    bias_arr = (mean_arr / std_arr).astype(x.dtype)

    cur = x
    if not np.all(scale_arr == 1.0):
        cur = gb.node("Mul", [cur, gb.const(scale_arr, "norm_scale")], [("scaled", x.dtype, x.shape)])  # type: ignore[assignment]
    if not np.all(bias_arr == 0.0):
        cur = gb.node("Sub", [cur, gb.const(bias_arr, "norm_bias")], [("normalized", x.dtype, x.shape)])  # type: ignore[assignment]
    return cur

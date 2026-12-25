"""Composable tensor-level ONNX graph blocks for layout transposition and dtype casting."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from spatialhub.core.graph import ONNX_ELEM_TYPE_MAP, GraphBuilder, GraphTensor, attr_int, attr_ints


def transpose(gb: GraphBuilder, x: GraphTensor, perm: Sequence[int]) -> GraphTensor:
    """
    Transpose tensor `x` according to the given permutation `perm`.
    Raises ValueError if `perm` is not a valid permutation of the axes of `x`.
    Args:
        gb: GraphBuilder instance for constructing the graph.
        x: Input GraphTensor to be transposed.
        perm: Sequence of integers representing the desired axis order.
    Returns:
        A new GraphTensor representing the transposed tensor.
    """
    perm_tuple = tuple(int(ax) for ax in perm)
    rank = len(x.shape)

    # Validate that perm is a valid permutation of the axes
    if len(perm_tuple) != rank or sorted(perm_tuple) != list(range(rank)):
        raise ValueError(f"perm must be a permutation of 0..{rank - 1}, got {perm}")

    # If the permutation is the identity, return the original tensor
    if perm_tuple == tuple(range(rank)):
        return x

    # Compute the output shape after transposition
    out_shape = tuple(x.shape[i] for i in perm_tuple)
    return gb.node("Transpose", [x], [("transposed", x.dtype, out_shape)], [attr_ints("perm", perm_tuple)])  # type: ignore[return-value]


def cast(gb: GraphBuilder, x: GraphTensor, dtype: np.dtype | type) -> GraphTensor:
    """
    Cast tensor `x` to the specified `dtype`. If `x` is already of the target dtype, it is returned unchanged.
    Args:
        gb: GraphBuilder instance for constructing the graph.
        x: Input GraphTensor to be cast.
        dtype: Target NumPy dtype or type to cast `x` to.
    Returns:
        A new GraphTensor representing the casted tensor.
    """
    # Validate that the target dtype is supported for ONNX casting
    target_dtype = np.dtype(dtype)
    if target_dtype not in ONNX_ELEM_TYPE_MAP:
        raise ValueError(f"Unsupported ONNX dtype {target_dtype}")

    # If the tensor is already of the target dtype, return it unchanged
    if x.dtype == target_dtype:
        return x

    return gb.node("Cast", [x], [("cast", target_dtype, x.shape)], [attr_int("to", ONNX_ELEM_TYPE_MAP[target_dtype])])  # type: ignore[return-value]


def cast_clamped(gb: GraphBuilder, x: GraphTensor, target_dtype: np.dtype) -> GraphTensor:
    """
    Cast tensor `x` to `target_dtype`, rounding and clamping `[0, 255]` for integer targets.
    Args:
        gb: GraphBuilder instance for constructing the graph.
        x: Input GraphTensor in a floating-point or integer dtype.
        target_dtype: Desired output NumPy dtype.
    Returns:
        A GraphTensor cast to `target_dtype`.
    """
    # Integer outputs require rounding and clamping so float interpolation never wraps around
    if np.issubdtype(target_dtype, np.integer):
        x = gb.node("Round", [x], [("round", x.dtype, x.shape)])  # type: ignore[assignment]
        lo = gb.const(np.array(0.0, dtype=x.dtype), "clip_lo")
        hi = gb.const(np.array(255.0, dtype=x.dtype), "clip_hi")
        x = gb.node("Clip", [x, lo, hi], [("clip", x.dtype, x.shape)])  # type: ignore[assignment]
    return cast(gb, x, target_dtype)

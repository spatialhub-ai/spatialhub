"""Composable ONNX vector normalization, similarity, and Top-K graph blocks."""

from __future__ import annotations

import numpy as np

from spatialhub.core.graph import GraphBuilder, GraphTensor, attr_int, attr_ints
from .tensor import cast


def l2_normalize(gb: GraphBuilder, x: GraphTensor, *, eps: float = 1e-6) -> GraphTensor:
    """L2-normalize `x` along its trailing dimension, returning a `float32` tensor.

    Args:
        gb: `GraphBuilder` instance for constructing the graph.
        x: Input floating-point `GraphTensor` (`float32` or `float16`) of rank >= 1.
        eps: Lower clamp on L2 norm to guard against zero vectors.

    Returns:
        Unit-norm `float32` `GraphTensor` with the same shape as `x`.

    Raises:
        ValueError: If `x` has rank 0 or `eps <= 0`.
        TypeError: If `x.dtype` is not `float32` or `float16`.
    """
    # Validate tensor rank, floating dtype, and positive epsilon
    if len(x.shape) == 0:
        raise ValueError("l2_normalize requires a tensor with rank >= 1")
    if x.dtype not in (np.dtype(np.float32), np.dtype(np.float16)):
        raise TypeError(f"l2_normalize requires float32 or float16 input, got {x.dtype}")
    if eps <= 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps}")

    # Accumulate squared norms in float32 to prevent fp16 overflow on large embeddings
    work = cast(gb, x, np.float32)
    sq = gb.node("Mul", [work, work], [("sq", np.float32, work.shape)])
    sum_axes = gb.const(np.array([-1], dtype=np.int64), "l2_axes")
    sq_sum_shape = (*work.shape[:-1], 1)
    sq_sum = gb.node("ReduceSum", [sq, sum_axes], [("sq_sum", np.float32, sq_sum_shape)], [attr_int("keepdims", 1)])
    norm = gb.node("Sqrt", [sq_sum], [("l2_norm", np.float32, sq_sum_shape)])

    # Clamp zero-vector norms to eps so division never produces NaNs
    safe_norm = gb.node("Max", [norm, gb.const(np.array(eps, dtype=np.float32), "l2_eps")], [("safe_norm", np.float32, sq_sum_shape)])
    return gb.node("Div", [work, safe_norm], [("normalized", np.float32, work.shape)])  # type: ignore[return-value]


def cosine_similarity(gb: GraphBuilder, queries: GraphTensor, database: GraphTensor) -> GraphTensor:
    """Compute `(Q, N)` pairwise dot-product / cosine similarity between two 2D tensors.

    Expects unit-normalized `(Q, D)` queries and `(N, D)` database vectors of matching
    floating-point dtype (`float32` or `float16`).

    Args:
        gb: `GraphBuilder` instance for constructing the graph.
        queries: Query matrix `GraphTensor` of shape `(Q, D)`.
        database: Database matrix `GraphTensor` of shape `(N, D)`.

    Returns:
        Pairwise similarity `GraphTensor` of shape `(Q, N)`.

    Raises:
        ValueError: If either tensor is not 2D or static feature dimensions mismatch.
        TypeError: If tensor dtypes mismatch or are not floating-point.
    """
    # Validate rank, matching floating dtype, and compatible static feature dimension
    if len(queries.shape) != 2 or len(database.shape) != 2:
        raise ValueError(f"Expected 2D tensors, got {queries.shape} and {database.shape}")
    if queries.dtype != database.dtype or not np.issubdtype(queries.dtype, np.floating):
        raise TypeError(f"Expected matching floating dtypes, got {queries.dtype} and {database.dtype}")
    if isinstance(queries.shape[1], int) and isinstance(database.shape[1], int) and queries.shape[1] != database.shape[1]:
        raise ValueError(f"Descriptor dim mismatch: queries={queries.shape[1]}, database={database.shape[1]}")

    # Transpose database (N, D) -> (D, N) and multiply (Q, D) @ (D, N) -> (Q, N)
    db_t = gb.node("Transpose", [database], [("db_t", database.dtype, (database.shape[1], database.shape[0]))], [attr_ints("perm", [1, 0])])
    return gb.node("MatMul", [queries, db_t], [("similarity", queries.dtype, (queries.shape[0], database.shape[0]))])  # type: ignore[return-value]


def topk(
    gb: GraphBuilder,
    values: GraphTensor,
    k: int | GraphTensor,
    *,
    largest: bool = True,
    sorted: bool = True,
) -> tuple[GraphTensor, GraphTensor]:
    """Select top-`k` values and `int64` indices along the last axis.

    Args:
        gb: `GraphBuilder` instance for constructing the graph.
        values: Input `GraphTensor` of rank >= 1.
        k: Positive integer count or dynamic `(1,)` `int64` `GraphTensor`.
        largest: If True, return the largest values; otherwise return the smallest.
        sorted: If True, return entries sorted along the last axis.

    Returns:
        Tuple `(scores, indices)` where `indices` has dtype `int64`.

    Raises:
        ValueError: If `values` has rank 0 or `k` is invalid.
    """
    # Validate rank and normalize static or runtime k into an int64 (1,) tensor
    if len(values.shape) == 0:
        raise ValueError("topk requires a tensor with rank >= 1")

    if isinstance(k, GraphTensor):
        if k.dtype != np.dtype(np.int64) or k.shape != (1,):
            raise ValueError(f"Dynamic k tensor must have shape (1,) and dtype int64, got {k}")
        k_tensor = k
        out_last: int | str = "K"
    else:
        k_int = int(k)
        if k_int <= 0:
            raise ValueError(f"k must be positive, got {k}")
        k_tensor = gb.const(np.array([k_int], dtype=np.int64), "topk_k")
        out_last = k_int

    # Select top-k values and int64 indices along the trailing dimension
    out_shape = (*values.shape[:-1], out_last)
    scores, indices = gb.node(
        "TopK",
        [values, k_tensor],
        [("topk_scores", values.dtype, out_shape), ("topk_indices", np.int64, out_shape)],
        [attr_int("axis", -1), attr_int("largest", 1 if largest else 0), attr_int("sorted", 1 if sorted else 0)],
    )  # type: ignore[misc]
    return scores, indices

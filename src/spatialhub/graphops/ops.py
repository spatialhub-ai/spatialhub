"""GPU-resident vector normalization, cosine similarity, and Top-K ONNX operators."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from spatialhub.core.blocks.ops import cosine_similarity, l2_normalize, topk
from spatialhub.core.graph import GraphBuilder
from spatialhub.core.runtime import GraphOp
from spatialhub.core.tensor import DeviceTensor, as_device_tensor


def _validate_2d_float(name: str, tensor: DeviceTensor, expected_dtype: np.dtype) -> None:
    if tensor.ndim != 2:
        raise ValueError(f"Expected 2D {name} tensor of shape (N, D), got shape {tensor.shape}")
    if tensor.dtype != expected_dtype:
        raise TypeError(f"Expected {name} dtype {expected_dtype}, got {tensor.dtype}")


class L2Normalizer(GraphOp):
    """Normalizes vectors along their last axis to unit L2 length on device."""

    def __init__(
        self,
        *,
        ndim: int = 2,
        input_dtype: np.dtype | type = np.float32,
        eps: float = 1e-6,
        providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
        session_options: ort.SessionOptions | None = None,
        trt_cache_dir: str | Path | None = None,
        trt_fp16: bool = True,
    ) -> None:
        """Build an opset-17 ONNX L2-normalization subgraph bound through IOBindingRunner.

        Args:
            ndim: Expected tensor rank (default: `2` for `(B, D)` vectors).
            input_dtype: Input element dtype (`np.float32` or `np.float16`).
                Outputs are always `np.float32` to avoid `fp16` overflow when summing squares.
            eps: Lower clamp on L2 norm to guard against zero vectors (default: `1e-6`).
            providers: Execution provider specification forwarded to `resolve_execution_providers`.
            session_options: Optional custom ONNX Runtime SessionOptions.
            trt_cache_dir: Optional TensorRT engine cache directory.
            trt_fp16: Enable FP16 when TensorRT caching is configured.
        """
        if ndim <= 0:
            raise ValueError(f"ndim must be positive, got {ndim}")
        in_np_dtype = np.dtype(input_dtype)
        if in_np_dtype not in (np.dtype(np.float32), np.dtype(np.float16)):
            raise ValueError(f"Unsupported input_dtype {in_np_dtype}. Expected float32 or float16.")
        if eps <= 0.0:
            raise ValueError(f"eps must be strictly positive, got {eps}")

        self._ndim = int(ndim)
        self._input_dtype = in_np_dtype
        dims = tuple(f"d{i}" for i in range(self._ndim))

        # Build a dynamic-rank ONNX L2-normalization subgraph
        gb = GraphBuilder("gpu_l2_normalizer")
        vec = gb.input("vectors", in_np_dtype, dims)
        out = l2_normalize(gb, vec, eps=eps)
        super().__init__(
            gb.build({"normalized": out}),
            providers=providers,
            session_options=session_options,
            trt_cache_dir=trt_cache_dir,
            trt_fp16=trt_fp16,
        )

    def run(
        self,
        vectors: DeviceTensor | np.ndarray,
        *,
        out: DeviceTensor | None = None,
        sync: bool = False,
    ) -> DeviceTensor:
        """L2-normalize `vectors` along the last axis and return `float32` unit vectors.

        Args:
            vectors: Input floating-point tensor matching configured rank and dtype.
            out: Optional pre-allocated `float32` output `DeviceTensor` (e.g., a pool slice).
            sync: Whether to synchronize device execution before returning.

        Returns:
            Unit-norm `float32` `DeviceTensor` with the same shape as `vectors`.
        """
        dt = as_device_tensor(vectors)
        if dt.ndim != self._ndim:
            raise ValueError(f"Expected {self._ndim}D tensor, got shape {dt.shape}")
        if dt.dtype != self._input_dtype:
            raise TypeError(f"Expected dtype {self._input_dtype}, got {dt.dtype}")

        # Write directly into caller-provided pre-allocated buffer when given (avoids extra copy)
        if out is not None:
            if out.shape != dt.shape:
                raise ValueError(f"Expected out shape {dt.shape}, got {out.shape}")
            if out.dtype != np.dtype(np.float32):
                raise TypeError(f"Expected out dtype float32, got {out.dtype}")
            self._runner.bind_output("normalized", buffer=out)
            try:
                self._runner.run({"vectors": dt}, sync=sync)
            finally:
                self._runner.clear_binding()
            return out

        return self._runner.run({"vectors": dt}, sync=sync)["normalized"]


class CosineSimilarity(GraphOp):
    """Computes pairwise dot-product / cosine similarity matrices on device.

    Expects L2-normalized `(Q, D)` and `(N, D)` float32 matrices; use `L2Normalizer`
    once when populating a descriptor bank to avoid redundant norms per query.
    """

    def __init__(
        self,
        *,
        providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
        session_options: ort.SessionOptions | None = None,
        trt_cache_dir: str | Path | None = None,
        trt_fp16: bool = True,
    ) -> None:
        """Build an opset-17 ONNX matrix-similarity subgraph bound through IOBindingRunner.

        Args:
            providers: Execution provider specification forwarded to `resolve_execution_providers`.
            session_options: Optional custom ONNX Runtime SessionOptions.
            trt_cache_dir: Optional TensorRT engine cache directory.
            trt_fp16: Enable FP16 when TensorRT caching is configured.
        """
        # Assemble pairwise dot-product matrix graph: (Q, D) @ (N, D)^T -> (Q, N)
        gb = GraphBuilder("gpu_cosine_similarity")
        q = gb.input("queries", np.float32, ("Q", "D"))
        db = gb.input("database", np.float32, ("N", "D"))
        sim = cosine_similarity(gb, q, db)
        super().__init__(
            gb.build({"similarity": sim}),
            providers=providers,
            session_options=session_options,
            trt_cache_dir=trt_cache_dir,
            trt_fp16=trt_fp16,
        )

    def run(
        self,
        queries: DeviceTensor | np.ndarray,
        database: DeviceTensor | np.ndarray,
        *,
        sync: bool = False,
    ) -> DeviceTensor:
        """Compute `(Q, N)` cosine similarity for L2-normalized `(Q, D)` and `(N, D)` tensors.

        Args:
            queries: 2D `float32` query embedding tensor of shape `(Q, D)`.
            database: 2D `float32` database embedding tensor of shape `(N, D)`.
            sync: Whether to synchronize device execution before returning.

        Returns:
            `(Q, N)` `float32` similarity matrix `DeviceTensor`.
        """
        q_dt = as_device_tensor(queries)
        db_dt = as_device_tensor(database)
        _validate_2d_float("queries", q_dt, np.dtype(np.float32))
        _validate_2d_float("database", db_dt, np.dtype(np.float32))
        if q_dt.shape[1] != db_dt.shape[1]:
            raise ValueError(f"Descriptor dim mismatch: queries={q_dt.shape[1]}, database={db_dt.shape[1]}")
        return self._runner.run({"queries": q_dt, "database": db_dt}, sync=sync)["similarity"]


class TopK(GraphOp):
    """Selects top-`K` values and indices along the last axis on device."""

    def __init__(
        self,
        *,
        ndim: int = 2,
        largest: bool = True,
        sorted: bool = True,
        providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
        session_options: ort.SessionOptions | None = None,
        trt_cache_dir: str | Path | None = None,
        trt_fp16: bool = True,
    ) -> None:
        """Build an opset-17 ONNX TopK subgraph bound through IOBindingRunner.

        Args:
            ndim: Expected input tensor rank (default: `2` for `(Q, N)` score matrices).
            largest: If True, returns largest elements; otherwise smallest (default: True).
            sorted: If True, returns elements sorted along the last axis (default: True).
            providers: Execution provider specification forwarded to `resolve_execution_providers`.
            session_options: Optional custom ONNX Runtime SessionOptions.
            trt_cache_dir: Optional TensorRT engine cache directory.
            trt_fp16: Enable FP16 when TensorRT caching is configured.
        """
        if ndim <= 0:
            raise ValueError(f"ndim must be positive, got {ndim}")

        self._ndim = int(ndim)
        self._last_k: int | None = None
        in_dims = tuple(f"d{i}" for i in range(self._ndim))

        # Build dynamic-rank TopK graph accepting runtime k tensor
        gb = GraphBuilder("gpu_topk")
        vals = gb.input("values", np.float32, in_dims)
        k_in = gb.input("k", np.int64, (1,))
        scores, indices = topk(gb, vals, k_in, largest=largest, sorted=sorted)
        super().__init__(
            gb.build({"scores": scores, "indices": indices}),
            providers=providers,
            session_options=session_options,
            trt_cache_dir=trt_cache_dir,
            trt_fp16=trt_fp16,
        )

    def run(
        self,
        values: DeviceTensor | np.ndarray,
        k: int,
        *,
        sync: bool = False,
    ) -> tuple[DeviceTensor, DeviceTensor]:
        """Return `(scores, indices)` of the top-`k` entries along the last axis (clamped to axis size).

        Args:
            values: Input `float32` tensor matching configured rank.
            k: Number of top entries to select along the last axis.
            sync: Whether to synchronize device execution before returning.

        Returns:
            Tuple `(scores, indices)` where `indices` holds `int64` positions along the last axis.
        """
        dt = as_device_tensor(values)
        if dt.ndim != self._ndim:
            raise ValueError(f"Expected {self._ndim}D tensor, got shape {dt.shape}")
        if dt.dtype != np.dtype(np.float32):
            raise TypeError(f"Expected dtype float32, got {dt.dtype}")
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if dt.shape[-1] == 0:
            raise ValueError("values last dimension cannot be empty for TopK")

        k_clamped = min(int(k), int(dt.shape[-1]))
        # TopK output shape depends on the runtime scalar value of k, not input tensor shape
        reuse = k_clamped == self._last_k
        self._last_k = k_clamped

        outputs = self._runner.run(
            {"values": dt, "k": np.array([k_clamped], dtype=np.int64)},
            sync=sync,
            reuse_output_bindings=reuse,
        )
        return outputs["scores"], outputs["indices"]


__all__ = [
    "L2Normalizer",
    "CosineSimilarity",
    "TopK"
]
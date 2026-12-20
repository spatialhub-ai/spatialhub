"""GPU-resident vector normalization, cosine similarity, and Top-K ONNX operators."""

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
from .runtime import GraphOp
from .tensor import DeviceTensor, as_device_tensor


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
        dims = [f"d{i}" for i in range(self._ndim)]

        initializers = [
            make_initializer("eps", np.array(eps, dtype=np.float32)),
            make_initializer("sum_axes", np.array([-1], dtype=np.int64)),
        ]
        nodes: list[bytes] = []
        cur_name = "vectors"
        if in_np_dtype == np.dtype(np.float16):
            nodes.append(make_node("Cast", [cur_name], ["vec_f32"], [attr_int("to", 1)]))
            cur_name = "vec_f32"

        nodes.extend(
            [
                make_node("Mul", [cur_name, cur_name], ["sq"]),
                make_node("ReduceSum", ["sq", "sum_axes"], ["sq_sum"], [attr_int("keepdims", 1)]),
                make_node("Sqrt", ["sq_sum"], ["norm"]),
                make_node("Max", ["norm", "eps"], ["safe_norm"]),
                make_node("Div", [cur_name, "safe_norm"], ["normalized"]),
            ]
        )
        model_bytes = build_onnx_model(
            "gpu_l2_normalizer",
            nodes=nodes,
            inputs=[make_value_info("vectors", in_np_dtype, dims)],
            outputs=[make_value_info("normalized", np.float32, dims)],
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
        vectors: DeviceTensor | np.ndarray,
        *,
        out: DeviceTensor | None = None,
        sync: bool = False,
    ) -> DeviceTensor:
        """L2-normalize `vectors` along the last axis and return `float32` unit vectors."""
        dt = as_device_tensor(vectors)
        if dt.ndim != self._ndim:
            raise ValueError(f"Expected {self._ndim}D tensor, got shape {dt.shape}")
        if dt.dtype != self._input_dtype:
            raise TypeError(f"Expected dtype {self._input_dtype}, got {dt.dtype}")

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
        """Build an opset-17 ONNX matrix-similarity subgraph bound through IOBindingRunner."""
        nodes = [
            make_node("Transpose", ["database"], ["db_t"], [attr_ints("perm", [1, 0])]),
            make_node("MatMul", ["queries", "db_t"], ["similarity"]),
        ]
        model_bytes = build_onnx_model(
            "gpu_cosine_similarity",
            nodes=nodes,
            inputs=[
                make_value_info("queries", np.float32, ["Q", "D"]),
                make_value_info("database", np.float32, ["N", "D"]),
            ],
            outputs=[make_value_info("similarity", np.float32, ["Q", "N"])],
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
        queries: DeviceTensor | np.ndarray,
        database: DeviceTensor | np.ndarray,
        *,
        sync: bool = False,
    ) -> DeviceTensor:
        """Compute `(Q, N)` cosine similarity for L2-normalized `(Q, D)` and `(N, D)` tensors."""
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
        in_dims = [f"d{i}" for i in range(self._ndim)]
        out_dims = [*in_dims[:-1], "K"]

        nodes = [
            make_node(
                "TopK",
                ["values", "k"],
                ["scores", "indices"],
                [
                    attr_int("axis", -1),
                    attr_int("largest", 1 if largest else 0),
                    attr_int("sorted", 1 if sorted else 0),
                ],
            )
        ]
        model_bytes = build_onnx_model(
            "gpu_topk",
            nodes=nodes,
            inputs=[
                make_value_info("values", np.float32, in_dims),
                make_value_info("k", np.int64, [1]),
            ],
            outputs=[
                make_value_info("scores", np.float32, out_dims),
                make_value_info("indices", np.int64, out_dims),
            ],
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
        values: DeviceTensor | np.ndarray,
        k: int,
        *,
        sync: bool = False,
    ) -> tuple[DeviceTensor, DeviceTensor]:
        """Return `(scores, indices)` of the top-`k` entries along the last axis (clamped to axis size)."""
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

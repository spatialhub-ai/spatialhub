"""Minimal dependency-free ONNX protobuf serializer for small in-memory GPU subgraphs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np

ONNX_ELEM_TYPE_MAP: dict[np.dtype, int] = {
    np.dtype(np.float32): 1,
    np.dtype(np.uint8): 2,
    np.dtype(np.int8): 3,
    np.dtype(np.int32): 6,
    np.dtype(np.int64): 7,
    np.dtype(np.bool_): 9,
    np.dtype(np.float16): 10,
}


def _varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _field_varint(field: int, value: int) -> bytes:
    return _varint((field << 3) | 0) + _varint(value)


def _field_bytes(field: int, data: bytes) -> bytes:
    return _varint((field << 3) | 2) + _varint(len(data)) + data


def _field_str(field: int, text: str) -> bytes:
    return _field_bytes(field, text.encode("utf-8"))


def _make_value_info(name: str, dtype: np.dtype | type, dims: Sequence[int | str]) -> bytes:
    """Serialize an ONNX ValueInfoProto for a tensor input or output."""
    elem_type = ONNX_ELEM_TYPE_MAP[np.dtype(dtype)]
    shape_bytes = b"".join(
        _field_bytes(1, _field_str(2, dim) if isinstance(dim, str) else _field_varint(1, int(dim)))
        for dim in dims
    )
    tensor_type = _field_varint(1, elem_type) + _field_bytes(2, shape_bytes)
    type_proto = _field_bytes(1, tensor_type)
    return _field_str(1, name) + _field_bytes(2, type_proto)


def _make_initializer(name: str, array: np.ndarray) -> bytes:
    """Serialize a NumPy array as an ONNX TensorProto initializer."""
    arr = np.ascontiguousarray(array)
    elem_type = ONNX_ELEM_TYPE_MAP[arr.dtype]
    parts = [_field_varint(1, dim) for dim in arr.shape]
    parts.append(_field_varint(2, elem_type))
    parts.append(_field_str(8, name))
    parts.append(_field_bytes(9, arr.tobytes()))
    return b"".join(parts)


def attr_int(name: str, value: int) -> bytes:
    """Serialize an integer ONNX `AttributeProto` (`type=INT`).

    Args:
        name: ONNX attribute key name.
        value: Integer attribute value.

    Returns:
        Serialized `AttributeProto` bytes.
    """
    return _field_str(1, name) + _field_varint(3, int(value)) + _field_varint(20, 2)


def attr_ints(name: str, values: Sequence[int]) -> bytes:
    """Serialize an integer-list ONNX `AttributeProto` (`type=INTS`).

    Args:
        name: ONNX attribute key name.
        values: Sequence of integer attribute values.

    Returns:
        Serialized `AttributeProto` bytes.
    """
    parts = [_field_str(1, name)]
    parts.extend(_field_varint(8, int(v)) for v in values)
    parts.append(_field_varint(20, 7))
    return b"".join(parts)


def attr_float(name: str, value: float) -> bytes:
    """Serialize a float ONNX `AttributeProto` (`type=FLOAT`).

    Args:
        name: ONNX attribute key name.
        value: Floating-point attribute value.

    Returns:
        Serialized `AttributeProto` bytes.
    """
    return _field_str(1, name) + _varint((2 << 3) | 5) + struct.pack("<f", float(value)) + _field_varint(20, 1)


def attr_str(name: str, value: str) -> bytes:
    """Serialize a string ONNX `AttributeProto` (`type=STRING`).

    Args:
        name: ONNX attribute key name.
        value: UTF-8 string attribute value.

    Returns:
        Serialized `AttributeProto` bytes.
    """
    return _field_str(1, name) + _field_bytes(4, value.encode("utf-8")) + _field_varint(20, 3)


def _make_node(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    attributes: Sequence[bytes] = (),
) -> bytes:
    """Serialize an ONNX NodeProto."""
    parts = [_field_str(1, inp) for inp in inputs]
    parts.extend(_field_str(2, out) for out in outputs)
    parts.append(_field_str(4, op_type))
    parts.extend(_field_bytes(5, attr) for attr in attributes)
    return b"".join(parts)


def _build_onnx_model(
    graph_name: str,
    nodes: Sequence[bytes],
    inputs: Sequence[bytes],
    outputs: Sequence[bytes],
    initializers: Sequence[bytes] = (),
    *,
    opset_version: int = 17,
    ir_version: int = 8,
) -> bytes:
    """Serialize a complete ONNX ModelProto to bytes loadable by onnxruntime.InferenceSession."""
    graph_parts = [_field_bytes(1, node) for node in nodes]
    graph_parts.append(_field_str(2, graph_name))
    graph_parts.extend(_field_bytes(5, init) for init in initializers)
    graph_parts.extend(_field_bytes(11, inp) for inp in inputs)
    graph_parts.extend(_field_bytes(12, out) for out in outputs)
    graph_bytes = b"".join(graph_parts)

    opset_bytes = _field_varint(2, opset_version)
    return _field_varint(1, ir_version) + _field_bytes(7, graph_bytes) + _field_bytes(8, opset_bytes)


@dataclass(frozen=True)
class GraphTensor:
    """Symbolic wire representing an ONNX tensor's name, dtype, and shape during graph construction.

    Attributes:
        name: Unique ONNX value name inside the graph.
        dtype: Element NumPy data type supported by `ONNX_ELEM_TYPE_MAP`.
        shape: Static integer dimensions or symbolic string dimension names.
    """

    name: str
    dtype: np.dtype
    shape: tuple[int | str, ...]

    def __post_init__(self) -> None:
        """Validate dtype support and normalize shape entries."""
        np_dtype = np.dtype(self.dtype)
        if np_dtype not in ONNX_ELEM_TYPE_MAP:
            raise ValueError(f"Unsupported ONNX tensor dtype {np_dtype}")
        parsed_shape = tuple(int(d) if isinstance(d, int) else str(d) for d in self.shape)
        object.__setattr__(self, "dtype", np_dtype)
        object.__setattr__(self, "shape", parsed_shape)


class GraphBuilder:
    """Incremental builder for ONNX subgraphs with automatic naming and constant deduplication."""

    def __init__(self, name: str = "graph") -> None:
        """Initialize an empty ONNX graph builder.

        Args:
            name: Internal ONNX graph name stored in the serialized `GraphProto`.
        """
        self._name = name
        self._inputs: list[GraphTensor] = []
        self._nodes: list[bytes] = []
        self._initializers: list[bytes] = []
        self._const_cache: dict[tuple[np.dtype, tuple[int, ...], bytes], GraphTensor] = {}
        self._used_names: set[str] = set()
        self._counter = 0

    def unique(self, hint: str = "tensor") -> str:
        """Generate a unique tensor or initializer name avoiding collisions.

        Args:
            hint: Descriptive prefix for the generated name.

        Returns:
            Unique string identifier registered in the graph namespace.
        """
        while True:
            candidate = f"{hint}_{self._counter}"
            self._counter += 1
            if candidate not in self._used_names:
                self._used_names.add(candidate)
                return candidate

    def input(self, name: str, dtype: np.dtype | type, shape: Sequence[int | str]) -> GraphTensor:
        """Declare a graph input tensor.

        Args:
            name: Exact ONNX input tensor name used when feeding data at runtime.
            dtype: Expected input element NumPy dtype or scalar type.
            shape: Input dimensions as integers or symbolic dimension names.

        Returns:
            A `GraphTensor` representing the declared graph input.

        Raises:
            ValueError: If `name` is already registered in the graph or `dtype` is unsupported.
        """
        if name in self._used_names:
            raise ValueError(f"Tensor name {name!r} is already registered in graph")
        self._used_names.add(name)
        tensor = GraphTensor(name=name, dtype=np.dtype(dtype), shape=tuple(shape))
        self._inputs.append(tensor)
        return tensor

    def const(self, array: np.ndarray, hint: str = "const") -> GraphTensor:
        """Add or reuse a deduplicated constant initializer tensor.

        Args:
            array: NumPy constant values to embed in the ONNX graph.
            hint: Descriptive prefix used if a new initializer name is allocated.

        Returns:
            A `GraphTensor` pointing to the embedded or cached initializer.
        """
        arr = np.ascontiguousarray(array)
        # Deduplicate identical constants across stages so shared shape indices are emitted once
        key = (arr.dtype, arr.shape, arr.tobytes())
        if key in self._const_cache:
            return self._const_cache[key]
        name = self.unique(hint)
        self._initializers.append(_make_initializer(name, arr))
        tensor = GraphTensor(name=name, dtype=arr.dtype, shape=arr.shape)
        self._const_cache[key] = tensor
        return tensor

    def node(
        self,
        op_type: str,
        inputs: Sequence[GraphTensor | str],
        outputs: Sequence[tuple[str, np.dtype | type, Sequence[int | str]]],
        attributes: Sequence[bytes] = (),
    ) -> GraphTensor | tuple[GraphTensor, ...]:
        """Append an ONNX operator node to the graph.

        Args:
            op_type: ONNX operator type string (e.g., `"Transpose"`, `"Resize"`, `"Mul"`).
            inputs: Sequence of `GraphTensor` wires or raw tensor names (e.g., `""` for optional inputs).
            outputs: Sequence of `(name_hint, dtype, shape)` tuples describing each node output.
            attributes: Serialized `AttributeProto` bytes created via `attr_*` helpers.

        Returns:
            A single `GraphTensor` when `len(outputs) == 1`, otherwise a tuple of `GraphTensor`s.
        """
        in_names = [inp.name if isinstance(inp, GraphTensor) else inp for inp in inputs]
        out_tensors = tuple(
            GraphTensor(name=self.unique(hint), dtype=np.dtype(dtype), shape=tuple(shape))
            for hint, dtype, shape in outputs
        )
        self._nodes.append(_make_node(op_type, in_names, [t.name for t in out_tensors], attributes))
        return out_tensors[0] if len(out_tensors) == 1 else out_tensors

    def build(
        self,
        outputs: GraphTensor | Sequence[GraphTensor] | Mapping[str, GraphTensor],
        *,
        opset_version: int = 17,
        ir_version: int = 8,
    ) -> bytes:
        """Serialize the constructed graph into ONNX `ModelProto` bytes.

        Args:
            outputs: Output `GraphTensor`, sequence of `GraphTensor`s, or `{output_name: GraphTensor}`
                mapping assigning explicit public ONNX output names.
            opset_version: Target ONNX operator set version (default: `17`).
            ir_version: Target ONNX IR version (default: `8`).

        Returns:
            Serialized ONNX model bytes loadable by `Session`.
        """
        nodes = list(self._nodes)
        if isinstance(outputs, Mapping):
            out_list: list[GraphTensor] = []
            for pub_name, tensor in outputs.items():
                if pub_name == tensor.name:
                    out_list.append(tensor)
                else:
                    # Insert Identity only when exposing a wire under a custom public output name
                    nodes.append(_make_node("Identity", [tensor.name], [pub_name]))
                    out_list.append(GraphTensor(name=pub_name, dtype=tensor.dtype, shape=tensor.shape))
        else:
            out_list = [outputs] if isinstance(outputs, GraphTensor) else list(outputs)
        return _build_onnx_model(
            self._name,
            nodes=nodes,
            inputs=[_make_value_info(inp.name, inp.dtype, inp.shape) for inp in self._inputs],
            outputs=[_make_value_info(out.name, out.dtype, out.shape) for out in out_list],
            initializers=self._initializers,
            opset_version=opset_version,
            ir_version=ir_version,
        )


def export_onnx(model_bytes: bytes, path: str | Path) -> Path:
    """Write serialized ONNX ``ModelProto`` bytes to an ``.onnx`` file.

    Args:
        model_bytes: Serialized ONNX model bytes (for example from ``GraphBuilder.build``).
        path: Destination ``.onnx`` file path. Parent directories are created if missing.

    Returns:
        Path: Destination path on disk.

    Raises:
        TypeError: If ``model_bytes`` is not ``bytes`` or ``bytearray``.
    """
    if not isinstance(model_bytes, (bytes, bytearray)):
        raise TypeError(f"Expected serialized model bytes, got {type(model_bytes).__name__}")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(model_bytes))
    return out_path


__all__ = [
    "GraphBuilder",
    "GraphTensor",
    "ONNX_ELEM_TYPE_MAP",
    "attr_float",
    "attr_int",
    "attr_ints",
    "attr_str",
    "export_onnx",
]

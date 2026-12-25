"""Minimal dependency-free ONNX protobuf serializer for small in-memory GPU subgraphs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import struct

import numpy as np

ONNX_ELEM_TYPE_MAP: dict[np.dtype, int] = {
    np.dtype(np.float32): 1,
    np.dtype(np.uint8): 2,
    np.dtype(np.int8): 3,
    np.dtype(np.int32): 6,
    np.dtype(np.int64): 7,
    np.dtype(np.float16): 10,
}

ONNX_DTYPE_CODE_MAP: dict[np.dtype, int] = ONNX_ELEM_TYPE_MAP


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


def make_value_info(name: str, dtype: np.dtype | type, dims: Sequence[int | str]) -> bytes:
    """Serialize an ONNX ValueInfoProto for a tensor input or output."""
    elem_type = ONNX_ELEM_TYPE_MAP[np.dtype(dtype)]
    shape_bytes = b"".join(
        _field_bytes(1, _field_str(2, dim) if isinstance(dim, str) else _field_varint(1, int(dim)))
        for dim in dims
    )
    tensor_type = _field_varint(1, elem_type) + _field_bytes(2, shape_bytes)
    type_proto = _field_bytes(1, tensor_type)
    return _field_str(1, name) + _field_bytes(2, type_proto)


def make_initializer(name: str, array: np.ndarray) -> bytes:
    """Serialize a NumPy array as an ONNX TensorProto initializer."""
    arr = np.ascontiguousarray(array)
    elem_type = ONNX_ELEM_TYPE_MAP[arr.dtype]
    parts = [_field_varint(1, dim) for dim in arr.shape]
    parts.append(_field_varint(2, elem_type))
    parts.append(_field_str(8, name))
    parts.append(_field_bytes(9, arr.tobytes()))
    return b"".join(parts)


def attr_int(name: str, value: int) -> bytes:
    """Serialize an integer AttributeProto (type=INT)."""
    return _field_str(1, name) + _field_varint(3, int(value)) + _field_varint(20, 2)


def attr_ints(name: str, values: Sequence[int]) -> bytes:
    """Serialize an integer list AttributeProto (type=INTS)."""
    parts = [_field_str(1, name)]
    parts.extend(_field_varint(8, int(v)) for v in values)
    parts.append(_field_varint(20, 7))
    return b"".join(parts)


def attr_float(name: str, value: float) -> bytes:
    """Serialize a float AttributeProto (type=FLOAT)."""
    return _field_str(1, name) + _varint((2 << 3) | 5) + struct.pack("<f", float(value)) + _field_varint(20, 1)


def attr_str(name: str, value: str) -> bytes:
    """Serialize a string AttributeProto (type=STRING)."""
    return _field_str(1, name) + _field_bytes(4, value.encode("utf-8")) + _field_varint(20, 3)


def make_node(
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


def build_onnx_model(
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
    """
    Represents a symbolic tensor in an ONNX graph with a name, dtype, and shape.
    The shape can contain integers or symbolic dimension names (strings).
    """

    name: str
    dtype: np.dtype
    shape: tuple[int | str, ...]

    def __post_init__(self) -> None:
        np_dtype = np.dtype(self.dtype)
        if np_dtype not in ONNX_ELEM_TYPE_MAP:
            raise ValueError(f"Unsupported ONNX tensor dtype {np_dtype}")
        parsed_shape = tuple(int(d) if isinstance(d, int) else str(d) for d in self.shape)
        object.__setattr__(self, "dtype", np_dtype)
        object.__setattr__(self, "shape", parsed_shape)


class GraphBuilder:
    """Incremental builder for ONNX subgraphs with automatic naming and constant deduplication."""

    def __init__(self, name: str = "graph") -> None:
        self._name = name
        self._inputs: list[GraphTensor] = []
        self._nodes: list[bytes] = []
        self._initializers: list[bytes] = []
        self._const_cache: dict[tuple[np.dtype, tuple[int, ...], bytes], GraphTensor] = {}
        self._used_names: set[str] = set()
        self._counter = 0

    def unique(self, hint: str = "tensor") -> str:
        """
        Generate a unique tensor name based on the given hint, avoiding collisions with existing names.
        """
        while True:
            candidate = f"{hint}_{self._counter}"
            self._counter += 1
            if candidate not in self._used_names:
                self._used_names.add(candidate)
                return candidate

    def input(self, name: str, dtype: np.dtype | type, shape: Sequence[int | str]) -> GraphTensor:
        """
        Register a symbolic input tensor for the graph.
        """
        if name in self._used_names:
            raise ValueError(f"Tensor name {name!r} is already registered in graph")
        self._used_names.add(name)
        tensor = GraphTensor(name=name, dtype=np.dtype(dtype), shape=tuple(shape))
        self._inputs.append(tensor)
        return tensor

    def const(self, array: np.ndarray, hint: str = "const") -> GraphTensor:
        """
        Register a constant tensor in the graph, reusing existing initializers if identical.
        """
        arr = np.ascontiguousarray(array)
        key = (arr.dtype, arr.shape, arr.tobytes())
        if key in self._const_cache:
            return self._const_cache[key]
        name = self.unique(hint)
        self._initializers.append(make_initializer(name, arr))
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
        """
        Add a node to the graph with symbolic inputs and outputs.
        Returns the output GraphTensor(s) corresponding to the node's outputs.
        """
        in_names = [inp.name if isinstance(inp, GraphTensor) else inp for inp in inputs]
        out_tensors = tuple(
            GraphTensor(name=self.unique(hint), dtype=np.dtype(dtype), shape=tuple(shape))
            for hint, dtype, shape in outputs
        )
        self._nodes.append(make_node(op_type, in_names, [t.name for t in out_tensors], attributes))
        return out_tensors[0] if len(out_tensors) == 1 else out_tensors

    def build(
        self,
        outputs: GraphTensor | Sequence[GraphTensor] | Mapping[str, GraphTensor],
        *,
        opset_version: int = 17,
        ir_version: int = 8,
    ) -> bytes:
        """
        Build the ONNX model bytes for the graph with the given outputs.
        If outputs is a mapping, the keys are used as output names in the ONNX graph.
        """
        nodes = list(self._nodes)
        if isinstance(outputs, Mapping):
            out_list: list[GraphTensor] = []
            for pub_name, tensor in outputs.items():
                if pub_name == tensor.name:
                    out_list.append(tensor)
                else:
                    nodes.append(make_node("Identity", [tensor.name], [pub_name]))
                    out_list.append(GraphTensor(name=pub_name, dtype=tensor.dtype, shape=tensor.shape))
        else:
            out_list = [outputs] if isinstance(outputs, GraphTensor) else list(outputs)
        return build_onnx_model(
            self._name,
            nodes=nodes,
            inputs=[make_value_info(inp.name, inp.dtype, inp.shape) for inp in self._inputs],
            outputs=[make_value_info(out.name, out.dtype, out.shape) for out in out_list],
            initializers=self._initializers,
            opset_version=opset_version,
            ir_version=ir_version,
        )

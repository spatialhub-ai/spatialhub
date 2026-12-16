"""Minimal dependency-free ONNX protobuf serializer for small in-memory GPU subgraphs."""

from __future__ import annotations

from collections.abc import Sequence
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

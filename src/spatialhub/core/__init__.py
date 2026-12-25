"""Core runtime session management, model resolution, and zero-copy device bindings."""

from __future__ import annotations

from .graph import GraphBuilder, GraphTensor
from .cuda_gl import CudaGLBuffer, CudaGLTexture, write_gl_buffer
from .pool import TensorPool
from .blocks import (
    cast,
    cast_clamped,
    convert_color,
    cosine_similarity,
    l2_normalize,
    letterbox,
    normalize,
    normalized_ray_grid,
    pad_to_multiple,
    resize,
    roi_align,
    roi_grid_sample,
    topk,
    transpose,
    unproject_depth,
)
from .view import Transform2D
from .runtime import (
    GraphOp,
    IOBindingRunner,
    TensorSpec,
    create_ort_session,
    resolve_execution_providers,
    resolve_model_path,
)
from .tensor import DeviceTensor, MemoryFormat, as_device_tensor, as_numpy

__all__ = [
    "CudaGLBuffer",
    "CudaGLTexture",
    "DeviceTensor",
    "GraphBuilder",
    "GraphOp",
    "GraphTensor",
    "IOBindingRunner",
    "MemoryFormat",
    "TensorSpec",
    "Transform2D",
    "TensorPool",
    "as_device_tensor",
    "as_numpy",
    "cast",
    "cast_clamped",
    "convert_color",
    "cosine_similarity",
    "l2_normalize",
    "letterbox",
    "normalize",
    "normalized_ray_grid",
    "pad_to_multiple",
    "create_ort_session",
    "resize",
    "resolve_execution_providers",
    "resolve_model_path",
    "roi_align",
    "roi_grid_sample",
    "topk",
    "transpose",
    "unproject_depth",
    "write_gl_buffer",
]

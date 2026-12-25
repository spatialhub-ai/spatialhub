"""Core runtime session management, model resolution, and zero-copy device bindings."""

from __future__ import annotations

from .graph import GraphBuilder, GraphTensor
from .cuda_gl import CudaGLBuffer, CudaGLTexture, write_gl_buffer
from .pool import TensorPool
from .blocks import (
    cast,
    convert_color,
    letterbox,
    normalize,
    pad_to_multiple,
    resize,
    transpose,
)
from .preproc import ImagePreprocessor, RoiBatcher
from .ops import CosineSimilarity, L2Normalizer, TopK
from .unproject import DepthUnprojector, normalized_ray_grid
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
    "CosineSimilarity",
    "CudaGLBuffer",
    "CudaGLTexture",
    "DeviceTensor",
    "DepthUnprojector",
    "GraphBuilder",
    "GraphOp",
    "GraphTensor",
    "ImagePreprocessor",
    "L2Normalizer",
    "RoiBatcher",
    "IOBindingRunner",
    "MemoryFormat",
    "TensorSpec",
    "TopK",
    "Transform2D",
    "TensorPool",
    "as_device_tensor",
    "as_numpy",
    "cast",
    "convert_color",
    "letterbox",
    "normalize",
    "normalized_ray_grid",
    "pad_to_multiple",
    "create_ort_session",
    "resize",
    "resolve_execution_providers",
    "resolve_model_path",
    "transpose",
    "write_gl_buffer",
]

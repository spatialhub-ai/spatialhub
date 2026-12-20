"""Core runtime session management, model resolution, and zero-copy device bindings."""

from __future__ import annotations

from .cuda_gl import CudaGLBuffer, CudaGLTexture, write_gl_buffer
from .pool import TensorPool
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
    "GraphOp",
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
    "normalized_ray_grid",
    "create_ort_session",
    "resolve_execution_providers",
    "resolve_model_path",
    "write_gl_buffer",
]

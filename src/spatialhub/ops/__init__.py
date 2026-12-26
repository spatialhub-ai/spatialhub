"""Prebuilt GPU-resident ONNX device operators built on ``spatialhub.core.Session``."""

from __future__ import annotations

from .geometry import UnprojectDepth
from .image import PreprocessImage
from .math import CosineSimilarity, L2Normalize, TopK
from .roi import ExtractRois

__all__ = [
    "CosineSimilarity",
    "ExtractRois",
    "L2Normalize",
    "PreprocessImage",
    "TopK",
    "UnprojectDepth",
]

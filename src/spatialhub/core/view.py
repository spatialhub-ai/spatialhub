"""2D spatial transform and camera-intrinsics provenance across multi-stage pipelines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Transform2D:
    """
    2D spatial transform mapping source `(height, width)` coordinates into target `(height, width)` coordinates.
    """

    source_hw: tuple[int, int]
    target_hw: tuple[int, int]
    scale_xy: tuple[float, float] = (1.0, 1.0)
    offset_xy: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        src_h, src_w = int(self.source_hw[0]), int(self.source_hw[1])
        dst_h, dst_w = int(self.target_hw[0]), int(self.target_hw[1])
        if src_h <= 0 or src_w <= 0 or dst_h <= 0 or dst_w <= 0:
            raise ValueError(
                f"source_hw and target_hw must be positive, got {self.source_hw} -> {self.target_hw}"
            )
        sx, sy = float(self.scale_xy[0]), float(self.scale_xy[1])
        tx, ty = float(self.offset_xy[0]), float(self.offset_xy[1])
        if sx <= 0.0 or sy <= 0.0:
            raise ValueError(f"scale_xy values must be positive, got {self.scale_xy}")
        object.__setattr__(self, "source_hw", (src_h, src_w))
        object.__setattr__(self, "target_hw", (dst_h, dst_w))
        object.__setattr__(self, "scale_xy", (sx, sy))
        object.__setattr__(self, "offset_xy", (tx, ty))

    @classmethod
    def identity(cls, hw: tuple[int, int]) -> Transform2D:
        """
        Create an identity transform mapping a `(height, width)` space into itself.
        Args:
            hw: `(height, width)` dimensions.
        Returns:
            A Transform2D mapping source coordinates into target coordinates with no change.
        """
        return cls(source_hw=hw, target_hw=hw, scale_xy=(1.0, 1.0), offset_xy=(0.0, 0.0))

    @classmethod
    def from_resize(cls, source_hw: tuple[int, int], target_hw: tuple[int, int]) -> Transform2D:
        """
        Create a transform mapping a source `(height, width)` into a target `(height, width)` via non-aspect-preserving resize.
        Args:
            source_hw: Source `(height, width)` dimensions.
            target_hw: Target `(height, width)` dimensions.
        Returns:
            A Transform2D mapping source coordinates into target coordinates.
        """
        src_h, src_w = int(source_hw[0]), int(source_hw[1])
        dst_h, dst_w = int(target_hw[0]), int(target_hw[1])
        return cls(
            source_hw=(src_h, src_w),
            target_hw=(dst_h, dst_w),
            scale_xy=(dst_w / float(src_w), dst_h / float(src_h)),
            offset_xy=(0.0, 0.0),
        )

    @classmethod
    def from_letterbox(
        cls,
        source_hw: tuple[int, int],
        target_hw: tuple[int, int],
        *,
        center: bool = True,
    ) -> Transform2D:
        """
        Create an aspect-preserving letterbox transform matching ONNX `letterbox` integer alignment.
        Args:
            source_hw: Source `(height, width)` dimensions.
            target_hw: Target `(height, width)` dimensions.
            center: Whether to center the resized region with symmetric padding.
        Returns:
            A Transform2D mapping source coordinates into letterboxed target coordinates.
        """
        src_h, src_w = int(source_hw[0]), int(source_hw[1])
        dst_h, dst_w = int(target_hw[0]), int(target_hw[1])
        scale = min(dst_w / float(src_w), dst_h / float(src_h))

        # Round resized dimensions and integer-split padding to match ONNX Round + Div(2)
        new_h = min(dst_h, max(1, int(round(src_h * scale))))
        new_w = min(dst_w, max(1, int(round(src_w * scale))))
        pad_x = float((dst_w - new_w) // 2) if center else 0.0
        pad_y = float((dst_h - new_h) // 2) if center else 0.0
        return cls(
            source_hw=(src_h, src_w),
            target_hw=(dst_h, dst_w),
            scale_xy=(new_w / float(src_w), new_h / float(src_h)),
            offset_xy=(pad_x, pad_y),
        )

    @classmethod
    def from_roi(
        cls,
        source_hw: tuple[int, int],
        bbox_xyxy: tuple[float, float, float, float] | np.ndarray,
        target_hw: tuple[int, int],
    ) -> Transform2D:
        """
        Create a transform mapping a source `(height, width)` region-of-interest (ROI) into a target `(height, width)` space.
        Args:
            source_hw: Source `(height, width)` dimensions.
            bbox_xyxy: ROI bounding box in source coordinates as `(x1, y1, x2, y2)`.
            target_hw: Target `(height, width)` dimensions.
        Returns:
            A Transform2D mapping source coordinates into target coordinates.
        """
        x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
        roi_w = x2 - x1
        roi_h = y2 - y1
        if roi_w <= 0.0 or roi_h <= 0.0:
            raise ValueError(f"ROI box must have positive width and height, got {(x1, y1, x2, y2)}")
        dst_h, dst_w = int(target_hw[0]), int(target_hw[1])
        sx = dst_w / roi_w
        sy = dst_h / roi_h
        return cls(
            source_hw=source_hw,
            target_hw=(dst_h, dst_w),
            scale_xy=(sx, sy),
            offset_xy=(-x1 * sx, -y1 * sy),
        )

    def compose(self, prior: Transform2D) -> Transform2D:
        """
        Compose this transform with a prior transform, returning a new Transform2D mapping the prior's source space into this transform's target space.
        Args:
            prior: A Transform2D mapping some source space into this transform's source space.
        Returns:
            A Transform2D mapping the prior's source space into this transform's target space.
        """
        if prior.target_hw != self.source_hw:
            raise ValueError(
                f"Cannot compose transforms with mismatched intermediate size: "
                f"prior.target_hw={prior.target_hw} != self.source_hw={self.source_hw}"
            )
        sx = self.scale_xy[0] * prior.scale_xy[0]
        sy = self.scale_xy[1] * prior.scale_xy[1]
        tx = self.scale_xy[0] * prior.offset_xy[0] + self.offset_xy[0]
        ty = self.scale_xy[1] * prior.offset_xy[1] + self.offset_xy[1]
        return Transform2D(
            source_hw=prior.source_hw,
            target_hw=self.target_hw,
            scale_xy=(sx, sy),
            offset_xy=(tx, ty),
        )

    def _map_points(self, points_xy: np.ndarray, *, inverse: bool) -> np.ndarray:
        """
        Map `(..., 2)` `(x, y)` coordinates between source and target spaces.
        Args:
            points_xy: Input coordinates in source or target space.
            inverse: If True, map from target to source; otherwise map from source to target.
        Returns:
            Mapped coordinates in the other space.
        """
        pts = np.asarray(points_xy, dtype=np.float32)
        if pts.ndim < 1 or pts.shape[-1] != 2:
            raise ValueError(f"Expected points_xy with trailing dimension 2, got {pts.shape}")
        scale = np.array(self.scale_xy, dtype=np.float32)
        offset = np.array(self.offset_xy, dtype=np.float32)
        return (pts - offset) / scale if inverse else pts * scale + offset

    def _map_boxes(self, boxes_xyxy: np.ndarray, *, inverse: bool, clip: bool = False) -> np.ndarray:
        """
        Map `(..., 4)` `[x1, y1, x2, y2]` boxes between source and target spaces.
        Args:
            boxes_xyxy: Input boxes in source or target space.
            inverse: If True, map from target to source; otherwise map from source to target.
            clip: If True, clip mapped boxes to the source space boundaries.
        Returns:
            Mapped boxes in the other space.
        """
        boxes = np.asarray(boxes_xyxy, dtype=np.float32)
        if boxes.ndim < 1 or boxes.shape[-1] != 4:
            raise ValueError(f"Expected boxes_xyxy with trailing dimension 4, got {boxes.shape}")
        # Reuse point mapping on `[x1, y1, x2, y2]` viewed as two `(x, y)` corners
        mapped = self._map_points(boxes.reshape(*boxes.shape[:-1], 2, 2), inverse=inverse).reshape(boxes.shape)
        if inverse and clip:
            src_h, src_w = self.source_hw
            mapped = mapped.copy()
            mapped[..., 0::2] = np.clip(mapped[..., 0::2], 0.0, float(src_w))
            mapped[..., 1::2] = np.clip(mapped[..., 1::2], 0.0, float(src_h))
        return mapped

    def to_target_points(self, points_xy: np.ndarray) -> np.ndarray:
        """
        Map `(..., 2)` `(x, y)` coordinates from source space into target space.
        Args:
            points_xy: Input coordinates in source space.
        Returns:
            Mapped coordinates in target space.
        """
        return self._map_points(points_xy, inverse=False)

    def to_source_points(self, points_xy: np.ndarray) -> np.ndarray:
        """
        Map `(..., 2)` `(x, y)` coordinates from target space back into source space.
        Args:
            points_xy: Input coordinates in target space.
        Returns:
            Mapped coordinates in source space.
        """
        return self._map_points(points_xy, inverse=True)

    def to_target_boxes(self, boxes_xyxy: np.ndarray) -> np.ndarray:
        """
        Map `(..., 4)` `[x1, y1, x2, y2]` boxes from source space into target space.
        Args:
            boxes_xyxy: Input boxes in source space.
        Returns:
            Mapped boxes in target space.
        """
        return self._map_boxes(boxes_xyxy, inverse=False)

    def to_source_boxes(self, boxes_xyxy: np.ndarray, *, clip: bool = False) -> np.ndarray:
        """
        Map `(..., 4)` `[x1, y1, x2, y2]` boxes from target space back into source space.
        Args:
            boxes_xyxy: Input boxes in target space.
            clip: If True, clip mapped boxes to the source space boundaries.
        Returns:
            Mapped boxes in source space.
        """
        return self._map_boxes(boxes_xyxy, inverse=True, clip=clip)

    def transform_intrinsics(self, intrinsics: np.ndarray) -> np.ndarray:
        """
        Transform `(..., 3, 3)` camera intrinsics K from source space into target space.
        Args:
            intrinsics: Input camera intrinsics K in source space.
        Returns:
            Transformed camera intrinsics K in target space.
        """
        K = np.asarray(intrinsics, dtype=np.float32)
        if K.ndim < 2 or K.shape[-2:] != (3, 3):
            raise ValueError(f"Expected intrinsics with trailing shape (3, 3), got {K.shape}")
        K_out = K.copy()
        sx, sy = self.scale_xy
        tx, ty = self.offset_xy
        K_out[..., 0, 0] *= sx
        K_out[..., 0, 2] = K_out[..., 0, 2] * sx + tx
        K_out[..., 1, 1] *= sy
        K_out[..., 1, 2] = K_out[..., 1, 2] * sy + ty
        return K_out


__all__ = [
    "Transform2D",
]

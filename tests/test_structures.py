"""Comprehensive unit tests for spatialhub.structures return contracts and validation."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import onnxruntime as ort
import pytest

from spatialhub.core.tensor import DeviceTensor


def _mock_cuda_dt(shape: tuple[int, ...], ptr: int = 0x1000) -> DeviceTensor:
    ov = MagicMock(spec=ort.OrtValue)
    ov.is_tensor.return_value = True
    ov.data_type.return_value = "tensor(float)"
    ov.device_name.return_value = "cuda"
    ov.shape.return_value = list(shape)
    ov.data_ptr.return_value = ptr
    return DeviceTensor(ov)

from spatialhub.structures import (
    BoundingBox3D,
    CameraExtrinsics,
    CameraIntrinsics,
    DepthMap,
    FeatureEmbedding,
    ImageBuffers,
    InstanceSegmentation,
    KeypointMatches,
    ObjectPose6D,
    RigidTransform3D,
)
from spatialhub.utils.transform import extents_to_corners


class TestRigidTransform3D:
    """Tests for RigidTransform3D and base _BatchedArray container."""

    def test_2d_matrix_promoted_to_batch(self) -> None:
        mat = np.eye(4, dtype=np.float32)
        transform = RigidTransform3D(matrix=mat)
        assert transform.matrix.shape == (1, 4, 4)
        assert len(transform) == 1
        assert np.allclose(transform.matrix[0], np.eye(4))

    def test_3d_batch_preserved(self) -> None:
        mat = np.zeros((3, 4, 4), dtype=np.float32)
        transform = RigidTransform3D(matrix=mat)
        assert transform.matrix.shape == (3, 4, 4)
        assert len(transform) == 3

    def test_indexing_and_slicing(self) -> None:
        mat = np.zeros((4, 4, 4), dtype=np.float32)
        for i in range(4):
            mat[i, 0, 3] = float(i)
        transform = RigidTransform3D(matrix=mat)

        single = transform[2]
        assert isinstance(single, RigidTransform3D)
        assert single.matrix.shape == (1, 4, 4)
        assert single.matrix[0, 0, 3] == pytest.approx(2.0)

        sliced = transform[1:3]
        assert isinstance(sliced, RigidTransform3D)
        assert len(sliced) == 2
        assert sliced.matrix[0, 0, 3] == pytest.approx(1.0)
        assert sliced.matrix[1, 0, 3] == pytest.approx(2.0)

        mask = np.array([True, False, True, False])
        filtered = transform[mask]
        assert len(filtered) == 2

    def test_invalid_shape_raises(self) -> None:
        with pytest.raises(ValueError, match=r"trailing dimensions must be \(4, 4\)"):
            RigidTransform3D(matrix=np.eye(3, dtype=np.float32))

        with pytest.raises(ValueError, match=r"expected ndim="):
            RigidTransform3D(matrix=np.zeros((1, 2, 4, 4), dtype=np.float32))

    def test_invalid_dtype_raises(self) -> None:
        with pytest.raises(TypeError, match=r"expected dtype"):
            RigidTransform3D(matrix=np.eye(4, dtype=np.int32))


class TestCameraIntrinsics:
    """Tests for CameraIntrinsics dataclass."""

    def test_2d_intrinsics_promoted_to_batch(self) -> None:
        k = np.eye(3, dtype=np.float32)
        intrinsics = CameraIntrinsics(matrix=k)
        assert intrinsics.matrix.shape == (1, 3, 3)
        assert len(intrinsics) == 1

    def test_3d_batch_intrinsics(self) -> None:
        k_batch = np.zeros((5, 3, 3), dtype=np.float32)
        intrinsics = CameraIntrinsics(matrix=k_batch)
        assert intrinsics.matrix.shape == (5, 3, 3)
        assert len(intrinsics) == 5

    def test_invalid_shape_raises(self) -> None:
        with pytest.raises(ValueError, match=r"trailing dimensions must be \(3, 3\)"):
            CameraIntrinsics(matrix=np.eye(4, dtype=np.float32))


class TestCameraExtrinsics:
    """Tests for CameraExtrinsics dataclass."""

    def test_subclass_of_rigid_transform(self) -> None:
        extr = CameraExtrinsics(matrix=np.eye(4, dtype=np.float32))
        assert isinstance(extr, RigidTransform3D)
        assert extr.matrix.shape == (1, 4, 4)


class TestBoundingBox3D:
    """Tests for BoundingBox3D dataclass."""

    def test_2d_corners_promoted_to_batch(self) -> None:
        corners = np.zeros((8, 3), dtype=np.float32)
        bbox = BoundingBox3D(corners=corners)
        assert bbox.corners.shape == (1, 8, 3)
        assert len(bbox) == 1

    def test_3d_batch_corners(self) -> None:
        corners = np.zeros((4, 8, 3), dtype=np.float32)
        bbox = BoundingBox3D(corners=corners)
        assert bbox.corners.shape == (4, 8, 3)
        assert len(bbox) == 4

    def test_slicing(self) -> None:
        corners = np.zeros((3, 8, 3), dtype=np.float32)
        bbox = BoundingBox3D(corners=corners)

        sliced = bbox[1:]
        assert len(sliced) == 2
        assert sliced.corners.shape == (2, 8, 3)

        single = bbox[0]
        assert len(single) == 1
        assert single.corners.shape == (1, 8, 3)

    def test_batch_iteration(self) -> None:
        corners = np.zeros((3, 8, 3), dtype=np.float32)
        bbox = BoundingBox3D(corners=corners)
        items = list(bbox)
        assert len(items) == 3
        assert isinstance(items[0], BoundingBox3D)
        assert items[0].corners.shape == (1, 8, 3)

    def test_invalid_shape_raises(self) -> None:
        with pytest.raises(ValueError, match=r"trailing dimensions must be \(8, 3\)"):
            BoundingBox3D(corners=np.zeros((7, 3), dtype=np.float32))

        with pytest.raises(ValueError, match=r"expected ndim="):
            BoundingBox3D(corners=np.zeros((1, 2, 8, 3), dtype=np.float32))

    def test_invalid_dtype_raises(self) -> None:
        with pytest.raises(TypeError, match=r"expected dtype"):
            BoundingBox3D(corners=np.zeros((8, 3), dtype=np.int32))

    def test_canonical_corners_instantiation(self) -> None:
        valid_corners = extents_to_corners([1.0, 2.0, 3.0])
        bbox = BoundingBox3D(corners=valid_corners)
        assert bbox.corners.shape == (1, 8, 3)


class TestKeypointMatches:
    """Tests for KeypointMatches dataclass."""

    def test_valid_matches(self) -> None:
        kpts_a = np.zeros((10, 2), dtype=np.float32)
        kpts_b = np.zeros((10, 2), dtype=np.float32)
        conf = np.ones((10,), dtype=np.float32)
        res = KeypointMatches(keypoints_a=kpts_a, keypoints_b=kpts_b, confidence=conf)
        assert len(res) == 10
        assert res.keypoints_a.shape == (10, 2)
        assert res.keypoints_b.shape == (10, 2)
        assert res.confidence.shape == (10,)

    def test_empty_matches(self) -> None:
        res = KeypointMatches(
            keypoints_a=np.zeros((0, 2), dtype=np.float32),
            keypoints_b=np.zeros((0, 2), dtype=np.float32),
            confidence=np.zeros((0,), dtype=np.float32),
        )
        assert len(res) == 0

    def test_length_mismatch_raises(self) -> None:
        kpts_a = np.zeros((10, 2), dtype=np.float32)
        kpts_b = np.zeros((8, 2), dtype=np.float32)
        conf = np.ones((10,), dtype=np.float32)
        with pytest.raises(ValueError, match="Array length mismatch"):
            KeypointMatches(keypoints_a=kpts_a, keypoints_b=kpts_b, confidence=conf)

    def test_invalid_keypoint_shape_raises(self) -> None:
        with pytest.raises(ValueError, match=r"trailing dimensions must be \(2,\)"):
            KeypointMatches(
                keypoints_a=np.zeros((10, 3), dtype=np.float32),
                keypoints_b=np.zeros((10, 2), dtype=np.float32),
                confidence=np.ones((10,), dtype=np.float32),
            )

    def test_indexing_and_slicing(self) -> None:
        kpts_a = np.zeros((10, 2), dtype=np.float32)
        kpts_b = np.zeros((10, 2), dtype=np.float32)
        conf = np.linspace(0.1, 1.0, 10, dtype=np.float32)
        res = KeypointMatches(keypoints_a=kpts_a, keypoints_b=kpts_b, confidence=conf)

        sliced = res[:5]
        assert isinstance(sliced, KeypointMatches)
        assert len(sliced) == 5

        single = res[3]
        assert isinstance(single, KeypointMatches)
        assert len(single) == 1
        assert single.keypoints_a.shape == (1, 2)

        mask = res.confidence > 0.5
        filtered = res[mask]
        assert len(filtered) == 5

    def test_invalid_dtype_raises(self) -> None:
        with pytest.raises(TypeError, match=r"expected dtype"):
            KeypointMatches(
                keypoints_a=np.zeros((5, 2), dtype=np.int32),
                keypoints_b=np.zeros((5, 2), dtype=np.float32),
                confidence=np.ones((5,), dtype=np.float32),
            )


class TestDepthMap:
    """Tests for DepthMap dataclass."""

    def test_2d_depth_promoted_to_3d(self) -> None:
        depth = np.ones((100, 100), dtype=np.float32)
        res = DepthMap(depth=depth)
        assert res.depth.shape == (1, 100, 100)
        assert len(res) == 1
        assert res.depth_type == "metric"
        assert res.confidence is None

    def test_3d_depth_preserved(self) -> None:
        depth = np.ones((3, 100, 100), dtype=np.float32)
        res = DepthMap(depth=depth, depth_type="relative")
        assert res.depth.shape == (3, 100, 100)
        assert len(res) == 3
        assert res.depth_type == "relative"

    def test_confidence_matching(self) -> None:
        depth = np.ones((2, 100, 100), dtype=np.float32)
        conf = np.zeros((2, 100, 100), dtype=np.float32)
        res = DepthMap(depth=depth, confidence=conf)
        assert res.confidence is not None
        assert res.confidence.shape == (2, 100, 100)

    def test_confidence_2d_promoted_with_2d_depth(self) -> None:
        depth = np.ones((100, 100), dtype=np.float32)
        conf = np.zeros((100, 100), dtype=np.float32)
        res = DepthMap(depth=depth, confidence=conf)
        assert res.depth.shape == (1, 100, 100)
        assert res.confidence is not None and res.confidence.shape == (1, 100, 100)

    def test_confidence_shape_mismatch_raises(self) -> None:
        depth = np.ones((2, 100, 100), dtype=np.float32)
        conf = np.ones((2, 50, 50), dtype=np.float32)
        with pytest.raises(ValueError, match="confidence shape .* must match depth shape"):
            DepthMap(depth=depth, confidence=conf)

    def test_indexing_and_slicing(self) -> None:
        depth = np.ones((4, 100, 100), dtype=np.float32)
        conf = np.ones((4, 100, 100), dtype=np.float32)
        res = DepthMap(depth=depth, confidence=conf, depth_type="inverse")

        single = res[1]
        assert isinstance(single, DepthMap)
        assert single.depth.shape == (1, 100, 100)
        assert single.confidence is not None and single.confidence.shape == (1, 100, 100)
        assert single.depth_type == "inverse"

        sliced = res[1:3]
        assert len(sliced) == 2

    def test_invalid_dtype_raises(self) -> None:
        with pytest.raises(TypeError, match=r"expected dtype"):
            DepthMap(depth=np.ones((100, 100), dtype=np.int32))

    def test_intrinsics_and_extrinsics_ndarray_conversion(self) -> None:
        depth = np.ones((100, 100), dtype=np.float32)
        K = np.eye(3, dtype=np.float32)
        T = np.eye(4, dtype=np.float32)
        res = DepthMap(depth=depth, intrinsics=K, extrinsics=T)

        assert isinstance(res.intrinsics, CameraIntrinsics)
        assert res.intrinsics.matrix.shape == (1, 3, 3)
        assert isinstance(res.extrinsics, CameraExtrinsics)
        assert res.extrinsics.matrix.shape == (1, 4, 4)

    def test_intrinsics_and_extrinsics_instances(self) -> None:
        depth = np.ones((2, 100, 100), dtype=np.float32)
        cam_int = CameraIntrinsics(np.zeros((2, 3, 3), dtype=np.float32))
        cam_ext = CameraExtrinsics(np.zeros((2, 4, 4), dtype=np.float32))
        res = DepthMap(depth=depth, intrinsics=cam_int, extrinsics=cam_ext)

        assert res.intrinsics is cam_int
        assert res.extrinsics is cam_ext

    def test_intrinsics_batch_mismatch_raises(self) -> None:
        depth = np.ones((3, 100, 100), dtype=np.float32)
        K = np.zeros((2, 3, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="intrinsics batch size .* must match depth batch size"):
            DepthMap(depth=depth, intrinsics=K)

    def test_extrinsics_batch_mismatch_raises(self) -> None:
        depth = np.ones((3, 100, 100), dtype=np.float32)
        T = np.zeros((2, 4, 4), dtype=np.float32)
        with pytest.raises(ValueError, match="extrinsics batch size .* must match depth batch size"):
            DepthMap(depth=depth, extrinsics=T)

    def test_invalid_intrinsics_and_extrinsics_type_raises(self) -> None:
        depth = np.ones((100, 100), dtype=np.float32)
        with pytest.raises(TypeError, match="intrinsics must be CameraIntrinsics"):
            DepthMap(depth=depth, intrinsics="invalid")
        with pytest.raises(TypeError, match="extrinsics must be CameraExtrinsics"):
            DepthMap(depth=depth, extrinsics="invalid")

    def test_indexing_preserves_intrinsics_and_extrinsics(self) -> None:
        depth = np.ones((3, 100, 100), dtype=np.float32)
        K = np.zeros((3, 3, 3), dtype=np.float32)
        T = np.zeros((3, 4, 4), dtype=np.float32)
        res = DepthMap(depth=depth, intrinsics=K, extrinsics=T)

        single = res[0]
        assert isinstance(single, DepthMap)
        assert isinstance(single.intrinsics, CameraIntrinsics)
        assert single.intrinsics.matrix.shape == (1, 3, 3)
        assert isinstance(single.extrinsics, CameraExtrinsics)
        assert single.extrinsics.matrix.shape == (1, 4, 4)

        sliced = res[1:3]
        assert len(sliced) == 2
        assert len(sliced.intrinsics) == 2
        assert len(sliced.extrinsics) == 2



class TestFeatureEmbedding:
    """Tests for FeatureEmbedding dataclass."""

    def test_valid_global_embedding(self) -> None:
        feats = np.zeros((4, 768), dtype=np.float32)
        res = FeatureEmbedding(features=feats, embedding_type="global", l2_normalized=True)
        assert len(res) == 4
        assert res.features.shape == (4, 768)
        assert res.embedding_type == "global"
        assert res.l2_normalized is True

    def test_valid_dense_embedding(self) -> None:
        feats = np.zeros((2, 16, 16, 384), dtype=np.float32)
        res = FeatureEmbedding(features=feats, embedding_type="dense", l2_normalized=False)
        assert len(res) == 2
        assert res.features.shape == (2, 16, 16, 384)
        assert res.embedding_type == "dense"

    def test_global_dimension_mismatch_raises(self) -> None:
        feats = np.zeros((2, 16, 16, 768), dtype=np.float32)
        with pytest.raises(ValueError, match="Global feature embeddings must have ndim=2"):
            FeatureEmbedding(features=feats, embedding_type="global")

    def test_dense_dimension_mismatch_raises(self) -> None:
        feats = np.zeros((2, 768), dtype=np.float32)
        with pytest.raises(ValueError, match="Dense feature embeddings must have ndim=4"):
            FeatureEmbedding(features=feats, embedding_type="dense")

    def test_indexing_and_slicing(self) -> None:
        feats = np.zeros((4, 768), dtype=np.float32)
        res = FeatureEmbedding(features=feats)
        single = res[0]
        assert isinstance(single, FeatureEmbedding)
        assert single.features.shape == (1, 768)
        assert len(single) == 1

        sliced = res[1:3]
        assert len(sliced) == 2

    def test_invalid_dtype_raises(self) -> None:
        with pytest.raises(TypeError, match=r"expected dtype"):
            FeatureEmbedding(features=np.zeros((2, 768), dtype=np.int32))


class TestInstanceSegmentation:
    """Tests for InstanceSegmentation dataclass."""

    def test_valid_segmentation(self) -> None:
        boxes = np.zeros((3, 4), dtype=np.float32)
        masks = np.zeros((3, 64, 64), dtype=bool)
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        ids = np.array([1, 2, 3], dtype=np.int64)
        names = ["cat", "dog", "bird"]

        res = InstanceSegmentation(masks=masks, boxes=boxes, scores=scores, ids=ids, names=names)
        assert len(res) == 3
        assert res.masks.shape == (3, 64, 64)
        assert res.boxes.shape == (3, 4)
        assert res.scores.shape == (3,)
        assert res.ids is not None and res.ids.shape == (3,)
        assert res.names == ["cat", "dog", "bird"]

    def test_single_instance_promoted(self) -> None:
        box = np.array([10.0, 20.0, 50.0, 60.0], dtype=np.float32)
        mask = np.zeros((64, 64), dtype=np.uint8)
        score = 0.95
        res = InstanceSegmentation(masks=mask, boxes=box, scores=score, ids=1, names=["cat"])
        assert len(res) == 1
        assert res.masks.shape == (1, 64, 64)
        assert res.boxes.shape == (1, 4)
        assert res.scores.shape == (1,)
        assert res.ids is not None and res.ids.shape == (1,)

    def test_empty_segmentation(self) -> None:
        res = InstanceSegmentation(
            masks=np.zeros((0, 64, 64), dtype=bool),
            boxes=np.zeros((0, 4), dtype=np.float32),
            scores=np.zeros((0,), dtype=np.float32),
        )
        assert len(res) == 0

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="Array length mismatch"):
            InstanceSegmentation(
                masks=np.zeros((2, 64, 64), dtype=bool),
                boxes=np.zeros((3, 4), dtype=np.float32),
                scores=np.ones((3,), dtype=np.float32),
            )

    def test_ids_and_names_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match=r"ids length .* does not match boxes"):
            InstanceSegmentation(
                masks=np.zeros((2, 64, 64), dtype=bool),
                boxes=np.zeros((2, 4), dtype=np.float32),
                scores=np.ones((2,), dtype=np.float32),
                ids=np.array([1]),
            )

        with pytest.raises(ValueError, match=r"names length .* does not match boxes"):
            InstanceSegmentation(
                masks=np.zeros((2, 64, 64), dtype=bool),
                boxes=np.zeros((2, 4), dtype=np.float32),
                scores=np.ones((2,), dtype=np.float32),
                names=["cat"],
            )

    def test_indexing_and_slicing(self) -> None:
        boxes = np.zeros((3, 4), dtype=np.float32)
        masks = np.zeros((3, 64, 64), dtype=bool)
        scores = np.array([0.2, 0.9, 0.6], dtype=np.float32)
        ids = np.array([10, 20, 30], dtype=np.int64)
        names = ["a", "b", "c"]

        res = InstanceSegmentation(masks=masks, boxes=boxes, scores=scores, ids=ids, names=names)

        single = res[1]
        assert isinstance(single, InstanceSegmentation)
        assert len(single) == 1
        assert single.names == ["b"]
        assert single.ids is not None and single.ids[0] == 20

        sliced = res[:2]
        assert len(sliced) == 2
        assert sliced.names == ["a", "b"]

        mask_filter = res.scores > 0.5
        filtered = res[mask_filter]
        assert len(filtered) == 2
        assert filtered.names == ["b", "c"]

    def test_invalid_dtype_raises(self) -> None:
        with pytest.raises(TypeError, match=r"expected dtype"):
            InstanceSegmentation(
                masks=np.zeros((2, 64, 64), dtype=np.float32),
                boxes=np.zeros((2, 4), dtype=np.float32),
                scores=np.ones((2,), dtype=np.float32),
            )


class TestObjectPose6D:
    """Tests for ObjectPose6D dataclass."""

    def test_single_pose_promoted(self) -> None:
        pose = np.eye(4, dtype=np.float32)
        res = ObjectPose6D(pose=pose, scores=0.85, ids=1, names="cube")
        assert len(res) == 1
        assert res.pose.shape == (1, 4, 4)
        assert res.scores is not None and res.scores.shape == (1,)
        assert res.ids is not None and res.ids.shape == (1,)
        assert res.names == ["cube"]

    def test_batched_poses(self) -> None:
        poses = np.zeros((3, 4, 4), dtype=np.float32)
        scores = np.array([0.9, 0.4, 0.8], dtype=np.float32)
        ids = np.array([1, 2, 3], dtype=np.int64)
        names = ["obj1", "obj2", "obj3"]

        res = ObjectPose6D(pose=poses, scores=scores, ids=ids, names=names)
        assert len(res) == 3
        assert res.pose.shape == (3, 4, 4)

    def test_length_mismatch_raises(self) -> None:
        poses = np.zeros((2, 4, 4), dtype=np.float32)
        with pytest.raises(ValueError, match="scores count .* does not match pose count"):
            ObjectPose6D(pose=poses, scores=np.ones((3,), dtype=np.float32))

        with pytest.raises(ValueError, match="ids count .* does not match pose count"):
            ObjectPose6D(pose=poses, ids=np.array([1, 2, 3], dtype=np.int64))

        with pytest.raises(ValueError, match="names count .* does not match pose count"):
            ObjectPose6D(pose=poses, names=["a"])

    def test_indexing_and_slicing(self) -> None:
        poses = np.zeros((3, 4, 4), dtype=np.float32)
        poses[0, 0, 3] = 1.0
        poses[1, 0, 3] = 2.0
        poses[2, 0, 3] = 3.0
        scores = np.array([0.1, 0.9, 0.5], dtype=np.float32)
        names = ["drill", "clamp", "hammer"]

        res = ObjectPose6D(pose=poses, scores=scores, names=names)

        single = res[1]
        assert isinstance(single, ObjectPose6D)
        assert len(single) == 1
        assert single.pose[0, 0, 3] == pytest.approx(2.0)
        assert single.names == ["clamp"]

        sliced = res[:2]
        assert len(sliced) == 2
        assert sliced.names == ["drill", "clamp"]

        mask = res.scores > 0.4
        filtered = res[mask]
        assert len(filtered) == 2
        assert filtered.names == ["clamp", "hammer"]

    def test_invalid_shape_and_dtype_raises(self) -> None:
        with pytest.raises(ValueError, match=r"trailing dimensions must be \(4, 4\)"):
            ObjectPose6D(pose=np.eye(3, dtype=np.float32))

        with pytest.raises(TypeError, match=r"expected dtype"):
            ObjectPose6D(pose=np.eye(4, dtype=np.int32))


class TestImageBuffers:
    """Tests for ImageBuffers dataclass."""

    def test_valid_multimodal_buffers(self) -> None:
        rgba = np.zeros((3, 64, 64, 4), dtype=np.uint8)
        depth = np.zeros((3, 64, 64), dtype=np.float32)
        normal = np.zeros((3, 64, 64, 3), dtype=np.float32)
        mask = np.ones((3, 64, 64), dtype=bool)

        buffers = ImageBuffers(rgba=rgba, depth=depth, normal=normal, mask=mask)
        assert len(buffers) == 3
        assert buffers.rgba is not None and buffers.rgba.shape == (3, 64, 64, 4)
        assert buffers.depth is not None and buffers.depth.shape == (3, 64, 64)
        assert buffers.normal is not None and buffers.normal.shape == (3, 64, 64, 3)
        assert buffers.mask is not None and buffers.mask.shape == (3, 64, 64)

    def test_single_view_promotion(self) -> None:
        rgba = np.zeros((64, 64, 4), dtype=np.uint8)
        depth = np.zeros((64, 64), dtype=np.float32)
        normal = np.zeros((64, 64, 3), dtype=np.float32)
        mask = np.ones((64, 64), dtype=bool)

        buffers = ImageBuffers(rgba=rgba, depth=depth, normal=normal, mask=mask)
        assert len(buffers) == 1
        assert buffers.rgba is not None and buffers.rgba.shape == (1, 64, 64, 4)
        assert buffers.depth is not None and buffers.depth.shape == (1, 64, 64)
        assert buffers.normal is not None and buffers.normal.shape == (1, 64, 64, 3)
        assert buffers.mask is not None and buffers.mask.shape == (1, 64, 64)

    def test_sparse_buffers_allowed(self) -> None:
        depth = np.zeros((2, 32, 32), dtype=np.float32)
        buffers = ImageBuffers(depth=depth)
        assert len(buffers) == 2
        assert buffers.rgba is None
        assert buffers.normal is None
        assert buffers.mask is None

    def test_all_none_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="requires at least one non-null buffer"):
            ImageBuffers()

    def test_view_count_mismatch_raises(self) -> None:
        rgba = np.zeros((2, 64, 64, 4), dtype=np.uint8)
        depth = np.zeros((3, 64, 64), dtype=np.float32)
        with pytest.raises(ValueError, match="does not match batch size"):
            ImageBuffers(rgba=rgba, depth=depth)

    def test_spatial_resolution_mismatch_raises(self) -> None:
        rgba = np.zeros((2, 64, 64, 4), dtype=np.uint8)
        depth = np.zeros((2, 32, 32), dtype=np.float32)
        with pytest.raises(ValueError, match="does not match buffer resolution"):
            ImageBuffers(rgba=rgba, depth=depth)

    def test_indexing_and_slicing(self) -> None:
        rgba = np.zeros((4, 64, 64, 4), dtype=np.uint8)
        depth = np.zeros((4, 64, 64), dtype=np.float32)
        buffers = ImageBuffers(rgba=rgba, depth=depth)

        single = buffers[2]
        assert isinstance(single, ImageBuffers)
        assert len(single) == 1
        assert single.rgba is not None and single.rgba.shape == (1, 64, 64, 4)
        assert single.depth is not None and single.depth.shape == (1, 64, 64)
        assert single.normal is None

        sliced = buffers[1:3]
        assert len(sliced) == 2

    def test_invalid_dtype_raises(self) -> None:
        with pytest.raises(TypeError, match=r"expected dtype"):
            ImageBuffers(rgba=np.zeros((64, 64, 4), dtype=np.float32))

        with pytest.raises(TypeError, match=r"expected dtype"):
            ImageBuffers(depth=np.zeros((64, 64), dtype=np.int32))

        with pytest.raises(TypeError, match=r"expected dtype"):
            ImageBuffers(normal=np.zeros((64, 64, 3), dtype=np.int32))


class TestStructuresDeviceTensor:
    """Tests polymorphic DeviceTensor validation, slicing, and .cpu() conversion across structures."""

    def test_batched_array_device_tensor_promotion_slicing_and_cpu(self) -> None:
        mat_dt = _mock_cuda_dt((4, 4), ptr=0x1000)
        tf = RigidTransform3D(matrix=mat_dt)
        assert isinstance(tf.matrix, DeviceTensor)
        assert tf.matrix.shape == (1, 4, 4)
        assert tf.matrix.is_gpu
        assert len(tf) == 1

        batch_arr = np.broadcast_to(np.eye(4, dtype=np.float32), (3, 4, 4)).copy()
        batch_dt = DeviceTensor(ort.OrtValue.ortvalue_from_numpy(batch_arr, "cpu", 0))
        batch_tf = RigidTransform3D(matrix=batch_dt)
        single = batch_tf[1]
        assert isinstance(single.matrix, DeviceTensor)
        assert single.matrix.shape == (1, 4, 4)
        np.testing.assert_allclose(single.cpu().matrix, batch_arr[1:2])

        cpu_tf = batch_tf.cpu()
        assert isinstance(cpu_tf.matrix, np.ndarray)
        np.testing.assert_allclose(cpu_tf.matrix, batch_arr)

    def test_depth_map_device_tensor_and_cpu(self) -> None:
        depth_arr = np.ones((2, 8, 8), dtype=np.float32)
        conf_arr = np.full((2, 8, 8), 0.5, dtype=np.float32)
        k_arr = np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)).copy()

        depth_dt = _mock_cuda_dt((8, 8), ptr=0x2000)
        dm_unbatched = DepthMap(depth=depth_dt)
        assert isinstance(dm_unbatched.depth, DeviceTensor)
        assert dm_unbatched.depth.shape == (1, 8, 8)
        assert dm_unbatched.depth.is_gpu

        dm = DepthMap(
            depth=DeviceTensor(ort.OrtValue.ortvalue_from_numpy(depth_arr, "cpu", 0)),
            confidence=DeviceTensor(ort.OrtValue.ortvalue_from_numpy(conf_arr, "cpu", 0)),
            intrinsics=DeviceTensor(ort.OrtValue.ortvalue_from_numpy(k_arr, "cpu", 0)),
        )
        sliced = dm[1]
        assert isinstance(sliced.depth, DeviceTensor)
        assert sliced.depth.shape == (1, 8, 8)
        assert sliced.confidence is not None and sliced.confidence.shape == (1, 8, 8)
        assert sliced.intrinsics is not None and sliced.intrinsics.matrix.shape == (1, 3, 3)

        dm_cpu = dm.cpu()
        assert isinstance(dm_cpu.depth, np.ndarray)
        assert isinstance(dm_cpu.confidence, np.ndarray)
        assert dm_cpu.intrinsics is not None and isinstance(dm_cpu.intrinsics.matrix, np.ndarray)

    def test_feature_embedding_and_instance_segmentation_device_tensor(self) -> None:
        feat_dt = _mock_cuda_dt((4, 16), ptr=0x3000)
        emb = FeatureEmbedding(features=feat_dt, embedding_type="global")
        assert emb[2].features.shape == (1, 16)
        assert emb[1:3].features.shape == (2, 16)

        masks = np.zeros((3, 12, 12), dtype=bool)
        boxes = np.zeros((3, 4), dtype=np.float32)
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        ids = np.array([10, 20, 30], dtype=np.int64)

        seg = InstanceSegmentation(
            masks=DeviceTensor(ort.OrtValue.ortvalue_from_numpy(masks, "cpu", 0)),
            boxes=DeviceTensor(ort.OrtValue.ortvalue_from_numpy(boxes, "cpu", 0)),
            scores=DeviceTensor(ort.OrtValue.ortvalue_from_numpy(scores, "cpu", 0)),
            ids=DeviceTensor(ort.OrtValue.ortvalue_from_numpy(ids, "cpu", 0)),
            names=["a", "b", "c"],
        )
        seg_one = seg[1]
        assert seg_one.masks.shape == (1, 12, 12)
        assert seg_one.boxes.shape == (1, 4)
        assert seg_one.scores.shape == (1,)
        assert seg_one.ids is not None and seg_one.ids.shape == (1,)
        assert seg_one.names == ["b"]

        seg_cpu = seg_one.cpu()
        assert isinstance(seg_cpu.masks, np.ndarray)
        assert isinstance(seg_cpu.boxes, np.ndarray)
        assert isinstance(seg_cpu.scores, np.ndarray)
        assert isinstance(seg_cpu.ids, np.ndarray)

    def test_cuda_ortvalue_zero_copy_roundtrip_in_structures(self) -> None:
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            pytest.skip("CUDAExecutionProvider not available")

        depth_arr = np.arange(2 * 8 * 8, dtype=np.float32).reshape(2, 8, 8)
        depth_cuda = DeviceTensor(
            ort.OrtValue.ortvalue_from_numpy(depth_arr, "cuda", 0), device_id=0
        )
        dm = DepthMap(depth=depth_cuda)
        assert dm.depth.is_gpu
        dm_slice = dm[1]
        assert isinstance(dm_slice.depth, DeviceTensor)
        assert dm_slice.depth.device == "cuda"
        assert dm_slice.depth.shape == (1, 8, 8)
        np.testing.assert_allclose(dm_slice.cpu().depth, depth_arr[1:2])

    def test_remaining_structures_accept_device_tensor(self) -> None:
        def _dt(arr: np.ndarray) -> DeviceTensor:
            return DeviceTensor(ort.OrtValue.ortvalue_from_numpy(arr, "cpu", 0))

        k_mat = np.eye(3, dtype=np.float32)
        cam_k = CameraIntrinsics(matrix=_dt(k_mat))
        assert isinstance(cam_k.matrix, DeviceTensor)
        assert cam_k.matrix.shape == (1, 3, 3)
        np.testing.assert_allclose(cam_k.cpu().matrix, k_mat[None])

        ext_mat = np.eye(4, dtype=np.float32)
        cam_ext = CameraExtrinsics(matrix=_dt(ext_mat))
        assert isinstance(cam_ext.matrix, DeviceTensor)
        np.testing.assert_allclose(cam_ext.cpu().matrix, ext_mat[None])

        bbox = BoundingBox3D(corners=_dt(extents_to_corners([1.0, 2.0, 3.0])))
        assert isinstance(bbox.corners, DeviceTensor)
        assert bbox.corners.shape == (1, 8, 3)
        assert isinstance(bbox.cpu().corners, np.ndarray)

        matches = KeypointMatches(
            keypoints_a=_dt(np.zeros((5, 2), dtype=np.float32)),
            keypoints_b=_dt(np.ones((5, 2), dtype=np.float32)),
            confidence=_dt(np.full((5,), 0.8, dtype=np.float32)),
        )[:2].cpu()
        assert matches.keypoints_a.shape == (2, 2)
        assert matches.confidence.shape == (2,)

        poses = ObjectPose6D(
            pose=_dt(np.repeat(np.eye(4, dtype=np.float32)[None], 3, axis=0)),
            scores=_dt(np.array([0.9, 0.8, 0.7], dtype=np.float32)),
            ids=_dt(np.array([10, 20, 30], dtype=np.int64)),
            names=["a", "b", "c"],
        )[1].cpu()
        assert poses.pose.shape == (1, 4, 4)
        assert poses.scores is not None and poses.scores[0] == pytest.approx(0.8)
        assert poses.ids is not None and poses.ids[0] == 20

        dense_emb = FeatureEmbedding(
            features=_dt(np.ones((2, 4, 4, 8), dtype=np.float32)),
            embedding_type="dense",
            l2_normalized=True,
        )[0].cpu()
        assert dense_emb.features.shape == (1, 4, 4, 8)

        buffers = ImageBuffers(
            rgba=_dt(np.zeros((2, 8, 8, 4), dtype=np.uint8)),
            depth=_dt(np.ones((2, 8, 8), dtype=np.float32)),
            mask=_dt(np.ones((2, 8, 8), dtype=bool)),
        )[1:].cpu()
        assert buffers.rgba is not None and buffers.rgba.shape == (1, 8, 8, 4)
        assert buffers.depth is not None and buffers.depth.shape == (1, 8, 8)
        assert buffers.mask is not None and buffers.mask.shape == (1, 8, 8)

"""Unit tests for Transform2D multi-stage coordinate and intrinsics provenance."""

from __future__ import annotations

import numpy as np
import pytest

from spatialhub.core import Transform2D


class TestTransform2D:
    """Tests resize, letterbox, ROI crop, composition, and intrinsics transforms."""

    def test_validation(self):
        with pytest.raises(ValueError, match="positive"):
            Transform2D(source_hw=(0, 100), target_hw=(100, 100))
        with pytest.raises(ValueError, match="scale_xy"):
            Transform2D(source_hw=(100, 100), target_hw=(100, 100), scale_xy=(0.0, 1.0))
        with pytest.raises(ValueError, match="positive width and height"):
            Transform2D.from_roi((100, 100), (10, 10, 10, 20), (32, 32))

    def test_letterbox_points_boxes_and_intrinsics(self):
        tf = Transform2D.from_letterbox(source_hw=(1080, 1920), target_hw=(640, 640))
        assert tf.scale_xy == pytest.approx((1.0 / 3.0, 1.0 / 3.0))
        # 1080 / 3 = 360 -> pad_y = (640 - 360) / 2 = 140
        assert tf.offset_xy == pytest.approx((0.0, 140.0))

        pts_src = np.array([[960.0, 540.0], [0.0, 0.0]], dtype=np.float32)
        pts_dst = tf.to_target_points(pts_src)
        np.testing.assert_allclose(pts_dst, [[320.0, 320.0], [0.0, 140.0]], atol=1e-4)
        np.testing.assert_allclose(tf.to_source_points(pts_dst), pts_src, atol=1e-4)

        boxes_dst = np.array([[0.0, 140.0, 640.0, 500.0]], dtype=np.float32)
        np.testing.assert_allclose(tf.to_source_boxes(boxes_dst), [[0.0, 0.0, 1920.0, 1080.0]], atol=1e-4)

        K = np.array([[1200.0, 0.0, 960.0], [0.0, 1200.0, 540.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        K_dst = tf.transform_intrinsics(K)
        np.testing.assert_allclose(
            K_dst,
            [[400.0, 0.0, 320.0], [0.0, 400.0, 320.0], [0.0, 0.0, 1.0]],
            atol=1e-4,
        )

    def test_roi_and_compose_chain(self):
        # Stage 1: 1080p -> 640x640 letterbox; Stage 2: ROI crop on 640x640 -> 224x224
        tf_stage1 = Transform2D.from_letterbox((1080, 1920), (640, 640))
        tf_roi = Transform2D.from_roi((640, 640), (160.0, 200.0, 480.0, 440.0), (224, 224))
        tf_full = tf_roi.compose(tf_stage1)

        assert tf_full.source_hw == (1080, 1920)
        assert tf_full.target_hw == (224, 224)

        sample_src = np.array([[960.0, 540.0], [600.0, 300.0]], dtype=np.float32)
        via_steps = tf_roi.to_target_points(tf_stage1.to_target_points(sample_src))
        via_composed = tf_full.to_target_points(sample_src)
        np.testing.assert_allclose(via_composed, via_steps, atol=1e-4)
        np.testing.assert_allclose(tf_full.to_source_points(via_composed), sample_src, atol=1e-3)

        with pytest.raises(ValueError, match="mismatched intermediate size"):
            tf_roi.compose(Transform2D.identity((512, 512)))

    def test_resize_non_centered_letterbox_boxes_and_batched_intrinsics(self):
        tf_resize = Transform2D.from_resize(source_hw=(1080, 1920), target_hw=(480, 640))
        assert tf_resize.scale_xy == pytest.approx((1.0 / 3.0, 480.0 / 1080.0))
        assert tf_resize.offset_xy == pytest.approx((0.0, 0.0))

        boxes_src = np.array([[0.0, 0.0, 1920.0, 1080.0], [300.0, 270.0, 900.0, 810.0]], dtype=np.float32)
        boxes_dst = tf_resize.to_target_boxes(boxes_src)
        np.testing.assert_allclose(boxes_dst[0], [0.0, 0.0, 640.0, 480.0], atol=1e-4)
        np.testing.assert_allclose(tf_resize.to_source_boxes(boxes_dst), boxes_src, atol=1e-4)

        out_of_bounds = np.array([[-50.0, -50.0, 700.0, 520.0]], dtype=np.float32)
        clipped = tf_resize.to_source_boxes(out_of_bounds, clip=True)
        np.testing.assert_allclose(clipped, [[0.0, 0.0, 1920.0, 1080.0]], atol=1e-4)

        tf_top_left = Transform2D.from_letterbox(source_hw=(1080, 1920), target_hw=(640, 640), center=False)
        assert tf_top_left.offset_xy == pytest.approx((0.0, 0.0))

        K_batch = np.repeat(
            np.array([[[1200.0, 0.0, 960.0], [0.0, 1200.0, 540.0], [0.0, 0.0, 1.0]]], dtype=np.float32),
            2,
            axis=0,
        )
        K_out = tf_resize.transform_intrinsics(K_batch)
        assert K_out.shape == (2, 3, 3)
        np.testing.assert_allclose(K_out[1], K_out[0])
        assert K_out[0, 0, 0] == pytest.approx(400.0)
        assert K_out[0, 1, 1] == pytest.approx(1200.0 * (480.0 / 1080.0))

    def test_shape_validation_errors(self):
        tf = Transform2D.identity((100, 100))
        with pytest.raises(ValueError, match="trailing dimension 2"):
            tf.to_target_points(np.zeros((2, 3), dtype=np.float32))
        with pytest.raises(ValueError, match="trailing dimension 2"):
            tf.to_source_points(np.zeros((2, 3), dtype=np.float32))
        with pytest.raises(ValueError, match="trailing dimension 4"):
            tf.to_target_boxes(np.zeros((2, 3), dtype=np.float32))
        with pytest.raises(ValueError, match="trailing dimension 4"):
            tf.to_source_boxes(np.zeros((2, 3), dtype=np.float32))
        with pytest.raises(ValueError, match="trailing shape \\(3, 3\\)"):
            tf.transform_intrinsics(np.eye(4, dtype=np.float32))

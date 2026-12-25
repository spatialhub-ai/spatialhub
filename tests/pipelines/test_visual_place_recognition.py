"""Unit tests for the single-query Visual Place Recognition and fusion pipeline."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.visual_place_recognition import (
    FrameRecord,
    compute_pose_errors,
    encode_database,
    export_fused_ply,
    load_aligned_depth,
    load_calibration,
    load_query_record,
    load_split_records,
    match_pair,
    verify_pair_pnp,
)
from spatialhub.core import TensorSpec, Transform2D
from spatialhub.graphops import ImagePreprocessor, L2Normalizer
from spatialhub.structures import CameraIntrinsics, DepthMap, KeypointMatches, RigidTransform3D
from spatialhub.utils import project_points_to_image, save_image
from spatialhub.utils import project_points_to_image

CALIBRATION_TEXT = """# sample calibration
[K_rgb]
532.57  0.00    320.00
0.00    531.54  240.00
0.00    0.00    1.00

[K_depth]
598.84  0.00    320.00
0.00    587.62  240.00
0.00    0.00    1.00

[T_depth_to_rgb]
1.0  0.0  0.0  -0.023449
0.0  1.0  0.0  -0.006177
0.0  0.0  1.0  -0.010525
0.0  0.0  0.0   1.0

[T_rgb_to_depth]
1.0  0.0  0.0   0.023449
0.0  1.0  0.0   0.006177
0.0  0.0  1.0   0.010525
0.0  0.0  0.0   1.0
"""


class TestHelpers:
    """Tests calibration parsing, pose error calculation, and 7-Scenes loaders."""

    def test_load_calibration(self, tmp_path: Path):
        calib_path = tmp_path / "calibration.txt"
        calib_path.write_text(CALIBRATION_TEXT, encoding="utf-8")
        calib = load_calibration(calib_path)
        assert calib.rgb_intrinsics.matrix[0, 0, 0] == pytest.approx(532.57, abs=1e-3)
        assert calib.depth_intrinsics.matrix[0, 0, 0] == pytest.approx(598.84, abs=1e-3)
        assert calib.depth_to_rgb.matrix[0, 0, 3] == pytest.approx(-0.023449, abs=1e-6)
        assert calib.rgb_to_depth.matrix[0, 0, 3] == pytest.approx(0.023449, abs=1e-6)

    def test_compute_pose_errors(self):
        eye = np.eye(4, dtype=np.float32)
        rot_err, trans_err = compute_pose_errors(eye, eye)
        assert rot_err == pytest.approx(0.0, abs=1e-4)
        assert trans_err == pytest.approx(0.0, abs=1e-5)

        gt_transform = np.eye(4, dtype=np.float32)
        theta = math.radians(10.0)
        gt_transform[:3, :3] = np.array(
            [[math.cos(theta), -math.sin(theta), 0.0], [math.sin(theta), math.cos(theta), 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        gt_transform[:3, 3] = np.array([0.3, 0.4, 0.0], dtype=np.float32)
        rot_err, trans_err = compute_pose_errors(eye, gt_transform)
        assert rot_err == pytest.approx(10.0, abs=1e-2)
        assert trans_err == pytest.approx(0.5, abs=1e-4)

    def test_load_split_and_query_records_applies_rgb_to_depth(self, tmp_path: Path):
        calib_path = tmp_path / "calibration.txt"
        calib_path.write_text(CALIBRATION_TEXT, encoding="utf-8")
        calib = load_calibration(calib_path)

        seq = tmp_path / "seq-01"
        seq.mkdir()
        (tmp_path / "TrainSplit.txt").write_text("sequence1\n", encoding="utf-8")

        rgb0 = seq / "frame-000000.color.png"
        rgb0.write_bytes(b"")
        (seq / "frame-000000.depth.png").write_bytes(b"")
        np.savetxt(seq / "frame-000000.pose.txt", np.eye(4))

        (seq / "frame-000001.color.png").write_bytes(b"")
        (seq / "frame-000001.depth.png").write_bytes(b"")
        np.savetxt(seq / "frame-000001.pose.txt", np.full((4, 4), np.nan))

        records = load_split_records(tmp_path, "TrainSplit.txt", 1, calib)
        assert len(records) == 1
        assert records[0].seq_name == "seq-01"
        assert records[0].world_from_rgb[0, 3] == pytest.approx(0.023449, abs=1e-6)

        query_frame = load_query_record(rgb0, calib)
        assert query_frame.seq_name == "seq-01"
        assert query_frame.world_from_rgb is not None

    def test_load_aligned_depth_warps_and_filters_invalid(self, tmp_path: Path):
        import cv2

        calib_path = tmp_path / "calibration.txt"
        calib_path.write_text(CALIBRATION_TEXT, encoding="utf-8")
        calib = load_calibration(calib_path)

        # Empty / invalid sentinel depth (0 and 65535) returns zero metric map
        invalid_depth = np.zeros((480, 640), dtype=np.uint16)
        invalid_depth[10, 10] = 65535
        invalid_path = tmp_path / "invalid.depth.png"
        cv2.imwrite(str(invalid_path), invalid_depth)
        empty_map = load_aligned_depth(invalid_path, calib)
        assert np.all(empty_map.depth[0] == 0.0)

        # Valid 2.0 m pixel at principal point shifts cleanly into calibrated RGB frame
        valid_depth = np.zeros((480, 640), dtype=np.uint16)
        valid_depth[240, 320] = 2000
        valid_path = tmp_path / "valid.depth.png"
        cv2.imwrite(str(valid_path), valid_depth)
        aligned = load_aligned_depth(valid_path, calib)
        nonzero = np.argwhere(aligned.depth[0] > 0.0)
        assert len(nonzero) == 1
        assert aligned.depth[0, nonzero[0, 0], nonzero[0, 1]] == pytest.approx(2.0 + calib.depth_to_rgb.matrix[0, 2, 3], abs=1e-2)


class TestVerifyPairPnP:
    """Tests metric 6-DoF PnP RANSAC verification."""

    def test_accepts_valid_loop_and_rejects_outliers(self):
        rng = np.random.default_rng(0)
        count = 80
        points_3d = rng.uniform([-0.8, -0.6, 1.5], [0.8, 0.6, 3.0], size=(count, 3)).astype(np.float32)
        intrinsics = np.array([[532.57, 0.0, 320.0], [0.0, 531.54, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)

        theta = math.radians(8.0)
        gt_transform = np.eye(4, dtype=np.float32)
        gt_transform[:3, :3] = np.array(
            [[math.cos(theta), 0.0, math.sin(theta)], [0.0, 1.0, 0.0], [-math.sin(theta), 0.0, math.cos(theta)]],
            dtype=np.float32,
        )
        gt_transform[:3, 3] = np.array([0.15, -0.05, 0.1], dtype=np.float32)

        database_points, _ = project_points_to_image(points_3d, intrinsics)
        query_points, _ = project_points_to_image(points_3d, intrinsics, pose=gt_transform)

        depth = np.full((480, 640), 2.0, dtype=np.float32)
        u = np.clip(np.round(database_points[:, 0]).astype(int), 0, 639)
        v = np.clip(np.round(database_points[:, 1]).astype(int), 0, 479)
        depth[v, u] = points_3d[:, 2]

        matches = KeypointMatches(database_points.astype(np.float32), query_points.astype(np.float32), np.ones(count, dtype=np.float32))
        estimated, mask = verify_pair_pnp(matches, DepthMap(depth), CameraIntrinsics(intrinsics))
        assert estimated is not None
        assert len(matches[mask]) == count
        rot_err, trans_err = compute_pose_errors(estimated.matrix[0], gt_transform)
        assert rot_err < 0.5
        assert trans_err < 0.02

        outliers = KeypointMatches(
            rng.uniform([50, 50], [590, 430], size=(60, 2)).astype(np.float32),
            rng.uniform([50, 50], [590, 430], size=(60, 2)).astype(np.float32),
            np.ones(60, dtype=np.float32),
        )
        estimated_outliers, _ = verify_pair_pnp(
            outliers,
            DepthMap(np.full((480, 640), 2.0, dtype=np.float32)),
            CameraIntrinsics(intrinsics),
        )
        assert estimated_outliers is None

    def test_rejects_too_few_matches_invalid_depth_and_low_spread(self):
        intrinsics = np.array([[532.57, 0.0, 320.0], [0.0, 531.54, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)

        # Fewer than MIN_INLIERS matches
        few = KeypointMatches(np.zeros((10, 2), dtype=np.float32), np.zeros((10, 2), dtype=np.float32), np.ones(10, dtype=np.float32))
        est_few, mask_few = verify_pair_pnp(few, DepthMap(np.full((480, 640), 2.0, dtype=np.float32)), CameraIntrinsics(intrinsics))
        assert est_few is None
        assert len(mask_few) == 10 and not np.any(mask_few)

        # Depth outside [Z_MIN_M, Z_MAX_M]
        pts = np.tile(np.array([[320.0, 240.0]], dtype=np.float32), (40, 1))
        out_range = KeypointMatches(pts, pts, np.ones(40, dtype=np.float32))
        est_far, _ = verify_pair_pnp(out_range, DepthMap(np.full((480, 640), 10.0, dtype=np.float32)), CameraIntrinsics(intrinsics))
        assert est_far is None

        # Accurate 3D-2D correspondences clustered in a tiny 10x10 patch fail MIN_SPREAD_PX
        rng = np.random.default_rng(1)
        cluster_3d = rng.uniform([-0.01, -0.01, 2.0], [0.01, 0.01, 2.05], size=(50, 3)).astype(np.float32)
        db_pts, _ = project_points_to_image(cluster_3d, intrinsics)
        q_pts, _ = project_points_to_image(cluster_3d, intrinsics)
        cluster_matches = KeypointMatches(db_pts.astype(np.float32), q_pts.astype(np.float32), np.ones(50, dtype=np.float32))
        est_cluster, _ = verify_pair_pnp(cluster_matches, DepthMap(np.full((480, 640), 2.0, dtype=np.float32)), CameraIntrinsics(intrinsics))
        assert est_cluster is None


class TestMatchPair:
    """Tests keypoint un-mapping and bounds filtering across resize and pad modes."""

    def test_unmaps_letterboxed_and_padded_keypoints(self):
        from unittest.mock import MagicMock

        from spatialhub.core.tensor import DeviceTensor

        # Source (50, 100) -> letterboxed to (64, 64) with scale=0.64, new_hw=(32, 64), pad_y=16:
        #   point 0: target (32, 32) -> source (50, 25) and target (16, 24) -> source (25, 12.5) [kept]
        #   point 1: target (32, 5)  -> source (50, -17.2) in top letterbox bar [filtered]
        #   point 2: target (70, 32) -> beyond padded width [filtered]
        mock_matcher = MagicMock()
        mock_matcher.input_names = ["image0", "image1"]
        mock_matcher.run.return_value = {
            "mkpts0_f": DeviceTensor.from_numpy(np.array([[32.0, 32.0], [32.0, 5.0], [70.0, 32.0]], dtype=np.float32)),
            "mkpts1_f": DeviceTensor.from_numpy(np.array([[16.0, 24.0], [16.0, 24.0], [16.0, 24.0]], dtype=np.float32)),
            "mconf": DeviceTensor.from_numpy(np.array([0.9, 0.8, 0.7], dtype=np.float32)),
        }

        img_a = np.zeros((50, 100, 3), dtype=np.uint8)
        img_b = np.zeros((50, 100, 3), dtype=np.uint8)

        with ImagePreprocessor(
            channels=1,
            resize_hw=(64, 64),
            resize_mode="letterbox",
            pad_to_multiple=32,
            providers="cpu",
        ) as preproc:
            tf = Transform2D.from_letterbox((50, 100), (64, 64))
            matches = match_pair(mock_matcher, preproc, img_a, img_b, frame_transform=tf)

        assert len(matches) == 1
        np.testing.assert_allclose(matches.keypoints_a, [[50.0, 25.0]], atol=1e-4)
        np.testing.assert_allclose(matches.keypoints_b, [[25.0, 12.5]], atol=1e-4)
        np.testing.assert_allclose(matches.confidence, [0.9], atol=1e-6)

    def test_unmaps_upscaled_and_multiple_padded_keypoints(self):
        from unittest.mock import MagicMock

        from spatialhub.core.tensor import DeviceTensor

        # Source (40, 60) -> resized to (80, 120) [scale=2x], padded by pad_to_multiple=32 to (96, 128):
        #   point 0: target (100, 70) -> source (50, 35) [kept even though > source hw before un-mapping]
        #   point 1: target (124, 90) -> source (62, 45) inside right/bottom padding [filtered]
        mock_matcher = MagicMock()
        mock_matcher.input_names = ["image0", "image1"]
        mock_matcher.run.return_value = {
            "mkpts0_f": DeviceTensor.from_numpy(np.array([[100.0, 70.0], [124.0, 90.0]], dtype=np.float32)),
            "mkpts1_f": DeviceTensor.from_numpy(np.array([[80.0, 50.0], [80.0, 50.0]], dtype=np.float32)),
            "mconf": DeviceTensor.from_numpy(np.array([0.95, 0.5], dtype=np.float32)),
        }

        img = np.zeros((40, 60, 3), dtype=np.uint8)
        with ImagePreprocessor(
            channels=1,
            resize_hw=(80, 120),
            resize_mode="resize",
            pad_to_multiple=32,
            providers="cpu",
        ) as preproc:
            tf = Transform2D.from_resize((40, 60), (80, 120))
            matches = match_pair(mock_matcher, preproc, img, img, frame_transform=tf)

        assert len(matches) == 1
        np.testing.assert_allclose(matches.keypoints_a, [[50.0, 35.0]], atol=1e-4)
        np.testing.assert_allclose(matches.keypoints_b, [[40.0, 25.0]], atol=1e-4)

    def test_empty_matches_and_distinct_pair_slices(self):
        from unittest.mock import MagicMock

        from spatialhub.core.tensor import DeviceTensor

        seen_pairs: list[tuple[np.ndarray, np.ndarray]] = []

        def _fake_run(feed, **_kwargs):
            seen_pairs.append((feed["image0"].numpy().copy(), feed["image1"].numpy().copy()))
            return {
                "mkpts0_f": DeviceTensor.from_numpy(np.empty((0, 2), dtype=np.float32)),
                "mkpts1_f": DeviceTensor.from_numpy(np.empty((0, 2), dtype=np.float32)),
                "mconf": DeviceTensor.from_numpy(np.empty((0,), dtype=np.float32)),
            }

        mock_matcher = MagicMock()
        mock_matcher.input_names = ["image0", "image1"]
        mock_matcher.run.side_effect = _fake_run

        img_a = np.full((32, 32, 3), 20, dtype=np.uint8)
        img_b = np.full((32, 32, 3), 200, dtype=np.uint8)
        with ImagePreprocessor(channels=1, pixel_scale=1.0 / 255.0, pad_to_multiple=32, providers="cpu") as preproc:
            matches = match_pair(mock_matcher, preproc, img_a, img_b)

        assert len(matches) == 0
        assert len(seen_pairs) == 1
        assert not np.allclose(seen_pairs[0][0], seen_pairs[0][1])


class TestEncodeAndFusion:
    """Tests CUDA database encoding into TensorPool and CPU/GPU point-cloud PLY export."""

    def test_encode_database_static_batch_tail_on_cuda(self, tmp_path: Path):
        from unittest.mock import MagicMock

        import onnxruntime as ort

        from spatialhub.core.tensor import DeviceTensor

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            pytest.skip("CUDAExecutionProvider is not available")

        records = []
        for i in range(5):
            rgb = tmp_path / f"frame-{i:06d}.color.png"
            save_image(np.full((16, 16, 3), 40 * (i + 1), dtype=np.uint8), rgb)
            records.append(FrameRecord("seq-01", rgb, rgb, None))

        mock_descriptor = MagicMock()
        mock_descriptor.device = "cuda"
        mock_descriptor.device_id = 0
        mock_descriptor.input.return_value = TensorSpec("image", (4, 3, 16, 16), np.dtype("float32"))
        mock_descriptor.output.return_value = TensorSpec("cls_token", (4, 8), np.dtype("float32"))

        def _fake_desc(feed, **_kwargs):
            arr = feed["image"].numpy()
            vec = arr.mean(axis=(2, 3))
            feats = np.concatenate([vec, vec, np.ones((len(arr), 2), dtype=np.float32)], axis=1).astype(np.float32)
            return {"cls_token": DeviceTensor.from_ortvalue(ort.OrtValue.ortvalue_from_numpy(feats, "cuda", 0), device_id=0)}

        mock_descriptor.run.side_effect = _fake_desc

        with (
            ImagePreprocessor(channels=3, resize_hw=(16, 16), providers="cuda") as preproc,
            L2Normalizer(ndim=2, input_dtype=np.float32, providers="cuda") as normalizer,
        ):
            emb = encode_database(records, mock_descriptor, preproc, normalizer)
            assert emb.features.shape == (5, 8)
            assert emb.features.device == "cuda"
            arr = emb.features.numpy()
            norms = np.linalg.norm(arr, axis=1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_export_fused_ply_writes_valid_vertices(self, tmp_path: Path):
        import trimesh

        intrinsics = CameraIntrinsics(np.array([[100.0, 0.0, 4.0], [0.0, 100.0, 4.0], [0.0, 0.0, 1.0]], dtype=np.float32))
        db_img = np.full((8, 8, 3), 200, dtype=np.uint8)
        q_img = np.full((8, 8, 3), 100, dtype=np.uint8)
        depth_arr = np.zeros((8, 8), dtype=np.float32)
        depth_arr[2:4, 2:4] = 1.5  # 4 valid pixels per frame
        db_depth = DepthMap(depth_arr, depth_type="metric", intrinsics=intrinsics)
        q_depth = DepthMap(depth_arr, depth_type="metric", intrinsics=intrinsics)

        ply_path = tmp_path / "fused.ply"
        count = export_fused_ply(
            ply_path,
            db_img,
            db_depth,
            q_img,
            q_depth,
            RigidTransform3D(np.eye(4, dtype=np.float32)),
            intrinsics,
            providers="cpu",
        )
        assert count == 8
        assert ply_path.exists()
        cloud = trimesh.load(str(ply_path))
        assert len(cloud.vertices) == 8

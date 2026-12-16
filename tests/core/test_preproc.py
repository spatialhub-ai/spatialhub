"""Unit and integration tests for ImagePreprocessor and RoiBatcher."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
import pytest

from spatialhub.core import DeviceTensor, ImagePreprocessor, RoiBatcher


class TestImagePreprocessor:
    """Tests HWC/NHWC uint8 -> NCHW float16/float32 conversion, resize, and normalization."""

    def test_validation_errors(self):
        with pytest.raises(ValueError, match="channels"):
            ImagePreprocessor(channels=0, providers="cpu")
        with pytest.raises(ValueError, match="mean and std"):
            ImagePreprocessor(channels=3, mean=(0.0, 0.0), providers="cpu")
        with pytest.raises(ValueError, match="std values"):
            ImagePreprocessor(channels=3, std=(1.0, 0.0, 1.0), providers="cpu")
        with pytest.raises(ValueError, match="resize_hw"):
            ImagePreprocessor(resize_hw=(0, 32), providers="cpu")

    def test_cpu_hwc_uint8_normalize_and_resize(self):
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        img = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)

        with ImagePreprocessor(mean=mean, std=std, providers="cpu") as preproc:
            out_dt = preproc.run(img, sync=True)
            assert isinstance(out_dt, DeviceTensor)
            assert out_dt.shape == (1, 3, 4, 6)
            assert out_dt.dtype == np.float32
            assert out_dt.memory_format == "nchw"

            expected = ((img.astype(np.float32) / 255.0) - np.array(mean, dtype=np.float32)) / np.array(
                std, dtype=np.float32
            )
            expected_nchw = np.transpose(expected, (2, 0, 1))[None, ...]
            np.testing.assert_allclose(out_dt.numpy(), expected_nchw, rtol=1e-5, atol=1e-5)

        with ImagePreprocessor(resize_hw=(8, 12), output_dtype=np.float16, providers="cpu") as resizer:
            batch = np.stack([img, img], axis=0)
            out_fp16 = resizer.run(batch, sync=True)
            assert out_fp16.shape == (2, 3, 8, 12)
            assert out_fp16.dtype == np.float16
            assert out_fp16.memory_format == "nchw"


class TestRoiBatcher:
    """Tests RoiAlign cropping, empty-box short-circuiting, and GPU chaining."""

    def test_empty_rois_returns_none(self):
        img_nchw = np.zeros((1, 3, 16, 16), dtype=np.float32)
        empty_boxes = np.zeros((0, 4), dtype=np.float32)
        with RoiBatcher((8, 8), providers="cpu") as batcher:
            assert batcher.run(img_nchw, empty_boxes) is None

    def test_cpu_roi_batcher_and_renormalization(self):
        img = np.zeros((2, 3, 16, 16), dtype=np.float32)
        img[0, :, 2:6, 2:6] = 1.0
        img[1, :, 8:12, 8:12] = 2.0
        boxes = np.array([[2.0, 2.0, 6.0, 6.0], [8.0, 8.0, 12.0, 12.0]], dtype=np.float32)
        batch_indices = np.array([0, 1], dtype=np.int64)

        with RoiBatcher((4, 4), mean=(1.0, 1.0, 1.0), std=(0.5, 0.5, 0.5), providers="cpu") as batcher:
            out_dt = batcher.run(img, boxes, batch_indices=batch_indices, sync=True)
            assert out_dt is not None
            assert out_dt.shape == (2, 3, 4, 4)
            assert out_dt.memory_format == "nchw"
            arr = out_dt.numpy()
            # (1.0 - 1.0) / 0.5 == 0.0 and (2.0 - 1.0) / 0.5 == 2.0
            np.testing.assert_allclose(arr[0], 0.0, atol=1e-4)
            np.testing.assert_allclose(arr[1], 2.0, atol=1e-4)

    def test_cuda_preproc_to_roi_batcher_gpu_chain(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            pytest.skip("CUDAExecutionProvider is not available")

        frame = np.full((16, 16, 3), 255, dtype=np.uint8)
        boxes = np.array([[2.0, 2.0, 10.0, 10.0], [4.0, 4.0, 12.0, 12.0]], dtype=np.float32)

        with ImagePreprocessor(providers="cuda") as preproc, RoiBatcher((6, 6), providers="cuda") as batcher:
            img_gpu = preproc.run(frame, sync=False)
            assert img_gpu.device == "cuda"
            rois_gpu = batcher.run(img_gpu, boxes, sync=True)
            assert rois_gpu is not None
            assert rois_gpu.device == "cuda"
            assert rois_gpu.shape == (2, 3, 6, 6)
            np.testing.assert_allclose(rois_gpu.numpy(), 1.0, atol=1e-5)

    def test_cpu_roi_batcher_with_masks_and_scaled_resolution(self):
        img = np.ones((1, 3, 16, 16), dtype=np.float32)
        boxes = np.array([[0.0, 0.0, 8.0, 8.0], [8.0, 8.0, 16.0, 16.0]], dtype=np.float32)

        # Masks at half resolution (8x8): top-left active on mask 0, bottom-right active on mask 1
        masks_half = np.zeros((2, 8, 8), dtype=np.float32)
        masks_half[0, 0:2, 0:2] = 1.0
        masks_half[1, 6:8, 6:8] = 1.0

        with RoiBatcher((4, 4), mask_threshold=0.5, providers="cpu") as batcher:
            out_dt = batcher.run(img, boxes, masks=masks_half, sync=True)
            assert out_dt is not None
            assert out_dt.shape == (2, 3, 4, 4)
            arr = out_dt.numpy()
            # Inside box 0 ([0..8, 0..8] -> mask [0..4, 0..4]), only top-left quadrant [0..2, 0..2] is active
            np.testing.assert_allclose(arr[0, :, 0:2, 0:2], 1.0, atol=1e-4)
            np.testing.assert_allclose(arr[0, :, 2:4, 2:4], 0.0, atol=1e-4)
            # Inside box 1 ([8..16, 8..16] -> mask [4..8, 4..8]), only bottom-right quadrant [2:4, 2:4] is active
            np.testing.assert_allclose(arr[1, :, 2:4, 2:4], 1.0, atol=1e-4)
            np.testing.assert_allclose(arr[1, :, 0:2, 0:2], 0.0, atol=1e-4)

            # Empty K == 0 with empty masks still returns None cleanly
            empty = batcher.run(img, np.zeros((0, 4), dtype=np.float32), masks=np.zeros((0, 8, 8), dtype=np.float32))
            assert empty is None

            with pytest.raises(ValueError, match="masks matching boxes"):
                batcher.run(img, boxes, masks=np.ones((1, 8, 8), dtype=np.float32))

    def test_cuda_roi_batcher_with_masks_fp16(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            pytest.skip("CUDAExecutionProvider is not available")

        frame = np.full((16, 16, 3), 255, dtype=np.uint8)
        boxes = np.array([[0.0, 0.0, 16.0, 16.0]], dtype=np.float32)
        masks = np.zeros((1, 1, 16, 16), dtype=np.float32)
        masks[0, 0, :8, :8] = 1.0

        with (
            ImagePreprocessor(output_dtype=np.float16, providers="cuda") as preproc,
            RoiBatcher((4, 4), dtype=np.float16, providers="cuda") as batcher,
        ):
            img_gpu = preproc.run(frame, sync=False)
            rois_gpu = batcher.run(img_gpu, boxes, masks=masks, sync=True)
            assert rois_gpu is not None
            assert rois_gpu.device == "cuda"
            assert rois_gpu.dtype == np.float16
            arr = rois_gpu.numpy()
            np.testing.assert_allclose(arr[0, :, :2, :2], 1.0, atol=1e-3)
            np.testing.assert_allclose(arr[0, :, 2:, 2:], 0.0, atol=1e-3)

    def test_roi_batcher_roialign_with_masks_multi_frame(self):
        """Exercise RoiAlign mask runner when batch_indices spans multiple frames (N > 1)."""
        img_arr = np.zeros((2, 3, 16, 16), dtype=np.float32)
        img_arr[0, :, :, :] = 1.0
        img_arr[1, :, :, :] = 2.0
        img_dt = DeviceTensor.from_ortvalue(ort.OrtValue.ortvalue_from_numpy(img_arr, "cpu", 0))

        boxes = np.array([[0.0, 0.0, 16.0, 16.0], [0.0, 0.0, 16.0, 16.0]], dtype=np.float32)
        batch_indices = np.array([0, 1], dtype=np.int64)
        masks = np.zeros((2, 8, 8), dtype=np.float32)
        masks[0, :4, :4] = 1.0
        masks[1, 4:, 4:] = 1.0

        with RoiBatcher((4, 4), providers="cpu") as batcher:
            out_dt = batcher.run(img_dt, boxes, batch_indices=batch_indices, masks=masks, sync=True)
            assert out_dt is not None
            arr = out_dt.numpy()
            np.testing.assert_allclose(arr[0, :, :2, :2], 1.0, atol=1e-4)
            np.testing.assert_allclose(arr[0, :, 2:, 2:], 0.0, atol=1e-4)
            np.testing.assert_allclose(arr[1, :, 2:, 2:], 2.0, atol=1e-4)
            np.testing.assert_allclose(arr[1, :, :2, :2], 0.0, atol=1e-4)

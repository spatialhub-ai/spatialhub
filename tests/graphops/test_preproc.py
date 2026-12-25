"""Unit and integration tests for ImagePreprocessor and RoiBatcher."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
import pytest

from spatialhub.core import DeviceTensor
from spatialhub.graphops import ImagePreprocessor, RoiBatcher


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

    def test_validation_extended_options(self):
        with pytest.raises(ValueError, match="resize_mode"):
            ImagePreprocessor(resize_mode="crop", providers="cpu")
        with pytest.raises(ValueError, match="requires resize_hw"):
            ImagePreprocessor(resize_mode="letterbox", providers="cpu")
        with pytest.raises(ValueError, match="pad_to_multiple"):
            ImagePreprocessor(pad_to_multiple=0, providers="cpu")

    def test_cpu_single_channel_and_pad_to_multiple(self):
        img = np.full((10, 14, 1), 128, dtype=np.uint8)
        with ImagePreprocessor(channels=1, pad_to_multiple=8, providers="cpu") as preproc:
            out_dt = preproc.run(img, sync=True)
            assert out_dt.shape == (1, 1, 16, 16)
            assert out_dt.dtype == np.float32
            assert out_dt.memory_format == "nchw"
            arr = out_dt.numpy()
            np.testing.assert_allclose(arr[0, 0, :10, :14], 128.0 / 255.0, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(arr[0, 0, 10:, :], 0.0, atol=1e-6)
            np.testing.assert_allclose(arr[0, 0, :, 14:], 0.0, atol=1e-6)

    def test_cpu_letterbox_preserves_aspect_ratio(self):
        # 10x20 image into 20x20 target -> scales to 10x20, pads 5 top and 5 bottom
        img = np.full((10, 20, 3), 255, dtype=np.uint8)
        with ImagePreprocessor(
            resize_hw=(20, 20),
            resize_mode="letterbox",
            pad_value=0.0,
            providers="cpu",
        ) as preproc:
            out_dt = preproc.run(img, sync=True)
            assert out_dt.shape == (1, 3, 20, 20)
            arr = out_dt.numpy()
            np.testing.assert_allclose(arr[0, :, :5, :], 0.0, atol=1e-6)
            np.testing.assert_allclose(arr[0, :, 5:15, :], 1.0, atol=1e-5)
            np.testing.assert_allclose(arr[0, :, 15:, :], 0.0, atol=1e-6)

    def test_cpu_letterbox_tall_and_asymmetric_padding(self):
        # tall 20x10 into 20x20 -> pads 5 left and 5 right
        tall = np.full((20, 10, 3), 255, dtype=np.uint8)
        with ImagePreprocessor(
            resize_hw=(20, 20),
            resize_mode="letterbox",
            pad_value=0.0,
            providers="cpu",
        ) as preproc:
            out_dt = preproc.run(tall, sync=True)
            assert out_dt.shape == (1, 3, 20, 20)
            arr = out_dt.numpy()
            np.testing.assert_allclose(arr[0, :, :, :5], 0.0, atol=1e-6)
            np.testing.assert_allclose(arr[0, :, :, 5:15], 1.0, atol=1e-5)
            np.testing.assert_allclose(arr[0, :, :, 15:], 0.0, atol=1e-6)

        # odd/asymmetric padding: 10x20 into 21x21 -> scale=21/20=1.05 -> new_h=10, new_w=21
        # total_pad_h=11 -> pad_top=5, pad_bottom=6
        wide = np.full((2, 10, 20, 3), 200, dtype=np.uint8)
        with ImagePreprocessor(
            resize_hw=(21, 21),
            resize_mode="letterbox",
            pad_value=0.0,
            providers="cpu",
        ) as preproc:
            out_dt = preproc.run(wide, sync=True)
            assert out_dt.shape == (2, 3, 21, 21)
            arr = out_dt.numpy()
            np.testing.assert_allclose(arr[:, :, :5, :], 0.0, atol=1e-6)
            np.testing.assert_allclose(arr[:, :, 5:15, :], 200.0 / 255.0, atol=1e-4)
            np.testing.assert_allclose(arr[:, :, 15:, :], 0.0, atol=1e-6)

    def test_cpu_letterbox_pad_value_with_normalization(self):
        mean = (0.5, 0.25, 0.0)
        std = (0.5, 0.5, 1.0)
        pad_val = 127.5
        img = np.full((10, 20, 3), 255, dtype=np.uint8)
        expected_pad = np.array(
            [((pad_val / 255.0) - m) / s for m, s in zip(mean, std)],
            dtype=np.float32,
        ).reshape(1, 3, 1, 1)
        expected_fg = np.array(
            [(1.0 - m) / s for m, s in zip(mean, std)],
            dtype=np.float32,
        ).reshape(1, 3, 1, 1)

        with ImagePreprocessor(
            mean=mean,
            std=std,
            resize_hw=(20, 20),
            resize_mode="letterbox",
            pad_value=pad_val,
            providers="cpu",
        ) as preproc:
            arr = preproc.run(img, sync=True).numpy()
            assert arr.shape == (1, 3, 20, 20)
            np.testing.assert_allclose(arr[:, :, :5, :], np.broadcast_to(expected_pad, (1, 3, 5, 20)), atol=1e-5)
            np.testing.assert_allclose(arr[:, :, 5:15, :], np.broadcast_to(expected_fg, (1, 3, 10, 20)), atol=1e-5)
            np.testing.assert_allclose(arr[:, :, 15:, :], np.broadcast_to(expected_pad, (1, 3, 5, 20)), atol=1e-5)

    def test_cpu_pad_to_multiple_exact_and_combined_with_resize(self):
        exact = np.full((2, 16, 24, 1), 64, dtype=np.uint8)
        with ImagePreprocessor(channels=1, pad_to_multiple=8, providers="cpu") as preproc:
            out_dt = preproc.run(exact, sync=True)
            assert out_dt.shape == (2, 1, 16, 24)
            np.testing.assert_allclose(out_dt.numpy(), 64.0 / 255.0, atol=1e-5)

        # resize_hw=(10, 14) with pad_to_multiple=8 -> padded to (16, 16)
        img = np.full((6, 8, 3), 255, dtype=np.uint8)
        with ImagePreprocessor(resize_hw=(10, 14), pad_to_multiple=8, providers="cpu") as preproc:
            arr = preproc.run(img, sync=True).numpy()
            assert arr.shape == (1, 3, 16, 16)
            np.testing.assert_allclose(arr[0, :, :10, :14], 1.0, atol=1e-5)
            np.testing.assert_allclose(arr[0, :, 10:, :], 0.0, atol=1e-6)
            np.testing.assert_allclose(arr[0, :, :, 14:], 0.0, atol=1e-6)

    def test_cuda_letterbox_and_pad_to_multiple_fp16(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            pytest.skip("CUDAExecutionProvider is not available")

        img = np.full((2, 10, 20, 3), 255, dtype=np.uint8)
        with ImagePreprocessor(
            resize_hw=(20, 20),
            resize_mode="letterbox",
            pad_to_multiple=16,
            pad_value=0.0,
            output_dtype=np.float16,
            providers="cuda",
        ) as preproc:
            out_gpu = preproc.run(img, sync=True)
            assert out_gpu.device == "cuda"
            assert out_gpu.dtype == np.float16
            # letterbox -> 20x20, pad_to_multiple=16 -> 32x32
            assert out_gpu.shape == (2, 3, 32, 32)
            arr = out_gpu.numpy()
            np.testing.assert_allclose(arr[:, :, :5, :20], 0.0, atol=1e-3)
            np.testing.assert_allclose(arr[:, :, 5:15, :20], 1.0, atol=1e-3)
            np.testing.assert_allclose(arr[:, :, 20:, :], 0.0, atol=1e-3)
            np.testing.assert_allclose(arr[:, :, :, 20:], 0.0, atol=1e-3)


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


class TestTransform2DParity:
    """Tests that Transform2D.from_letterbox matches ImagePreprocessor ONNX padding."""

    def test_transform_letterbox_matches_actual_onnx_odd_padding(self):
        from spatialhub.core import Transform2D

        # Use odd aspect/padding (31x53 -> 64x64) so integer //2 pad parity is exercised
        src = np.zeros((31, 53, 1), dtype=np.uint8)
        src[10, 20, 0] = 255
        with ImagePreprocessor(
            channels=1,
            pixel_scale=1.0 / 255.0,
            resize_hw=(64, 64),
            resize_mode="letterbox",
            pad_to_multiple=32,
            providers="cpu",
        ) as preproc:
            out = preproc.run(src, sync=True).numpy()[0, 0]
            y_out, x_out = np.unravel_index(np.argmax(out), out.shape)
            mapped = Transform2D.from_letterbox((31, 53), (64, 64)).to_source_points(
                np.array([[float(x_out), float(y_out)]], dtype=np.float32)
            )[0]
            np.testing.assert_allclose(mapped, [20.0, 10.0], atol=1.0)


class TestImageGraphBlocks:
    """Tests for composable transpose, cast, and convert_color GraphBuilder blocks."""

    def _run_block(self, build_fn, inp: np.ndarray) -> np.ndarray:
        from spatialhub.core import GraphBuilder, IOBindingRunner

        gb = GraphBuilder("test_block")
        x = gb.input("in", inp.dtype, ["N" if i == 0 else s for i, s in enumerate(inp.shape)])
        y = build_fn(gb, x)
        with IOBindingRunner.from_bytes(gb.build({"out": y}), providers="cpu") as runner:
            return runner.run({"in": inp}, sync=True)["out"].numpy()

    def test_transpose_and_cast(self):
        from spatialhub.graphops.blocks import cast, transpose

        img = np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3)
        out = self._run_block(lambda gb, x: cast(gb, transpose(gb, x, (0, 3, 1, 2)), np.float16), img)
        assert out.shape == (2, 3, 3, 4) and out.dtype == np.float16
        np.testing.assert_allclose(out, np.transpose(img, (0, 3, 1, 2)).astype(np.float16))

    def test_convert_color_modes(self):
        from spatialhub.graphops.blocks import convert_color, transpose

        rgb = np.array([[[[10, 50, 200], [30, 60, 90]]]], dtype=np.uint8)
        bgr = self._run_block(lambda gb, x: convert_color(gb, x, "RGB", "BGR", channel_axis=-1), rgb)
        assert bgr.dtype == np.uint8
        np.testing.assert_array_equal(bgr, rgb[..., ::-1])

        bgra = self._run_block(lambda gb, x: convert_color(gb, x, "RGB", "BGRA", channel_axis=-1), rgb)
        assert bgra.shape == (1, 1, 2, 4) and bgra.dtype == np.uint8
        np.testing.assert_array_equal(bgra[..., :3], rgb[..., ::-1])
        assert np.all(bgra[..., 3] == 255)

        gray_u8 = self._run_block(lambda gb, x: convert_color(gb, x, "RGB", "GRAY", channel_axis=-1), rgb)
        gray_f32 = self._run_block(
            lambda gb, x: convert_color(gb, x, "RGB", "GRAY", channel_axis=-1, dtype=np.float32), rgb
        )
        expected_f32 = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
        assert gray_u8.dtype == np.uint8 and gray_f32.dtype == np.float32
        np.testing.assert_allclose(gray_f32[..., 0], expected_f32, rtol=1e-5)
        np.testing.assert_array_equal(gray_u8[..., 0], np.round(expected_f32).astype(np.uint8))

        rgba = self._run_block(
            lambda gb, x: convert_color(gb, transpose(gb, x, (0, 3, 1, 2)), "GRAY", "RGBA"), gray_u8
        )
        assert rgba.shape == (1, 4, 1, 2) and np.all(rgba[:, 3] == 255)
        np.testing.assert_array_equal(rgba[:, 0], gray_u8[..., 0])

    def test_dynamic_resize_letterbox_pad_and_normalize_noop(self):
        from spatialhub.core import GraphBuilder, IOBindingRunner
        from spatialhub.graphops.blocks import letterbox, normalize, pad_to_multiple, resize, transpose

        img = np.full((1, 10, 20, 3), 200, dtype=np.uint8)
        gb = GraphBuilder("dyn_spatial")
        x = gb.input("in", np.uint8, ("N", "H", "W", 3))
        dst_hw = gb.input("size", np.int64, (2,))
        mult = gb.input("mult", np.int64, (1,))
        cur = transpose(gb, x, (0, 3, 1, 2))
        cur = letterbox(gb, cur, dst_hw, pad_value=0.0)
        cur = pad_to_multiple(gb, cur, mult, pad_value=0.0)
        with IOBindingRunner.from_bytes(gb.build({"out": cur}), providers="cpu") as runner:
            out = runner.run(
                {
                    "in": img,
                    "size": np.array([20, 20], dtype=np.int64),
                    "mult": np.array([16], dtype=np.int64),
                },
                sync=True,
            )["out"].numpy()
        assert out.dtype == np.uint8 and out.shape == (1, 3, 32, 32)
        assert np.all(out[0, :, 5:15, :20] == 200) and np.all(out[0, :, :5, :] == 0)

        gb2 = GraphBuilder("resize_noop")
        x2 = gb2.input("in", np.float32, ("N", 3, 8, 8))
        y2 = normalize(gb2, pad_to_multiple(gb2, resize(gb2, x2, (8, 8), mode="nearest"), 8))
        assert y2.shape == ("N", 3, 8, 8)

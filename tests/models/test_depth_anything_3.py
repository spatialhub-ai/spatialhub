"""Integration and unit tests for DepthAnything3Adapter."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import onnxruntime as ort
import pytest

from spatialhub import DepthAnything3
from spatialhub.core.tensor import DeviceTensor
from spatialhub.models.depth_anything_3.adapter import DepthAnything3Adapter
from spatialhub.structures import CameraExtrinsics, CameraIntrinsics, DepthMap


def _make_mock_da3_session(
    dummy_depth: np.ndarray,
    dummy_conf: np.ndarray,
    dummy_sky: np.ndarray,
    dummy_ext: np.ndarray,
    dummy_int: np.ndarray,
) -> MagicMock:
    session = MagicMock()
    session.get_providers.return_value = ["CPUExecutionProvider"]
    session.get_inputs.return_value = [MagicMock(name=n) for n in ("image", "extrinsics_in", "intrinsics_in")]
    for m, n in zip(session.get_inputs.return_value, ("image", "extrinsics_in", "intrinsics_in")):
        m.name = n

    out_names = ("depth", "depth_conf", "sky", "extrinsics_out", "intrinsics_out")
    out_nodes = []
    for n in out_names:
        node = MagicMock()
        node.name = n
        out_nodes.append(node)
    session.get_outputs.return_value = out_nodes

    outputs_np = [dummy_depth, dummy_conf, dummy_sky, dummy_ext, dummy_int]
    session.run.return_value = outputs_np
    mock_binding = MagicMock()
    mock_binding.get_outputs.return_value = [
        ort.OrtValue.ortvalue_from_numpy(arr, "cpu", 0)
        for arr in outputs_np
    ]
    session.io_binding.return_value = mock_binding
    return session



class TestDepthAnything3Init:
    """Test suite for DepthAnything3 adapter initialization and parameter validation."""

    def test_init_invalid_model_name_type_raises(self):
        """Test exception when an invalid model_name type is passed."""
        with pytest.raises(TypeError, match="model_name must be a string preset"):
            DepthAnything3(model_name=12345)

    def test_init_unsupported_model_name_raises(self):
        """Test exception when an unsupported model_name string is passed."""
        with pytest.raises(ValueError, match="Unsupported model_name 'unsupported_model'"):
            DepthAnything3(model_name="unsupported_model")

    @pytest.mark.parametrize("invalid_res", [-1, 0, 500, 505, 100])
    def test_init_invalid_process_res_raises(self, invalid_res: int):
        """Test exception when process_res is non-positive or not divisible by 14."""
        with pytest.raises(ValueError, match="process_res must be a positive multiple of 14"):
            DepthAnything3(process_res=invalid_res)

    def test_init_invalid_model_variant_raises(self):
        """Test exception when unsupported model_variant is provided."""
        with pytest.raises(ValueError, match="model_variant must be 'relative' or 'metric'"):
            DepthAnything3(model_variant="unsupported")

    @pytest.mark.parametrize("model_input, expected_variant, expected_files", [
        ("da3_base", "relative", ["da3_base.onnx"]),
        ("da3_small", "relative", ["da3_small.onnx"]),
        ("da3_large", "relative", ["da3_large.onnx"]),
        ("da3_giant", "relative", ["da3_giant.onnx"]),
        ("da3mono_large", "relative", ["da3mono_large.onnx"]),
        ("da3metric_large", "metric", ["da3metric_large.onnx"]),
        ("da3nested_small_large", "metric", ["da3_small.onnx", "da3metric_large.onnx"]),
        ("da3nested_base_large", "metric", ["da3_base.onnx", "da3metric_large.onnx"]),
        ("da3nested_large_large", "metric", ["da3_large.onnx", "da3metric_large.onnx"]),
        ("da3nested_giant_large", "metric", ["da3_giant.onnx", "da3metric_large.onnx"]),
    ])
    def test_init_resolves_correct_model_and_files(
        self,
        model_input: str,
        expected_variant: str,
        expected_files: list[str],
    ):
        """Test that adapter correctly infers variant and maps model names to ONNX files."""
        with patch("spatialhub.models.depth_anything_3.adapter.resolve_model_path") as mock_resolve, \
             patch("spatialhub.core.session.create_ort_session") as mock_session:

            mock_resolve.side_effect = lambda **kwargs: Path(f"/fake/cache/{kwargs['filename']}")
            mock_sess_inst = MagicMock()
            mock_sess_inst.get_providers.return_value = ["CPUExecutionProvider"]
            mock_session.return_value = mock_sess_inst

            adapter = DepthAnything3(
                model_name=model_input,
                process_res=504,
                process_res_method="upper_bound_resize",
            )

            assert adapter.model_variant == expected_variant
            assert adapter.process_res == 504
            assert adapter.process_res_method == "upper_bound_resize"
            assert len(adapter.runners) == len(expected_files)

            for expected_file in expected_files:
                mock_resolve.assert_any_call(
                    model_path=None,
                    repo_id="SpatialHub/depth-anything-3-onnx",
                    filename=expected_file,
                )

    def test_custom_process_res_and_method(self):
        """Test initializing adapter with custom process_res and process_res_method."""
        with patch("spatialhub.models.depth_anything_3.adapter.resolve_model_path") as mock_resolve, \
             patch("spatialhub.core.session.create_ort_session") as mock_session:

            mock_resolve.return_value = Path("/fake/cache/da3_base.onnx")
            mock_sess_inst = MagicMock()
            mock_sess_inst.get_providers.return_value = ["CPUExecutionProvider"]
            mock_session.return_value = mock_sess_inst

            adapter = DepthAnything3(
                model_name="da3_base",
                process_res=392,
                process_res_method="lower_bound_crop",
            )

            assert adapter.process_res == 392
            assert adapter.process_res_method == "lower_bound_crop"


class TestDepthAnything3Inference:
    """Test suite for DepthAnything3 forward inference and result structuring."""

    @patch("spatialhub.models.depth_anything_3.adapter.resolve_model_path")
    @patch("spatialhub.core.session.create_ort_session")
    def test_estimate_depth_single_image(self, mock_session, mock_resolve):
        """Test end-to-end forward call on dummy image array."""
        mock_resolve.return_value = Path("/fake/cache/da3_base.onnx")
        mock_session.return_value = _make_mock_da3_session(
            dummy_depth=np.ones((1, 1, 504, 504), dtype=np.float32),
            dummy_conf=np.ones((1, 1, 504, 504), dtype=np.float32),
            dummy_sky=np.zeros((1, 1, 504, 504), dtype=np.float32),
            dummy_ext=np.eye(4, dtype=np.float32).reshape(1, 1, 4, 4),
            dummy_int=np.eye(3, dtype=np.float32).reshape(1, 1, 3, 3),
        )

        adapter = DepthAnything3(model_name="da3_base")
        dummy_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        result = adapter.estimate_depth(images=[dummy_img])

        assert isinstance(result, DepthMap)
        assert result.depth is not None
        assert result.confidence is not None
        assert result.depth.shape == (1, 480, 640)
        assert result.confidence.shape == (1, 480, 640)
        assert result.depth_type == "relative"
        assert isinstance(result.intrinsics, CameraIntrinsics)
        assert isinstance(result.extrinsics, CameraExtrinsics)
        assert result.intrinsics.matrix.shape == (1, 3, 3)
        assert result.extrinsics.matrix.shape == (1, 4, 4)

    @patch("spatialhub.models.depth_anything_3.adapter.resolve_model_path")
    @patch("spatialhub.core.session.create_ort_session")
    def test_estimate_depth_single_array_and_user_intrinsics(self, mock_session, mock_resolve):
        """Test forward call with single array input, DeviceTensor input, and user intrinsics."""
        mock_resolve.return_value = Path("/fake/cache/da3_base.onnx")
        mock_session.return_value = _make_mock_da3_session(
            dummy_depth=np.ones((1, 1, 504, 504), dtype=np.float32),
            dummy_conf=np.ones((1, 1, 504, 504), dtype=np.float32),
            dummy_sky=np.zeros((1, 1, 504, 504), dtype=np.float32),
            dummy_ext=np.eye(4, dtype=np.float32).reshape(1, 1, 4, 4),
            dummy_int=np.eye(3, dtype=np.float32).reshape(1, 1, 3, 3),
        )

        adapter = DepthAnything3(model_name="da3_base")
        dummy_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        user_k = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)

        # Call with unwrapped single 3D image array and user intrinsics
        result = adapter.estimate_depth(images=DeviceTensor(dummy_img), intrinsics=user_k)

        assert isinstance(result, DepthMap)
        assert result.depth.shape == (1, 480, 640)
        assert result.confidence.shape == (1, 480, 640)
        assert np.allclose(result.intrinsics.matrix[0], user_k)

    @patch("spatialhub.models.depth_anything_3.adapter.resolve_model_path")
    @patch("spatialhub.core.session.create_ort_session")
    def test_estimate_depth_metric_scaling_applied(self, mock_session, mock_resolve):
        """Test that da3metric_large scales canonical depth by focal / 300 when intrinsics are provided."""
        mock_resolve.return_value = Path("/fake/cache/da3metric_large.onnx")
        mock_session.return_value = _make_mock_da3_session(
            dummy_depth=np.ones((1, 1, 504, 504), dtype=np.float32),
            dummy_conf=np.ones((1, 1, 504, 504), dtype=np.float32),
            dummy_sky=np.zeros((1, 1, 504, 504), dtype=np.float32),
            dummy_ext=np.eye(4, dtype=np.float32).reshape(1, 1, 4, 4),
            dummy_int=np.eye(3, dtype=np.float32).reshape(1, 1, 3, 3),
        )

        adapter = DepthAnything3(model_name="da3metric_large")
        dummy_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        # Focal length = 600.0, expected scale = 600.0 / 300.0 = 2.0
        user_k = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)

        result = adapter.estimate_depth(images=dummy_img, intrinsics=user_k)

        assert result.depth_type == "metric"
        assert np.allclose(result.depth, 2.0)

    @patch("spatialhub.models.depth_anything_3.adapter.resolve_model_path")
    @patch("spatialhub.core.session.create_ort_session")
    def test_estimate_depth_metric_scaling_missing_intrinsics_warns(self, mock_session, mock_resolve):
        """Test that da3metric_large logs warning and leaves depth unscaled when intrinsics are missing."""
        mock_resolve.return_value = Path("/fake/cache/da3metric_large.onnx")
        mock_session.return_value = _make_mock_da3_session(
            dummy_depth=np.ones((1, 1, 504, 504), dtype=np.float32),
            dummy_conf=np.ones((1, 1, 504, 504), dtype=np.float32),
            dummy_sky=np.zeros((1, 1, 504, 504), dtype=np.float32),
            dummy_ext=np.full((1, 1, 4, 4), -1.0, dtype=np.float32),
            dummy_int=np.full((1, 1, 3, 3), -1.0, dtype=np.float32),
        )

        adapter = DepthAnything3(model_name="da3metric_large")
        dummy_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        result = adapter.estimate_depth(images=dummy_img)

        assert result.depth_type == "metric"
        assert np.allclose(result.depth, 1.0)

    def test_context_manager_and_close(self):
        """Test context manager lifecycle and close method releasing runner resources."""
        adapter = DepthAnything3Adapter.__new__(DepthAnything3Adapter)
        mock_runner = MagicMock()
        adapter.runners = [mock_runner]

        with adapter as ctx:
            assert len(ctx.runners) == 1

        mock_runner.close.assert_called_once()
        assert len(adapter.runners) == 0

    @patch("spatialhub.models.depth_anything_3.adapter.resolve_model_path")
    @patch("spatialhub.core.session.create_ort_session")
    def test_estimate_depth_preserves_device_tensor_when_no_cpu_postprocess(self, mock_session, mock_resolve):
        """When input matches model output size and no sky/metric scaling runs, depth stays DeviceTensor."""
        mock_resolve.return_value = Path("/fake/cache/da3_base.onnx")
        mock_session.return_value = _make_mock_da3_session(
            dummy_depth=np.ones((1, 1, 504, 504), dtype=np.float32),
            dummy_conf=np.ones((1, 1, 504, 504), dtype=np.float32),
            dummy_sky=np.zeros((1, 1, 504, 504), dtype=np.float32),
            dummy_ext=np.eye(4, dtype=np.float32).reshape(1, 1, 4, 4),
            dummy_int=np.eye(3, dtype=np.float32).reshape(1, 1, 3, 3),
        )

        adapter = DepthAnything3(model_name="da3_base", process_res=504)
        aligned_img = np.zeros((504, 504, 3), dtype=np.uint8)
        result = adapter.estimate_depth(images=aligned_img)

        assert isinstance(result.depth, DeviceTensor)
        assert isinstance(result.confidence, DeviceTensor)
        assert result.depth.shape == (1, 504, 504)
        assert result.confidence.shape == (1, 504, 504)

    def test_estimate_depth_closed_session_raises(self):
        """Test exception when attempting inference after closing runner resources."""
        adapter = DepthAnything3Adapter.__new__(DepthAnything3Adapter)
        adapter.runners = []
        with pytest.raises(RuntimeError, match="Inference session has been closed"):
            adapter.estimate_depth(images=[np.zeros((480, 640, 3), dtype=np.uint8)])

    def test_estimate_depth_contract_polymorphism(self):
        """Test contract conformance returning standard DepthMap dataclass."""
        with patch.object(DepthAnything3Adapter, "__init__", return_value=None):
            adapter = DepthAnything3Adapter()
            adapter.runners = [MagicMock()]
            adapter.model_variant = "relative"
            adapter._preprocess = MagicMock(return_value={})
            adapter._run_inference = MagicMock(return_value={})
            adapter._extract_outputs = MagicMock(return_value=(np.ones((1, 100, 100), dtype=np.float32), None, None, None, None))
            adapter._postprocess = MagicMock(return_value=(np.ones((1, 100, 100), dtype=np.float32), None, None, None))

            img_arr = np.zeros((100, 100, 3), dtype=np.uint8)
            res = adapter.estimate_depth(img_arr)

            assert isinstance(res, DepthMap)
            assert isinstance(res.depth, np.ndarray)
            assert res.depth.shape == (1, 100, 100)

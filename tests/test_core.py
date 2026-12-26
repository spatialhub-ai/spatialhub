"""Comprehensive unit tests for spatialhub.core.loader and spatialhub.core.session."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import onnxruntime as ort
import pytest

from spatialhub.core.cuda_gl import CudaGLTensor
from spatialhub.core.graph import GraphBuilder, GraphTensor, export_onnx
from spatialhub.core.loader import resolve_execution_providers, resolve_model_path
from spatialhub.core.session import Session, TensorSpec, create_ort_session
from spatialhub.core.tensor import DeviceTensor


class TestResolveModelPath:
    """Test suite covering local resolution, HF hub downloads, sidecars, and fallbacks."""

    def test_resolve_existing_local_path_obj(self, tmp_path: Path):
        fake_onnx = tmp_path / "model.onnx"
        fake_onnx.write_bytes(b"dummy onnx content")

        resolved = resolve_model_path(model_path=fake_onnx)
        assert resolved == fake_onnx
        assert resolved.exists()

    def test_resolve_existing_local_str_path(self, tmp_path: Path):
        fake_onnx = tmp_path / "model.onnx"
        fake_onnx.write_bytes(b"dummy onnx content")

        resolved = resolve_model_path(model_path=str(fake_onnx))
        assert resolved == fake_onnx
        assert isinstance(resolved, Path)

    def test_resolve_missing_local_and_no_hf_raises(self):
        with pytest.raises(FileNotFoundError, match="Model file not found locally"):
            resolve_model_path(model_path="non_existent_file.onnx")

    def test_resolve_none_local_and_no_hf_raises(self):
        with pytest.raises(FileNotFoundError, match="Model file not found locally"):
            resolve_model_path(model_path=None)

    @pytest.mark.parametrize(
        ("repo_id", "filename"),
        [
            (None, "model.onnx"),
            ("spatialhub/weights", None),
            ("", "model.onnx"),
            ("spatialhub/weights", ""),
        ],
    )
    def test_resolve_incomplete_hf_coordinates_raises(self, repo_id: str | None, filename: str | None):
        with pytest.raises(FileNotFoundError, match="repository parameters were not provided"):
            resolve_model_path(model_path=None, repo_id=repo_id, filename=filename)

    def test_resolve_hf_download_success(self, tmp_path: Path):
        expected_path = tmp_path / "downloaded_model.onnx"
        expected_path.write_bytes(b"downloaded bytes")

        with patch("spatialhub.core.loader.hf_hub_download", return_value=str(expected_path)) as mock_download:
            resolved = resolve_model_path(
                model_path=None,
                repo_id="spatialhub/demo-model",
                filename="demo.onnx",
            )
            assert resolved == expected_path
            mock_download.assert_called_once_with(repo_id="spatialhub/demo-model", filename="demo.onnx")

    def test_resolve_missing_local_falls_back_to_hf_download(self, tmp_path: Path, caplog: pytest.LogCaptureFixture):
        expected_path = tmp_path / "downloaded_model.onnx"
        expected_path.write_bytes(b"downloaded bytes")

        with caplog.at_level(logging.INFO), patch(
            "spatialhub.core.loader.hf_hub_download", return_value=str(expected_path)
        ) as mock_download:
            resolved = resolve_model_path(
                model_path="non_existent_path.onnx",
                repo_id="spatialhub/demo-model",
                filename="demo.onnx",
            )
            assert resolved == expected_path
            mock_download.assert_called_once_with(repo_id="spatialhub/demo-model", filename="demo.onnx")
            assert "Provided model_path 'non_existent_path.onnx' not found locally" in caplog.text

    def test_resolve_hf_download_with_external_data_success(self, tmp_path: Path):
        model_file = tmp_path / "model.onnx"
        model_file.write_bytes(b"model data")
        sidecar_file = tmp_path / "model.onnx.data"
        sidecar_file.write_bytes(b"sidecar weights data")

        def side_effect(repo_id: str, filename: str):
            if filename == "model.onnx":
                return str(model_file)
            elif filename == "model.onnx.data":
                return str(sidecar_file)
            raise ValueError(f"Unknown filename: {filename}")

        with patch(
            "spatialhub.core.loader._get_external_data_filenames", return_value=["model.onnx.data"]
        ), patch("spatialhub.core.loader.hf_hub_download", side_effect=side_effect) as mock_download:
            resolved = resolve_model_path(
                repo_id="spatialhub/large-model",
                filename="model.onnx",
            )
            assert resolved == model_file
            assert mock_download.call_count == 2
            mock_download.assert_any_call(repo_id="spatialhub/large-model", filename="model.onnx")
            mock_download.assert_any_call(repo_id="spatialhub/large-model", filename="model.onnx.data")

    def test_resolve_hf_download_self_contained_model_no_extra_calls(self, tmp_path: Path):
        model_file = tmp_path / "model.onnx"
        model_file.write_bytes(b"model data")

        with patch(
            "spatialhub.core.loader._get_external_data_filenames", return_value=[]
        ), patch("spatialhub.core.loader.hf_hub_download", return_value=str(model_file)) as mock_download:
            resolved = resolve_model_path(
                repo_id="spatialhub/self-contained-model",
                filename="model.onnx",
            )
            assert resolved == model_file
            mock_download.assert_called_once_with(repo_id="spatialhub/self-contained-model", filename="model.onnx")

    def test_resolve_hf_download_failure_raises_runtime_error(self):
        with patch("spatialhub.core.loader.hf_hub_download", side_effect=ConnectionError("Network unreachable")):
            with pytest.raises(RuntimeError, match="Failed to download 'fail.onnx' from repository 'broken/repo'"):
                resolve_model_path(repo_id="broken/repo", filename="fail.onnx")


class TestCreateOrtSession:
    """Test suite covering ONNX runtime session initialization, provider normalization, and fallback logging."""

    def test_create_ort_session_missing_file_raises(self):
        with pytest.raises(FileNotFoundError, match="Cannot initialize session. File does not exist"):
            create_ort_session(model_path="non_existent_model.onnx")

    def test_create_ort_session_default_provider(self, tmp_path: Path):
        fake_model = tmp_path / "test.onnx"
        fake_model.write_bytes(b"dummy")

        mock_session = MagicMock(spec=ort.InferenceSession)
        mock_session.get_providers.return_value = ["CPUExecutionProvider"]

        with patch("onnxruntime.InferenceSession", return_value=mock_session) as mock_ort:
            session = create_ort_session(fake_model)
            assert session is mock_session
            mock_ort.assert_called_once()
            _, kwargs = mock_ort.call_args
            assert kwargs["providers"] == ["CPUExecutionProvider"]
            assert isinstance(kwargs["sess_options"], ort.SessionOptions)

    def test_create_ort_session_single_str_provider_normalized(self, tmp_path: Path):
        fake_model = tmp_path / "test.onnx"
        fake_model.write_bytes(b"dummy")

        mock_session = MagicMock(spec=ort.InferenceSession)
        mock_session.get_providers.return_value = ["CPUExecutionProvider"]

        with patch("onnxruntime.InferenceSession", return_value=mock_session) as mock_ort:
            create_ort_session(fake_model, providers="CPUExecutionProvider")
            _, kwargs = mock_ort.call_args
            assert kwargs["providers"] == ["CPUExecutionProvider"]

    def test_create_ort_session_list_providers(self, tmp_path: Path):
        fake_model = tmp_path / "test.onnx"
        fake_model.write_bytes(b"dummy")

        mock_session = MagicMock(spec=ort.InferenceSession)
        mock_session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        with patch("onnxruntime.InferenceSession", return_value=mock_session) as mock_ort:
            create_ort_session(fake_model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            _, kwargs = mock_ort.call_args
            assert kwargs["providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def test_create_ort_session_with_log_severity_level(self, tmp_path: Path):
        fake_model = tmp_path / "test.onnx"
        fake_model.write_bytes(b"dummy")

        mock_session = MagicMock(spec=ort.InferenceSession)
        mock_session.get_providers.return_value = ["CPUExecutionProvider"]

        with patch("onnxruntime.InferenceSession", return_value=mock_session) as mock_ort:
            create_ort_session(fake_model, log_severity_level=3)
            _, kwargs = mock_ort.call_args
            assert kwargs["sess_options"].log_severity_level == 3

    def test_create_ort_session_custom_session_options(self, tmp_path: Path):
        fake_model = tmp_path / "test.onnx"
        fake_model.write_bytes(b"dummy")

        custom_options = ort.SessionOptions()
        custom_options.intra_op_num_threads = 4

        mock_session = MagicMock(spec=ort.InferenceSession)
        mock_session.get_providers.return_value = ["CPUExecutionProvider"]

        with patch("onnxruntime.InferenceSession", return_value=mock_session) as mock_ort:
            create_ort_session(fake_model, session_options=custom_options)
            _, kwargs = mock_ort.call_args
            assert kwargs["sess_options"] is custom_options
            assert kwargs["sess_options"].intra_op_num_threads == 4

    def test_create_ort_session_provider_fallback_warning(self, tmp_path: Path, caplog: pytest.LogCaptureFixture):
        fake_model = tmp_path / "test.onnx"
        fake_model.write_bytes(b"dummy")

        # Requested CUDA, but session fell back to CPU
        mock_session = MagicMock(spec=ort.InferenceSession)
        mock_session.get_providers.return_value = ["CPUExecutionProvider"]

        with caplog.at_level(logging.WARNING), patch("onnxruntime.InferenceSession", return_value=mock_session):
            create_ort_session(fake_model, providers="CUDAExecutionProvider")
            assert "Requested providers ['CUDAExecutionProvider'], but session initialized on 'CPUExecutionProvider'" in caplog.text

    def test_create_ort_session_matching_provider_debug(self, tmp_path: Path, caplog: pytest.LogCaptureFixture):
        fake_model = tmp_path / "test.onnx"
        fake_model.write_bytes(b"dummy")

        # Requested CUDA and got CUDA
        mock_session = MagicMock(spec=ort.InferenceSession)
        mock_session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        with caplog.at_level(logging.DEBUG), patch("onnxruntime.InferenceSession", return_value=mock_session):
            create_ort_session(fake_model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            assert "Session initialized on provider: CUDAExecutionProvider" in caplog.text

    def test_create_ort_session_accepts_serialized_bytes_and_rejects_bad_type(self):
        mock_session = MagicMock(spec=ort.InferenceSession)
        mock_session.get_providers.return_value = ["CPUExecutionProvider"]

        with patch("onnxruntime.InferenceSession", return_value=mock_session) as mock_ort:
            session = create_ort_session(b"serialized-onnx-proto", providers=["CPUExecutionProvider"])
            assert session is mock_session
            assert mock_ort.call_args.args[0] == b"serialized-onnx-proto"

        with pytest.raises(TypeError, match="Expected model_path to be str, Path, or bytes"):
            create_ort_session(12345)  # type: ignore[arg-type]


class TestLazyModuleImports:
    """Test PEP 562 dynamic lazy loading of models and utilities."""

    def test_lazy_load_known_models(self):
        import spatialhub
        from spatialhub.models.efficient_loftr.adapter import EfficientLoFTRAdapter

        assert spatialhub.EfficientLoFTR is EfficientLoFTRAdapter
        assert "EfficientLoFTR" in dir(spatialhub)

    def test_lazy_load_invalid_attribute_raises(self):
        import spatialhub

        with pytest.raises(AttributeError, match="has no attribute 'NonExistentModel'"):
            _ = spatialhub.NonExistentModel

    def test_lazy_load_models_package(self):
        import spatialhub.models as models
        from spatialhub.models.dinov2.adapter import DINOv2Adapter

        assert models.DINOv2 is DINOv2Adapter
        assert "DINOv2" in dir(models)

    def test_lazy_load_utils_package(self):
        import spatialhub.utils as utils

        assert hasattr(utils, "load_image")
        assert "AtlasRenderer" in dir(utils)


class TestResolveExecutionProviders:
    """Test suite covering hardware target resolution and provider list normalization."""

    def test_resolve_cpu_target(self):
        provs = resolve_execution_providers(providers="cpu")
        assert provs == ["CPUExecutionProvider"]

    def test_resolve_cuda_target(self):
        with patch("onnxruntime.get_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]):
            provs = resolve_execution_providers(providers="cuda")
            assert provs == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    @pytest.mark.parametrize(
        ("shorthand", "expected_ep"),
        [
            ("dml", "DmlExecutionProvider"),
            ("directml", "DmlExecutionProvider"),
            ("rocm", "ROCMExecutionProvider"),
            ("coreml", "CoreMLExecutionProvider"),
            ("openvino", "OpenVINOExecutionProvider"),
        ],
    )
    def test_resolve_vendor_shorthands(self, shorthand: str, expected_ep: str):
        with patch("onnxruntime.get_available_providers", return_value=[expected_ep, "CPUExecutionProvider"]):
            assert resolve_execution_providers(providers=shorthand) == [expected_ep, "CPUExecutionProvider"]

        with patch("onnxruntime.get_available_providers", return_value=["CPUExecutionProvider"]):
            with pytest.raises(RuntimeError, match=expected_ep):
                resolve_execution_providers(providers=shorthand)

    def test_resolve_none_with_and_without_accelerators(self):
        with patch("onnxruntime.get_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]):
            assert resolve_execution_providers(providers=None) == ["CUDAExecutionProvider", "CPUExecutionProvider"]
        with patch("onnxruntime.get_available_providers", return_value=["CPUExecutionProvider"]):
            assert resolve_execution_providers(providers=None) == ["CPUExecutionProvider"]

    def test_resolve_gpu_target(self):
        with patch("onnxruntime.get_available_providers", return_value=["DmlExecutionProvider", "CPUExecutionProvider"]):
            assert resolve_execution_providers(providers="gpu") == ["DmlExecutionProvider", "CPUExecutionProvider"]
        with patch("onnxruntime.get_available_providers", return_value=["CPUExecutionProvider"]):
            with pytest.raises(RuntimeError, match="no accelerated execution providers"):
                resolve_execution_providers(providers="gpu")

    def test_resolve_cuda_missing_raises_runtime_error(self):
        with patch("onnxruntime.get_available_providers", return_value=["CPUExecutionProvider"]):
            with pytest.raises(RuntimeError, match="CUDAExecutionProvider' is not available"):
                resolve_execution_providers(providers="cuda")

    def test_resolve_explicit_providers_override(self):
        explicit = ["CPUExecutionProvider"]
        provs = resolve_execution_providers(providers=explicit)
        assert provs == ["CPUExecutionProvider"]

    @pytest.mark.parametrize("bad_target", ["invalid_provider", "auto", "default"])
    def test_resolve_invalid_provider_string_raises(self, bad_target: str):
        with pytest.raises(ValueError, match=f"Unrecognized execution provider '{bad_target}'"):
            resolve_execution_providers(providers=bad_target)

    def test_resolve_known_ort_provider_name_case_insensitive(self):
        assert resolve_execution_providers(providers="cpuexecutionprovider") == ["CPUExecutionProvider"]
        assert resolve_execution_providers(providers="dmlexecutionprovider") == ["DmlExecutionProvider"]

    def test_resolve_multi_accelerated_providers_priority(self):
        mock_avail = [
            "OpenVINOExecutionProvider",
            "DmlExecutionProvider",
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
        with patch("onnxruntime.get_available_providers", return_value=mock_avail):
            providers = resolve_execution_providers(providers=None)
            assert providers == [
                "CUDAExecutionProvider",
                "DmlExecutionProvider",
                "OpenVINOExecutionProvider",
                "TensorrtExecutionProvider",
                "CPUExecutionProvider",
            ]

    def test_resolve_tensorrt_shorthand(self):
        mock_avail = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        with patch("onnxruntime.get_available_providers", return_value=mock_avail):
            assert resolve_execution_providers(providers="tensorrt") == [
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
            assert resolve_execution_providers(providers="trt") == [
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
        with patch("onnxruntime.get_available_providers", return_value=["CPUExecutionProvider"]):
            with pytest.raises(RuntimeError, match="TensorrtExecutionProvider"):
                resolve_execution_providers(providers="tensorrt")

    def test_resolve_explicit_custom_vendor_providers(self):
        rocm_chain = ["ROCMExecutionProvider", "CPUExecutionProvider"]
        providers = resolve_execution_providers(providers=rocm_chain)
        assert providers == rocm_chain

    def test_resolve_tuple_provider(self):
        spec = ("CUDAExecutionProvider", {"device_id": 1})
        assert resolve_execution_providers(providers=spec) == [spec]

    def test_resolve_tensorrt_engine_cache_options(self, tmp_path):
        cache_dir = tmp_path / "trt_cache"
        mock_avail = ["CUDAExecutionProvider", "TensorrtExecutionProvider", "CPUExecutionProvider"]
        with patch("onnxruntime.get_available_providers", return_value=mock_avail):
            providers = resolve_execution_providers(
                providers="tensorrt",
                trt_cache_dir=cache_dir,
                trt_fp16=False,
            )
        assert cache_dir.is_dir()
        assert providers == [
            (
                "TensorrtExecutionProvider",
                {
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": str(cache_dir),
                    "trt_fp16_enable": False,
                },
            ),
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]


def _create_mock_session(input_names: list[str], output_names: list[str], run_side_effect) -> MagicMock:
    session = MagicMock()
    session.get_providers.return_value = ["CPUExecutionProvider"]
    inputs = []
    for name in input_names:
        inp = MagicMock()
        inp.name = name
        inputs.append(inp)
    session.get_inputs.return_value = inputs

    outputs = []
    for name in output_names:
        out = MagicMock()
        out.name = name
        outputs.append(out)
    session.get_outputs.return_value = outputs

    session.run.side_effect = run_side_effect

    mock_binding = MagicMock()
    bound_inputs = {}

    def bind_cpu_input(name, arr):
        bound_inputs[name] = arr

    def bind_ortvalue_input(name, val):
        bound_inputs[name] = val

    mock_binding.bind_cpu_input.side_effect = bind_cpu_input
    mock_binding.bind_ortvalue_input.side_effect = bind_ortvalue_input

    def run_with_iobinding(binding):
        import numpy as np

        results = run_side_effect(output_names, bound_inputs)
        out_mocks = []
        for res in results:
            if isinstance(res, ort.OrtValue):
                out_mocks.append(res)
            else:
                out_mocks.append(ort.OrtValue.ortvalue_from_numpy(np.asarray(res), "cpu", 0))
        mock_binding.get_outputs.return_value = out_mocks

    session.io_binding.return_value = mock_binding
    session.run_with_iobinding.side_effect = run_with_iobinding
    return session


class TestSessionMockOrt:
    """Tests Session execution, host fast path, validation, and output caching."""

    @pytest.mark.parametrize(
        ("provider", "expected_device"),
        [
            ("CPUExecutionProvider", "cpu"),
            ("CoreMLExecutionProvider", "cpu"),
            ("OpenVINOExecutionProvider", "cpu"),
            ("CUDAExecutionProvider", "cuda"),
            ("TensorrtExecutionProvider", "cuda"),
            ("DmlExecutionProvider", "dml"),
            ("ROCMExecutionProvider", "rocm"),
            ("MIGraphXExecutionProvider", "rocm"),
            ("CANNExecutionProvider", "cann"),
        ],
    )
    def test_provider_to_device_mapping(self, provider: str, expected_device: str):
        mock_sess = _create_mock_session(["in_a"], ["out_a"], lambda outs, feed: [np.zeros(1)])
        mock_sess.get_providers.return_value = [provider, "CPUExecutionProvider"]
        mock_sess.get_provider_options.return_value = {}
        runner = Session(mock_sess)
        assert isinstance(runner, Session)
        assert runner.device == expected_device
        assert runner.device_id == 0

    def test_device_id_resolution_from_active_provider(self):
        mock_sess = _create_mock_session(["in_a"], ["out_a"], lambda outs, feed: [np.zeros(1)])
        mock_sess.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        mock_sess.get_provider_options.return_value = {"CUDAExecutionProvider": {"device_id": "3"}}
        runner = Session(mock_sess)
        assert runner.device == "cuda"
        assert runner.device_id == 3

    def test_cpu_and_host_bound_fast_path_skips_iobinding(self):
        captured: dict[str, np.ndarray] = {}

        def mock_run(out_names, feed):
            captured["in_a"] = feed["in_a"]
            return [feed["in_a"] + feed["in_b"]]

        for provider in ("CPUExecutionProvider", "CoreMLExecutionProvider", "OpenVINOExecutionProvider"):
            mock_sess = _create_mock_session(["in_a", "in_b"], ["out_sum"], mock_run)
            mock_sess.get_providers.return_value = [provider, "CPUExecutionProvider"]
            runner = Session(mock_sess)

            non_contig = np.arange(8, dtype=np.float32).reshape(2, 4)[:, ::2]
            assert not non_contig.flags["C_CONTIGUOUS"]
            res = runner.run({"in_a": non_contig, "in_b": np.ones((2, 2), dtype=np.float32)})

            assert mock_sess.run.call_count == 1
            assert mock_sess.run_with_iobinding.call_count == 0
            assert captured["in_a"].flags["C_CONTIGUOUS"]
            assert isinstance(res["out_sum"], DeviceTensor)
            np.testing.assert_array_equal(res["out_sum"].numpy(), non_contig + 1.0)

    def test_invalid_feed_out_and_device_validation(self):
        mock_sess = _create_mock_session(["in_a"], ["out_a"], lambda outs, feed: [np.zeros(1, dtype=np.float32)])
        runner = Session(mock_sess)

        for bad_dev in ("tpu", "metal", "directml", ""):
            with pytest.raises(ValueError, match=f"Invalid device '{bad_dev}'"):
                runner.run({"in_a": np.zeros(1)}, output_device=bad_dev)

        with pytest.raises(TypeError, match="feed_dict must be a mapping"):
            runner.run(["not", "a", "dict"])  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="Unknown input name 'bad_in'"):
            runner.run({"bad_in": np.zeros(1)})

        for bad_in in ("invalid_string_input", 12345678, True):
            with pytest.raises(TypeError, match="Expected DeviceTensor, np.ndarray, or ort.OrtValue"):
                runner.run({"in_a": bad_in})

        with pytest.raises(TypeError, match="out must be a mapping"):
            runner.run({"in_a": np.zeros(1)}, out=[np.zeros(1)])  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="Unknown output name 'bad_out'"):
            runner.run({"in_a": np.zeros(1)}, out={"bad_out": DeviceTensor(np.zeros(1))})

        ov_out = ort.OrtValue.ortvalue_from_numpy(np.zeros((1,), dtype=np.float32), "cpu", 0)
        for bad_buf in (12345678, "invalid_buffer_type", False, ov_out):
            with pytest.raises(TypeError, match="Invalid output buffer type"):
                runner.run({"in_a": np.zeros(1)}, out={"out_a": bad_buf})  # type: ignore[dict-item]

    def test_sync_flag_invokes_synchronize_outputs_on_iobinding(self):
        mock_sess = _create_mock_session(["in_a"], ["out_a"], lambda outs, feed: [np.zeros(1, dtype=np.float32)])
        mock_sess.get_providers.return_value = ["CUDAExecutionProvider"]
        runner = Session(mock_sess)

        runner.run({"in_a": np.zeros(1, dtype=np.float32)}, output_device="cpu", sync=True)
        runner.io_binding.synchronize_outputs.assert_called_once()

    def test_device_tensor_input_and_output_bindings(self):
        mock_sess = _create_mock_session(["in_a"], ["out_a"], lambda outs, feed: [np.zeros((1, 4), dtype=np.float32)])
        mock_sess.get_providers.return_value = ["CUDAExecutionProvider"]
        runner = Session(mock_sess)

        # CPU DeviceTensor binds via bind_cpu_input and wraps OrtValue output
        cpu_dt = DeviceTensor(np.array([[1.0, 2.0, 3.0]], dtype=np.float32))
        runner.run({"in_a": cpu_dt}, output_device="cpu")
        assert runner.io_binding.bind_cpu_input.call_count == 1
        assert runner._pinned_inputs["in_a"][0] is cpu_dt

        # OrtValue-backed DeviceTensor binds via bind_ortvalue_input
        ov = ort.OrtValue.ortvalue_from_numpy(np.array([[4.0, 5.0, 6.0]], dtype=np.float32), "cpu", 0)
        ov_dt = DeviceTensor(ov)
        runner.run({"in_a": ov_dt}, output_device="cpu")
        runner.io_binding.bind_ortvalue_input.assert_called_once_with("in_a", ov)
        assert runner._pinned_inputs["in_a"] is ov_dt

        # sliced CUDA DeviceTensor binds directly by linear byte offset
        mock_cuda_ov = MagicMock(spec=ort.OrtValue)
        mock_cuda_ov.is_tensor.return_value = True
        mock_cuda_ov.data_type.return_value = "tensor(float)"
        mock_cuda_ov.device_name.return_value = "cuda"
        mock_cuda_ov.shape.return_value = [2, 3]
        mock_cuda_ov.data_ptr.return_value = 0x2000
        cuda_slice = DeviceTensor(mock_cuda_ov, device_id=1)[1:2]
        cuda_ptr_out = CudaGLTensor(0x4000, shape=(1, 4), dtype=np.float32, device_id=1)

        out = runner.run({"in_a": cuda_slice}, out={"out_a": cuda_ptr_out})
        assert out["out_a"] is cuda_ptr_out
        runner.io_binding.bind_input.assert_called_once_with(
            name="in_a",
            device_type="cuda",
            device_id=1,
            element_type=np.float32,
            shape=[1, 3],
            buffer_ptr=0x2000 + 3 * 4,
        )
        runner.io_binding.bind_output.assert_called_with(
            name="out_a",
            device_type="cuda",
            device_id=1,
            element_type=np.float32,
            shape=[1, 4],
            buffer_ptr=0x4000,
        )

        # sliced DirectML DeviceTensor falls back to CPU binding instead of pointer arithmetic
        mock_dml_ov = MagicMock(spec=ort.OrtValue)
        mock_dml_ov.is_tensor.return_value = True
        mock_dml_ov.data_type.return_value = "tensor(float)"
        mock_dml_ov.device_name.return_value = "dml"
        mock_dml_ov.shape.return_value = [2, 3]
        mock_dml_ov.data_ptr.return_value = 0x9000
        mock_dml_ov.numpy.return_value = np.arange(6, dtype=np.float32).reshape(2, 3)
        dml_slice = DeviceTensor(mock_dml_ov, device_id=0)[1:2]
        runner.run({"in_a": dml_slice}, out={"out_a": cuda_ptr_out})
        assert runner.io_binding.bind_cpu_input.call_count == 2
        assert runner.io_binding.bind_input.call_count == 1  # no second raw pointer bind for dml

        # raw host NumPy DeviceTensor (no OrtValue) cannot be an output destination
        raw_cpu_dt = DeviceTensor(np.zeros((1, 4), dtype=np.float32))
        with pytest.raises(TypeError, match="Unsupported output buffer backing"):
            runner.run({"in_a": cpu_dt}, out={"out_a": raw_cpu_dt})
        assert runner._last_output_key is None
        assert runner._pinned_outputs == {}

        # failed ORT bind does not cache output key or leak references
        ov_out = ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 4), dtype=np.float32), "cpu", 0)
        ov_out_dt = DeviceTensor(ov_out)
        runner.io_binding.bind_ortvalue_output.side_effect = RuntimeError("ort output fail")
        with pytest.raises(RuntimeError, match="ort output fail"):
            runner.run({"in_a": cpu_dt}, out={"out_a": ov_out_dt})
        assert runner._last_output_key is None
        assert runner._pinned_outputs == {}

    def test_output_binding_reuse_and_invalidation(self):
        mock_sess = _create_mock_session(["in_a"], ["out_a"], lambda outs, feed: [feed["in_a"] + 1.0])
        mock_sess.get_providers.return_value = ["CUDAExecutionProvider"]
        wrapped = Session(mock_sess)

        arr1 = np.array([[1.0, 2.0]], dtype=np.float32)
        arr2 = np.array([[3.0, 4.0]], dtype=np.float32)

        wrapped.run({"in_a": arr1}, output_device="cpu")
        assert wrapped.io_binding.clear_binding_outputs.call_count == 1
        assert wrapped.io_binding.bind_output.call_count == 1

        # matching input signature reuses bound outputs
        wrapped.run({"in_a": arr2}, output_device="cpu")
        assert wrapped.io_binding.clear_binding_outputs.call_count == 1
        assert wrapped.io_binding.bind_output.call_count == 1

        # changed input shape invalidates and rebinds outputs
        arr3 = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        wrapped.run({"in_a": arr3}, output_device="cpu")
        assert wrapped.io_binding.clear_binding_outputs.call_count == 2
        assert wrapped.io_binding.bind_output.call_count == 2

        # explicit reuse_output_bindings=False forces rebinding even on identical signature
        wrapped.run({"in_a": arr3}, output_device="cpu", reuse_output_bindings=False)
        assert wrapped.io_binding.clear_binding_outputs.call_count == 3
        assert wrapped.io_binding.bind_output.call_count == 3

        # changed output_device invalidates bound outputs
        wrapped.run({"in_a": arr3}, output_device="cuda")
        assert wrapped.io_binding.clear_binding_outputs.call_count == 4
        assert wrapped.io_binding.bind_output.call_count == 4

        # reusing identical pre-allocated out= buffer skips rebinding on repeat calls
        out_buf_a = CudaGLTensor(0x8000, shape=(1, 3), dtype=np.float32, device_id=0)
        wrapped.run({"in_a": arr3}, out={"out_a": out_buf_a})
        assert wrapped.io_binding.clear_binding_outputs.call_count == 5
        assert wrapped.io_binding.bind_output.call_count == 5

        wrapped.run({"in_a": arr3}, out={"out_a": out_buf_a})
        assert wrapped.io_binding.clear_binding_outputs.call_count == 5
        assert wrapped.io_binding.bind_output.call_count == 5

        # switching out= buffer or reverting to out=None rebinds cleanly
        out_buf_b = CudaGLTensor(0x9000, shape=(1, 3), dtype=np.float32, device_id=0)
        wrapped.run({"in_a": arr3}, out={"out_a": out_buf_b})
        assert wrapped.io_binding.clear_binding_outputs.call_count == 6
        assert wrapped.io_binding.bind_output.call_count == 6

        wrapped.run({"in_a": arr3})
        assert wrapped.io_binding.clear_binding_outputs.call_count == 7
        assert wrapped.io_binding.bind_output.call_count == 7

    def test_run_wraps_ort_value_as_device_tensor(self):
        def mock_run(out_names, feed):
            return [ort.OrtValue.ortvalue_from_numpy(feed["in_a"] * 3.0, "cpu", 0)]

        mock_sess = _create_mock_session(["in_a"], ["out_a"], mock_run)
        mock_sess.get_providers.return_value = ["CUDAExecutionProvider"]
        wrapped = Session(mock_sess)

        inp = DeviceTensor(np.array([2.0, 5.0], dtype=np.float32))
        out = wrapped.run({"in_a": inp}, output_device="cpu")

        assert isinstance(out["out_a"], DeviceTensor)
        assert out["out_a"].device == "cpu"
        assert out["out_a"].device_id == 0
        assert out["out_a"].ort_value is not None
        np.testing.assert_array_equal(out["out_a"].numpy(), np.array([6.0, 15.0], dtype=np.float32))

    def test_output_uses_per_output_device_id(self):
        def mock_run(out_names, feed):
            return [ort.OrtValue.ortvalue_from_numpy(np.array([1.0], dtype=np.float32), "cpu", 0)]

        mock_sess = _create_mock_session(["in_a"], ["out_a"], mock_run)
        mock_sess.get_providers.return_value = ["CUDAExecutionProvider"]
        mock_sess.get_provider_options.return_value = {"CUDAExecutionProvider": {"device_id": "1"}}
        wrapped = Session(mock_sess)

        # CUDA:1 session returning CPU output must tag device_id == 0 on CPU DeviceTensor
        out = wrapped.run({"in_a": np.array([1.0], dtype=np.float32)}, output_device="cpu")
        assert out["out_a"].device == "cpu"
        assert out["out_a"].device_id == 0

    def test_inference_from_path_bytes_and_session_validation(self):
        fake_path = Path("/fake/model.onnx")
        mock_sess = _create_mock_session(["in_a"], ["out_a"], lambda outs, feed: [])
        with patch("spatialhub.core.loader.resolve_execution_providers", return_value=["CPUExecutionProvider"]) as mock_provs, \
             patch("spatialhub.core.session.create_ort_session", return_value=mock_sess) as mock_create:
            runner = Session(fake_path, providers="cpu", log_severity_level=3)

        mock_provs.assert_called_once_with(providers="cpu")
        mock_create.assert_called_once_with(
            model_path=fake_path,
            providers=["CPUExecutionProvider"],
            session_options=None,
            log_severity_level=3,
        )
        assert runner.session is mock_sess
        assert runner.input_names == ["in_a"]
        assert runner.output_names == ["out_a"]

        with patch("spatialhub.core.loader.resolve_execution_providers", return_value=["CPUExecutionProvider"]) as mock_provs, \
             patch("spatialhub.core.session.create_ort_session", return_value=mock_sess) as mock_create:
            runner_bytes = Session(b"onnx-bytes", providers="cpu", log_severity_level=2)
            assert runner_bytes.session is mock_sess
            mock_provs.assert_called_once_with(providers="cpu")
            mock_create.assert_called_once_with(
                model_path=b"onnx-bytes",
                providers=["CPUExecutionProvider"],
                session_options=None,
                log_severity_level=2,
            )

        with pytest.raises(ValueError, match="cannot be specified when wrapping an existing InferenceSession"):
            Session(mock_sess, providers="cpu")

        for bad_source in (12345, None, ["invalid"]):
            with pytest.raises(TypeError, match="Expected model path, bytes, or ort.InferenceSession"):
                Session(bad_source)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="Expected serialized model bytes"):
            export_onnx("not-bytes", Path("unused.onnx"))  # type: ignore[arg-type]

    def test_specs_and_lifecycle(self):
        mock_sess = _create_mock_session(["in_a"], ["out_a"], lambda outs, feed: [feed["in_a"]])
        mock_sess.get_inputs.return_value[0].shape = [1, 3, 224, 224]
        mock_sess.get_inputs.return_value[0].type = "tensor(float)"
        mock_sess.get_outputs.return_value[0].shape = [1, 1000]
        mock_sess.get_outputs.return_value[0].type = "tensor(float)"

        expected_inputs = (TensorSpec("in_a", (1, 3, 224, 224), np.dtype("float32")),)
        expected_outputs = (TensorSpec("out_a", (1, 1000), np.dtype("float32")),)
        with Session(mock_sess) as runner:
            assert runner.device == "cpu"
            assert runner.device_id == 0
            assert runner.providers == ("CPUExecutionProvider",)
            assert runner.inputs == expected_inputs
            assert runner.outputs == expected_outputs
            assert runner.input() == expected_inputs[0]
            assert runner.input("in_a") == expected_inputs[0]
            assert runner.output() == expected_outputs[0]
            assert runner.output("out_a") == expected_outputs[0]
            with pytest.raises(KeyError, match="Unknown input tensor 'missing'"):
                runner.input("missing")
            with pytest.raises(IndexError):
                runner.output(5)
            assert runner.input_names == ["in_a"]
            assert runner.output_names == ["out_a"]

        # close() is idempotent; cached specs stay readable while runtime methods fail clearly
        runner.close()
        assert runner.session is None
        assert runner.inputs == expected_inputs
        assert runner.outputs == expected_outputs
        with pytest.raises(RuntimeError, match="session has been closed"):
            runner.run({"in_a": np.zeros((1,), dtype=np.float32)})

    def test_io_binding_non_contiguous_cpu_fallback_on_cuda(self):
        captured: dict[str, np.ndarray] = {}

        def mock_run(out_names, feed):
            captured["in_a"] = feed["in_a"]
            return [feed["in_a"] * 2.0]

        mock_sess = _create_mock_session(["in_a"], ["out_a"], mock_run)
        mock_sess.get_providers.return_value = ["CUDAExecutionProvider"]
        runner = Session(mock_sess)

        non_contig = np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2]
        assert not non_contig.flags["C_CONTIGUOUS"]
        out = runner.run({"in_a": non_contig}, output_device="cpu")
        np.testing.assert_allclose(out["out_a"].numpy(), non_contig * 2.0)
        assert captured["in_a"].flags["C_CONTIGUOUS"]


class TestSessionRealOrt:
    """Tests Session against real ONNX models if available."""

    @pytest.fixture
    def refine_session(self):
        from pathlib import Path
        model_path = Path("onnx_weight/refine_net.onnx")
        if not model_path.exists():
            pytest.skip("refine_net.onnx not found in onnx_weight/")

        avail = ort.get_available_providers()
        provs = ["CUDAExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
        return ort.InferenceSession(str(model_path), providers=provs)

    def test_cpu_io_binding_execution(self, refine_session):
        import numpy as np

        wrapped = Session(refine_session)

        a = np.zeros((1, 6, 160, 160), dtype=np.float32)
        b = np.zeros((1, 6, 160, 160), dtype=np.float32)

        feed = {"input_render_A": a, "input_real_B": b}
        out = wrapped.run(feed)

        assert "trans" in out
        assert "rot" in out
        assert isinstance(out["trans"], DeviceTensor)
        assert isinstance(out["rot"], DeviceTensor)
        assert out["trans"].shape == (1, 3)
        assert out["rot"].shape == (1, 3)

    def test_cuda_io_binding_execution(self, refine_session):
        import numpy as np

        if "CUDAExecutionProvider" not in refine_session.get_providers():
            pytest.skip("CUDAExecutionProvider is not active for this session")

        wrapped = Session(refine_session)
        a = np.zeros((1, 6, 160, 160), dtype=np.float32)
        b = np.zeros((1, 6, 160, 160), dtype=np.float32)

        va = ort.OrtValue.ortvalue_from_numpy(a, "cuda", 0)
        vb = ort.OrtValue.ortvalue_from_numpy(b, "cuda", 0)

        out = wrapped.run({"input_render_A": va, "input_real_B": vb}, output_device="cpu")
        assert "trans" in out
        assert "rot" in out
        assert out["trans"].device == "cpu"
        assert out["rot"].device == "cpu"
        assert out["trans"].shape == (1, 3)
        assert out["rot"].shape == (1, 3)

    def test_cuda_device_tensor_sliced_io_and_output_reuse(self, refine_session):
        import numpy as np

        if "CUDAExecutionProvider" not in refine_session.get_providers():
            pytest.skip("CUDAExecutionProvider is not active for this session")

        wrapped = Session(refine_session)
        a_host = np.zeros((2, 6, 160, 160), dtype=np.float32)
        b_host = np.zeros((2, 6, 160, 160), dtype=np.float32)
        a_host[1] = 0.25
        b_host[1] = 0.5

        dt_a_full = DeviceTensor(ort.OrtValue.ortvalue_from_numpy(a_host, "cuda", 0), device_id=0)
        dt_b_full = DeviceTensor(ort.OrtValue.ortvalue_from_numpy(b_host, "cuda", 0), device_id=0)

        # sliced CUDA DeviceTensor drops ort_value and binds via data_ptr() + internal byte offset
        dt_a = dt_a_full[1:2]
        dt_b = dt_b_full[1:2]
        assert dt_a.ort_value is None
        assert dt_a.data_ptr() > dt_a_full.data_ptr()

        feed = {"input_render_A": dt_a, "input_real_B": dt_b}
        out1 = wrapped.run(feed, sync=True)

        assert isinstance(out1["trans"], DeviceTensor)
        assert isinstance(out1["rot"], DeviceTensor)
        assert out1["trans"].device == "cuda"
        assert out1["rot"].device == "cuda"
        assert out1["trans"].shape == (1, 3)
        assert out1["rot"].shape == (1, 3)
        assert np.all(np.isfinite(out1["trans"].numpy()))
        assert np.all(np.isfinite(out1["rot"].numpy()))

        # second run with matching signature preserves output bindings cleanly
        out2 = wrapped.run(feed, sync=True)
        np.testing.assert_allclose(out2["trans"].numpy(), out1["trans"].numpy(), atol=1e-6)
        np.testing.assert_allclose(out2["rot"].numpy(), out1["rot"].numpy(), atol=1e-6)


class TestOpsSessions:
    """Tests for the shared Session base class across all ONNX subgraph operators."""

    def test_all_ops_inherit_session(self):
        from spatialhub.ops import (
            CosineSimilarity,
            ExtractRois,
            L2Normalize,
            PreprocessImage,
            TopK,
            UnprojectDepth,
        )

        for cls in (
            L2Normalize,
            CosineSimilarity,
            TopK,
            PreprocessImage,
            ExtractRois,
            UnprojectDepth,
        ):
            assert issubclass(cls, Session)

    def test_op_specs_device_and_lifecycle(self):
        from spatialhub.ops import (
            CosineSimilarity,
            L2Normalize,
            PreprocessImage,
            TopK,
            UnprojectDepth,
        )

        ops = [
            L2Normalize(providers="cpu"),
            CosineSimilarity(providers="cpu"),
            TopK(providers="cpu"),
            PreprocessImage(providers="cpu"),
            UnprojectDepth(height=4, width=4, intrinsics=np.eye(3, dtype=np.float32), providers="cpu"),
        ]
        for op in ops:
            with op as ctx:
                assert ctx is op
                assert op.device == "cpu"
                assert op.device_id == 0
                assert "CPUExecutionProvider" in op.providers
                assert isinstance(op.input(), TensorSpec)
                assert isinstance(op.output(), TensorSpec)
                assert op.inputs[0] == op.input()
                assert op.outputs[0] == op.output()

            assert op.session is None
            # close() is idempotent and cached specs remain readable
            op.close()
            assert op.device == "cpu"
            with pytest.raises(RuntimeError, match="session has been closed"):
                with op:
                    pass

        with pytest.raises(RuntimeError, match="session has been closed"):
            ops[0](np.ones((2, 4), dtype=np.float32))

    def test_extract_rois_close_releases_all_lazy_sessions(self):
        from spatialhub.ops import ExtractRois

        batcher = ExtractRois(output_hw=(4, 4), providers="cpu")
        assert isinstance(batcher, Session)
        assert batcher.device == "cpu"

        mock_mask = MagicMock()
        mock_gs = MagicMock()
        mock_gs_mask = MagicMock()
        batcher._mask_session = mock_mask
        batcher._gs_session = mock_gs
        batcher._gs_mask_session = mock_gs_mask

        with batcher:
            pass

        assert batcher.session is None
        mock_mask.close.assert_called_once()
        mock_gs.close.assert_called_once()
        mock_gs_mask.close.assert_called_once()
        assert batcher._mask_session is None
        assert batcher._gs_session is None
        assert batcher._gs_mask_session is None


def test_graph_builder_and_export_onnx(tmp_path: Path):
    """Verify GraphBuilder builds valid ONNX bytes, exports them cleanly, and runs via Session."""
    gb = GraphBuilder("scale_add")
    x = gb.input("x", np.float32, ("N", 3))
    c1 = gb.const(np.array([2.0, 2.0, 2.0], dtype=np.float32), hint="scale")
    c2 = gb.const(np.array([2.0, 2.0, 2.0], dtype=np.float32), hint="scale")
    assert c1 is c2
    assert isinstance(x, GraphTensor)

    y = gb.node("Mul", [x, c1], [("y", np.float32, ("N", 3))])
    z = gb.node("Add", [y, c2], [("z", np.float32, ("N", 3))])
    model_bytes = gb.build({"out": z})

    out_path = tmp_path / "sub" / "scale_add.onnx"
    assert export_onnx(model_bytes, out_path) == out_path
    assert out_path.read_bytes() == model_bytes
    with Session(out_path, providers="cpu") as sess:
        inp = DeviceTensor(np.array([[1.0, 2.0, 3.0]], dtype=np.float32))
        out = sess.run({"x": inp}, sync=True)["out"].numpy()
        np.testing.assert_allclose(out, [[4.0, 6.0, 8.0]])

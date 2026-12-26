from __future__ import annotations

from dataclasses import dataclass
import logging
import mmap
from pathlib import Path
from typing import Any, TypeVar

from huggingface_hub import hf_hub_download
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    raise ImportError(
        "SpatialHub requires an ONNX Runtime backend for model inference.\n"
        "Install the package for your hardware setup:\n"
        "  - CPU:                       pip install \"spatialhub[cpu]\"\n"
        "  - NVIDIA GPU (CUDA):         pip install \"spatialhub[gpu]\"\n"
        "  - CPU with 3D CAD rendering: pip install \"spatialhub[cpu,render]\"\n"
        "  - GPU with 3D CAD rendering: pip install \"spatialhub[gpu,render]\"\n\n"
        "Note: Do not install both 'onnxruntime' and 'onnxruntime-gpu' in the same environment."
    ) from None

logger = logging.getLogger(__name__)

from .tensor import DeviceTensor, _ORT_DTYPE_MAP, as_device_tensor

@dataclass(frozen=True)
class TensorSpec:
    """Metadata describing an ONNX graph input or output tensor."""

    name: str
    shape: tuple[int | str, ...]
    dtype: np.dtype | str


def _is_raw_device_buffer(value: Any) -> bool:
    """Return True for external device views (e.g. CudaGLTensor) exposing pointer and shape metadata."""
    return (
        not isinstance(value, (DeviceTensor, np.ndarray, ort.OrtValue))
        and callable(getattr(value, "data_ptr", None))
        and hasattr(value, "shape")
        and hasattr(value, "dtype")
        and hasattr(value, "device")
    )


def _find_tensor_spec(specs: tuple[TensorSpec, ...], key: str | int, kind: str) -> TensorSpec:
    """Resolve a `TensorSpec` by positional index or exact tensor name."""
    if isinstance(key, int) and not isinstance(key, bool):
        return specs[key]
    if isinstance(key, str):
        for spec in specs:
            if spec.name == key:
                return spec
        raise KeyError(f"Unknown {kind} tensor {key!r}. Available: {[s.name for s in specs]}")
    raise TypeError(f"Tensor lookup key must be str or int, got {type(key).__name__}")


def _parse_tensor_spec(node_arg: Any) -> TensorSpec:
    raw_type = getattr(node_arg, "type", "")
    dtype: np.dtype | str = _ORT_DTYPE_MAP.get(raw_type, str(raw_type))
    raw_shape = getattr(node_arg, "shape", ()) or ()
    shape = tuple(int(dim) if isinstance(dim, int) else str(dim) for dim in raw_shape)
    return TensorSpec(name=node_arg.name, shape=shape, dtype=dtype)

VALID_IO_DEVICES = ("cpu", "cuda")
ACCELERATED_PROVIDERS_PRIORITY = (
    "CUDAExecutionProvider",
    "TensorrtExecutionProvider",
)


def _get_external_data_filenames(model_path: Path) -> list[str]:
    """Extract referenced external tensor data filenames from a serialized model binary.

    Uses zero-copy memory mapping to locate StringStringEntryProto descriptors where
    key is 'location'.
    """
    external_files: set[str] = set()

    try:
        if not model_path.exists() or model_path.stat().st_size == 0:
            return []

        pattern = b"\n\x08location\x12"
        pattern_len = len(pattern)

        with open(model_path, "rb") as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                mm_len = len(mm)
                idx = 0

                while True:
                    pos = mm.find(pattern, idx)
                    if pos == -1:
                        break

                    ptr = pos + pattern_len
                    val_len = 0
                    shift = 0
                    while ptr < mm_len:
                        byte = mm[ptr]
                        ptr += 1
                        val_len |= (byte & 0x7F) << shift
                        if not (byte & 0x80):
                            break
                        shift += 7
                        if shift > 64:
                            break

                    end_ptr = ptr + val_len
                    if 0 < val_len <= 1024 and end_ptr <= mm_len:
                        try:
                            loc_str = mm[ptr:end_ptr].decode("utf-8")
                            cleaned_path = loc_str.replace("\\", "/").strip()
                            if cleaned_path and "\x00" not in cleaned_path:
                                external_files.add(cleaned_path)
                        except UnicodeDecodeError:
                            pass

                    idx = pos + pattern_len

    except Exception as exc:
        logger.debug("Failed to inspect external data in '%s': %s", model_path, exc)

    return list(external_files)


def resolve_model_path(
                    model_path: str | Path | None = None,
                    repo_id: str | None = None,
                    filename: str | None = None,
                ) -> Path:
    """Resolve model binary path locally or retrieve from remote repository.

    Inspects serialized model files for external tensor data references and
    downloads companion files when required.

    Args:
        model_path: Local path to model binary.
        repo_id: Remote repository identifier.
        filename: Model filename in repository.

    Returns:
        Path: Local path to model binary.

    Raises:
        FileNotFoundError: If model cannot be resolved locally or repository parameters are missing.
        RuntimeError: If remote retrieval fails.
    """
    if model_path is not None:
        local_file = Path(model_path)
        if local_file.exists():
            return local_file
        logger.info("Provided model_path '%s' not found locally.", model_path)

    if not repo_id or not filename:
        raise FileNotFoundError(
            f"Model file not found locally at '{model_path}', and repository parameters were not provided."
        )

    logger.info("Fetching '%s' from repository '%s'...", filename, repo_id)
    try:
        downloaded = hf_hub_download(repo_id=repo_id, filename=filename)
        resolved_path = Path(downloaded)

        companion_files = _get_external_data_filenames(resolved_path)
        for companion in companion_files:
            try:
                hf_hub_download(repo_id=repo_id, filename=companion)
                logger.debug("Fetched companion data file: %s", companion)
            except Exception as sidecar_exc:
                logger.warning(
                    "Failed to download companion file '%s' from repository '%s': %s",
                    companion,
                    repo_id,
                    sidecar_exc,
                )

        return resolved_path

    except Exception as exc:
        raise RuntimeError(
            f"Failed to download '{filename}' from repository '{repo_id}'. Error: {exc}"
        ) from exc


def _extract_provider_name(provider: str | tuple[str, dict[str, Any]]) -> str:
    """Extract string identifier from provider specification."""
    return provider[0] if isinstance(provider, tuple) else provider


def create_ort_session(
    model_path: str | Path,
    providers: list[str | tuple[str, dict[str, Any]]] | str | None = None,
    session_options: ort.SessionOptions | None = None,
    log_severity_level: int | None = None,
) -> ort.InferenceSession:
    """Initialize inference session from local model binary.

    Args:
        model_path: Path to model binary.
        providers: Execution provider names or configurations.
        session_options: Custom session configuration options.
        log_severity_level: Session logging severity level.

    Returns:
        ort.InferenceSession: Initialized inference session.

    Raises:
        FileNotFoundError: If model binary does not exist at specified path.
    """
    path_obj = Path(model_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Cannot initialize session. File does not exist at: {path_obj}")

    if providers is None:
        execution_providers = ["CPUExecutionProvider"]
    elif isinstance(providers, (str, tuple)):
        execution_providers = [providers]
    else:
        execution_providers = list(providers)

    if session_options is None:
        session_options = ort.SessionOptions()
        if log_severity_level is not None:
            session_options.log_severity_level = log_severity_level

    session = ort.InferenceSession(
        str(path_obj),
        sess_options=session_options,
        providers=execution_providers,
    )

    active_provider = session.get_providers()[0]
    requested_names = [_extract_provider_name(p) for p in execution_providers]

    if active_provider not in requested_names:
        logger.warning("Requested providers %s, but session initialized on '%s'.", requested_names, active_provider)
    else:
        logger.debug("Session initialized on provider: %s", active_provider)

    return session


def _apply_trt_cache_options(
    providers: list[str | tuple[str, dict[str, Any]]],
    trt_cache_dir: str | Path | None,
    trt_fp16: bool,
) -> list[str | tuple[str, dict[str, Any]]]:
    """Attach TensorRT engine cache options to bare TensorrtExecutionProvider entries."""
    if trt_cache_dir is None:
        return providers
    cache_path = Path(trt_cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    trt_opts: dict[str, Any] = {
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_path),
        "trt_fp16_enable": bool(trt_fp16),
    }
    return [
        ("TensorrtExecutionProvider", trt_opts) if p == "TensorrtExecutionProvider" else p
        for p in providers
    ]


def resolve_execution_providers(
    providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
    *,
    trt_cache_dir: str | Path | None = None,
    trt_fp16: bool = True,
) -> list[str | tuple[str, dict[str, Any]]]:
    """Resolve ONNX Runtime execution provider configuration list.

    Translates shorthand aliases ('auto', 'cuda', 'tensorrt', 'trt', 'gpu', 'cpu'), full provider names,
    or explicit provider specifications into an ordered provider list for session initialization.

    Args:
        providers: Execution provider specification. Accepts:
            - None or 'auto': Automatically select available CUDA/TensorRT providers with CPU fallback.
            - 'cpu': Target host CPU ('CPUExecutionProvider').
            - 'cuda': Target NVIDIA CUDA ('CUDAExecutionProvider', 'CPUExecutionProvider').
            - 'tensorrt' or 'trt': Target NVIDIA TensorRT with CUDA/CPU fallback.
            - 'gpu': Target any accelerated CUDA/TensorRT provider available on the host.
            - Full provider name string: e.g., 'CUDAExecutionProvider', 'CPUExecutionProvider'.
            - Explicit provider list: Sequence of provider names or (name, options) tuples.
        trt_cache_dir: Optional directory for persistent TensorRT engine caching.
        trt_fp16: Enable FP16 mode when configuring TensorRT engine caching (default: True).

    Returns:
        list[str | tuple[str, dict[str, Any]]]: Ordered provider list for InferenceSession initialization.

    Raises:
        ValueError: If a string provider or shorthand is unrecognized.
        RuntimeError: If 'cuda', 'tensorrt', or 'gpu' is requested but unavailable.
    """
    avail = ort.get_available_providers()
    active_gpu = [p for p in ACCELERATED_PROVIDERS_PRIORITY if p in avail]

    if providers is None:
        resolved: list[str | tuple[str, dict[str, Any]]] = (
            [*active_gpu, "CPUExecutionProvider"] if active_gpu else ["CPUExecutionProvider"]
        )
        return _apply_trt_cache_options(resolved, trt_cache_dir, trt_fp16)

    if isinstance(providers, str):
        target = providers.lower().strip()
        if target in ("auto", "default"):
            resolved = [*active_gpu, "CPUExecutionProvider"] if active_gpu else ["CPUExecutionProvider"]
            return _apply_trt_cache_options(resolved, trt_cache_dir, trt_fp16)
        if target == "cpu":
            return ["CPUExecutionProvider"]
        if target == "cuda":
            if "CUDAExecutionProvider" not in avail:
                raise RuntimeError(
                    f"CUDA execution was requested, but 'CUDAExecutionProvider' is not available. "
                    f"Available providers: {avail}"
                )
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if target in ("tensorrt", "trt"):
            if "TensorrtExecutionProvider" not in avail:
                raise RuntimeError(
                    f"TensorRT execution was requested, but 'TensorrtExecutionProvider' is not available. "
                    f"Available providers: {avail}"
                )
            resolved = (
                ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in avail
                else ["TensorrtExecutionProvider", "CPUExecutionProvider"]
            )
            return _apply_trt_cache_options(resolved, trt_cache_dir, trt_fp16)
        if target == "gpu":
            if not active_gpu:
                raise RuntimeError(
                    f"GPU execution was requested, but no accelerated provider is available. "
                    f"Available providers: {avail}"
                )
            return _apply_trt_cache_options([*active_gpu, "CPUExecutionProvider"], trt_cache_dir, trt_fp16)

        # Case-insensitive match against registered ORT provider names
        matched_provider = next((p for p in avail if p.lower() == target), None)
        if matched_provider is not None:
            return _apply_trt_cache_options([matched_provider], trt_cache_dir, trt_fp16)

        raise ValueError(
            f"Unrecognized execution provider '{providers}'. "
            f"Supported shorthands: 'auto', 'cpu', 'cuda', 'tensorrt', 'trt', 'gpu'. "
            f"Available providers on this system: {avail}"
        )

    if isinstance(providers, tuple):
        return _apply_trt_cache_options([providers], trt_cache_dir, trt_fp16)

    return _apply_trt_cache_options(list(providers), trt_cache_dir, trt_fp16)


class IOBindingRunner:
    """Manages cross-device zero-copy memory binding for ONNX Runtime inference sessions."""

    def __init__(
        self,
        session: ort.InferenceSession,
    ) -> None:
        """Initialize IOBindingRunner wrapper around an active ONNX Runtime InferenceSession.

        Args:
            session: Active ONNX Runtime InferenceSession instance.
        """
        self.session = session

        self.inputs: tuple[TensorSpec, ...] = tuple(_parse_tensor_spec(inp) for inp in session.get_inputs())
        self.outputs: tuple[TensorSpec, ...] = tuple(_parse_tensor_spec(out) for out in session.get_outputs())
        self.providers: tuple[str, ...] = tuple(session.get_providers())
        active_provider = self.providers[0]
        self.device: str = (
            "cuda"
            if active_provider.lower() in ("cudaexecutionprovider", "tensorrtexecutionprovider")
            else "cpu"
        )

        if self.device == "cuda":
            prov_opts = session.get_provider_options().get(active_provider, {})
            try:
                self.device_id = int(prov_opts.get("device_id", 0))
            except (ValueError, TypeError):
                self.device_id = 0
        else:
            self.device_id = 0

        self.input_names: list[str] = [spec.name for spec in self.inputs]
        self.output_names: list[str] = [spec.name for spec in self.outputs]

        self.io_binding: ort.IOBinding = self.session.io_binding()
        self._bound_output_names: list[str] = []
        self._bound_output_targets: dict[str, tuple[str, int]] = {}
        self._outputs_user_bound: bool = False
        self._pinned_inputs: dict[str, Any] = {}
        self._pinned_outputs: dict[str, Any] = {}
        self._last_input_sigs: dict[str, tuple[Any, ...]] | None = None

    def input(self, key: str | int = 0) -> TensorSpec:
        """Return an input `TensorSpec` by index (default `0`) or node name."""
        return _find_tensor_spec(self.inputs, key, "input")

    def output(self, key: str | int = 0) -> TensorSpec:
        """Return an output `TensorSpec` by index (default `0`) or node name."""
        return _find_tensor_spec(self.outputs, key, "output")

    @classmethod
    def from_model(
        cls,
        model_path: str | Path | None = None,
        repo_id: str | None = None,
        filename: str | None = None,
        providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
        session_options: ort.SessionOptions | None = None,
        log_severity_level: int | None = None,
        trt_cache_dir: str | Path | None = None,
        trt_fp16: bool = True,
    ) -> IOBindingRunner:
        """Resolve a model path, configure execution providers, and create an IOBindingRunner.

        Args:
            model_path: Local path to model binary.
            repo_id: Remote repository identifier when downloading missing weights.
            filename: Model filename in repository.
            providers: Execution provider shorthand, provider name, or explicit provider list.
            session_options: Custom ONNX Runtime SessionOptions instance.
            log_severity_level: Session logging severity level.
            trt_cache_dir: Optional directory for persistent TensorRT engine caching.
            trt_fp16: Enable FP16 mode when configuring TensorRT engine caching (default: True).

        Returns:
            Initialized IOBindingRunner wrapping the created InferenceSession.
        """
        resolved_path = resolve_model_path(
            model_path=model_path,
            repo_id=repo_id,
            filename=filename,
        )
        if trt_cache_dir is not None:
            resolved_providers = resolve_execution_providers(
                providers=providers,
                trt_cache_dir=trt_cache_dir,
                trt_fp16=trt_fp16,
            )
        else:
            resolved_providers = resolve_execution_providers(providers=providers)
        session = create_ort_session(
            model_path=resolved_path,
            providers=resolved_providers,
            session_options=session_options,
            log_severity_level=log_severity_level,
        )
        return cls(session=session)

    @classmethod
    def from_bytes(
        cls,
        model_bytes: bytes,
        providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
        session_options: ort.SessionOptions | None = None,
        trt_cache_dir: str | Path | None = None,
        trt_fp16: bool = True,
    ) -> IOBindingRunner:
        """Create an IOBindingRunner from serialized ONNX protobuf bytes.

        Args:
            model_bytes: Serialized ONNX model bytes.
            providers: Execution provider shorthand, provider name, or explicit provider list.
            session_options: Custom ONNX Runtime SessionOptions instance.
            trt_cache_dir: Optional directory for persistent TensorRT engine caching.
            trt_fp16: Enable FP16 mode when configuring TensorRT engine caching (default: True).

        Returns:
            Initialized IOBindingRunner wrapping the created InferenceSession.
        """
        resolved = resolve_execution_providers(
            providers=providers,
            trt_cache_dir=trt_cache_dir,
            trt_fp16=trt_fp16,
        )
        opts = session_options if session_options is not None else ort.SessionOptions()
        session = ort.InferenceSession(model_bytes, sess_options=opts, providers=resolved)
        return cls(session=session)

    def _resolve_device(self, device: str | None) -> str:
        """Resolve and validate memory target device against supported devices."""
        dev = self.device if device is None else str(device).lower().strip()
        if dev not in VALID_IO_DEVICES:
            raise ValueError(f"Invalid device '{device}'. Supported devices are: {list(VALID_IO_DEVICES)}")
        return dev

    def _default_device_id(self, device: str, device_id: int | None = None) -> int:
        """Return device ordinal for target ORT device, defaulting CPU to 0."""
        if device_id is not None:
            return int(device_id)
        return 0 if device == "cpu" else self.device_id

    def _input_signature(self, val: DeviceTensor) -> tuple[Any, ...]:
        """Extract immutable signature describing input shape, dtype, and device residency."""
        return (val.shape, val.dtype.str, val.device, val.device_id)

    def _require_open(self) -> None:
        """Ensure underlying session and IOBinding have not been closed."""
        if self.session is None or self.io_binding is None:
            raise RuntimeError("IOBindingRunner has been closed.")

    def clear_binding(self) -> None:
        """Clear all active input and output bindings and release pinned buffer references."""
        if self.io_binding is not None:
            self.io_binding.clear_binding_inputs()
            self.io_binding.clear_binding_outputs()
        self._bound_output_names.clear()
        self._bound_output_targets.clear()
        self._outputs_user_bound = False
        self._pinned_inputs.clear()
        self._pinned_outputs.clear()
        self._last_input_sigs = None

    def synchronize_inputs(self) -> None:
        """Synchronize upstream compute streams before reading bound inputs."""
        self._require_open()
        self.io_binding.synchronize_inputs()

    def synchronize_outputs(self) -> None:
        """Synchronize execution compute streams before reading bound outputs."""
        self._require_open()
        self.io_binding.synchronize_outputs()

    def bind_input(
        self,
        name: str,
        tensor: DeviceTensor | np.ndarray | ort.OrtValue,
    ) -> None:
        """Bind an input tensor to ONNX Runtime device or host memory.

        Args:
            name: Model input node identifier name.
            tensor: Input data as DeviceTensor, NumPy array, or ONNX Runtime OrtValue.

        Raises:
            ValueError: If input node name is unknown.
            TypeError: If input tensor type is unsupported.
        """
        if name not in self.input_names:
            raise ValueError(f"Unknown input node '{name}'. Valid model inputs are: {self.input_names}")
        self._require_open()

        dt = tensor if _is_raw_device_buffer(tensor) else as_device_tensor(tensor)

        if isinstance(dt, DeviceTensor) and dt.ort_value is not None:
            self.io_binding.bind_ortvalue_input(name, dt.ort_value)
            self._pinned_inputs[name] = dt
            return

        if dt.device == "cuda":
            self.io_binding.bind_input(
                name=name,
                device_type=dt.device,
                device_id=getattr(dt, "device_id", 0),
                element_type=np.dtype(dt.dtype).type,
                shape=list(dt.shape),
                buffer_ptr=dt.data_ptr(),
            )
            self._pinned_inputs[name] = dt
            return

        contig_tensor = np.ascontiguousarray(dt.numpy())
        self.io_binding.bind_cpu_input(name, contig_tensor)
        self._pinned_inputs[name] = (dt, contig_tensor)

    def bind_output(
        self,
        name: str,
        device: str | None = None,
        device_id: int | None = None,
        buffer: DeviceTensor | None = None,
    ) -> None:
        """Pre-allocate or bind model output node in target device memory.

        Args:
            name: Model output node identifier name.
            device: Target memory device ('cuda' for GPU residency, 'cpu' for host memory).
                Used when buffer is None.
            device_id: GPU device ordinal. Defaults to session device_id (0 for CPU).
                Used when buffer is None.
            buffer: Optional pre-allocated DeviceTensor backed by an OrtValue or CUDA pointer.

        Raises:
            ValueError: If output node name is unknown or target device is invalid.
            TypeError: If buffer type or backing storage is unsupported.
        """
        if name not in self.output_names:
            raise ValueError(f"Unknown output node '{name}'. Valid model outputs are: {self.output_names}")
        self._require_open()

        target_device = self._resolve_device(device)
        target_device_id = self._default_device_id(target_device, device_id)

        if buffer is not None:
            if not isinstance(buffer, DeviceTensor) and not _is_raw_device_buffer(buffer):
                raise TypeError(
                    f"Unsupported output buffer type: {type(buffer).__name__}. "
                    "Expected DeviceTensor or None."
                )
            is_full_ort_value = isinstance(buffer, DeviceTensor) and buffer.ort_value is not None
            if is_full_ort_value:
                resolved_dev = buffer.device if buffer.device in VALID_IO_DEVICES else target_device
                resolved_dev_id = 0 if resolved_dev == "cpu" else buffer.device_id
                self.io_binding.bind_ortvalue_output(name, buffer.ort_value)
            elif buffer.device == "cuda":
                resolved_dev = buffer.device
                resolved_dev_id = getattr(buffer, "device_id", 0)
                self.io_binding.bind_output(
                    name=name,
                    device_type=buffer.device,
                    device_id=resolved_dev_id,
                    element_type=np.dtype(buffer.dtype).type,
                    shape=list(buffer.shape),
                    buffer_ptr=buffer.data_ptr(),
                )
            else:
                raise TypeError(
                    f"Unsupported DeviceTensor backing for pre-bound output on device='{buffer.device}'. "
                    "Expected an OrtValue-backed or CUDA-pointer-backed DeviceTensor."
                )
            self._pinned_outputs[name] = buffer
        else:
            resolved_dev = target_device
            resolved_dev_id = target_device_id
            self.io_binding.bind_output(
                name=name,
                device_type=target_device,
                device_id=target_device_id,
            )
            self._pinned_outputs.pop(name, None)

        if name not in self._bound_output_names:
            self._bound_output_names.append(name)
        self._bound_output_targets[name] = (resolved_dev, resolved_dev_id)
        self._outputs_user_bound = True

    def run(
        self,
        feed_dict: dict[str, DeviceTensor | np.ndarray | ort.OrtValue] | None = None,
        output_device: str | None = None,
        sync: bool = False,
        reuse_output_bindings: bool = True,
    ) -> dict[str, DeviceTensor]:
        """Execute forward model inference and return DeviceTensor outputs.

        Args:
            feed_dict: Optional mapping of input names to DeviceTensors, NumPy arrays, or OrtValues.
            output_device: Target memory device for auto-bound outputs ('cuda' or 'cpu').
                Defaults to the runner's session device.
            sync: Whether to synchronize GPU output streams before returning (default: False).
            reuse_output_bindings: When True and outputs are not user pre-bound via bind_output(), keeps
                auto-bound output descriptors across runs with matching input signatures and output_device
                to skip Python re-bind calls. Set False to rebind auto outputs on every run. User bindings
                set via bind_output() are always preserved across feed_dict runs until clear_binding().

        Returns:
            Dictionary mapping output node names to DeviceTensor instances.
        """
        self._require_open()
        target_out_dev = self._resolve_device(output_device)

        if feed_dict is not None:
            normalized_feed = {
                name: (val if _is_raw_device_buffer(val) else as_device_tensor(val))
                for name, val in feed_dict.items()
            }
            current_sigs = {name: self._input_signature(dt) for name, dt in normalized_feed.items()}
            self.io_binding.clear_binding_inputs()
            self._pinned_inputs.clear()
            for name, dt in normalized_feed.items():
                self.bind_input(name, dt)

            if not self._outputs_user_bound:
                target_out_id = self._default_device_id(target_out_dev)
                expected_targets = {name: (target_out_dev, target_out_id) for name in self.output_names}
                need_rebind_outputs = (
                    not reuse_output_bindings
                    or not self._bound_output_names
                    or self._bound_output_targets != expected_targets
                    or current_sigs != self._last_input_sigs
                )
                if need_rebind_outputs:
                    self.io_binding.clear_binding_outputs()
                    self._bound_output_names.clear()
                    self._bound_output_targets.clear()
                    self._pinned_outputs.clear()
                    for name in self.output_names:
                        self.bind_output(name, device=target_out_dev)
                    self._outputs_user_bound = False

            self._last_input_sigs = current_sigs
        elif not self._bound_output_names:
            for name in self.output_names:
                self.bind_output(name, device=target_out_dev)
            self._outputs_user_bound = False

        self.session.run_with_iobinding(self.io_binding)

        if sync:
            self.synchronize_outputs()

        ort_outputs = self.io_binding.get_outputs()
        out_dict: dict[str, DeviceTensor] = {}
        default_out_target = (target_out_dev, self._default_device_id(target_out_dev))
        for i, name in enumerate(self._bound_output_names):
            val = ort_outputs[i]
            _, out_device_id = self._bound_output_targets.get(name, default_out_target)
            out_dict[name] = DeviceTensor(val, device_id=out_device_id)
        return out_dict

    def close(self) -> None:
        """Release active bindings and underlying inference session reference."""
        self.clear_binding()
        self.io_binding = None  # type: ignore[assignment]
        self.session = None  # type: ignore[assignment]

    def __enter__(self) -> IOBindingRunner:
        self._require_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any | None,
    ) -> None:
        self.close()


# preserve concrete subclass types in `with` across all versions (`typing.Self` requires 3.11+)
_GraphOpT = TypeVar("_GraphOpT", bound="GraphOp")
class GraphOp:
    """Base class for ONNX-subgraph operators backed by an `IOBindingRunner`."""

    def __init__(
        self,
        model_bytes: bytes,
        *,
        providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
        session_options: ort.SessionOptions | None = None,
        trt_cache_dir: str | Path | None = None,
        trt_fp16: bool = True,
    ) -> None:
        """Compile serialized subgraph bytes into an `IOBindingRunner`."""
        self._model_bytes = model_bytes
        self._runner = IOBindingRunner.from_bytes(
            model_bytes=model_bytes,
            providers=providers,
            session_options=session_options,
            trt_cache_dir=trt_cache_dir,
            trt_fp16=trt_fp16,
        )

    @property
    def model_bytes(self) -> bytes:
        """Serialized ONNX ModelProto bytes for this operator."""
        return self._model_bytes

    def export_onnx(self, path: str | Path) -> Path:
        """Export the serialized ONNX ModelProto bytes to a file.

        Args:
            path: Destination `.onnx` file path.

        Returns:
            Resolved destination `Path`.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(self._model_bytes)
        return out_path

    @property
    def inputs(self) -> tuple[TensorSpec, ...]:
        """Graph input tensor specifications."""
        return self._runner.inputs

    @property
    def outputs(self) -> tuple[TensorSpec, ...]:
        """Graph output tensor specifications."""
        return self._runner.outputs

    @property
    def providers(self) -> tuple[str, ...]:
        """Active execution providers for the underlying session."""
        return self._runner.providers

    def input(self, key: str | int = 0) -> TensorSpec:
        """Return an input `TensorSpec` by index (default `0`) or node name."""
        return self._runner.input(key)

    def output(self, key: str | int = 0) -> TensorSpec:
        """Return an output `TensorSpec` by index (default `0`) or node name."""
        return self._runner.output(key)

    @property
    def device(self) -> str:
        """Active execution device (`'cpu'` or `'cuda'`)."""
        return self._runner.device

    @property
    def device_id(self) -> int:
        """Active device ordinal."""
        return self._runner.device_id

    def close(self) -> None:
        """Release the underlying `IOBindingRunner`."""
        self._runner.close()

    def __enter__(self: _GraphOpT) -> _GraphOpT:
        self._runner._require_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any | None,
    ) -> None:
        self.close()


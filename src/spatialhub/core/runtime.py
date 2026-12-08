from __future__ import annotations

import logging
import mmap
from pathlib import Path
from typing import Any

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

from .tensor import DeviceTensor, as_device_tensor

VALID_IO_DEVICES = {"cpu", "cuda"}
_DIRECT_PTR_DEVICES = {"cuda"}
_PROVIDER_TO_DEVICE: dict[str, str] = {
    "cudaexecutionprovider": "cuda",
    "tensorrtexecutionprovider": "cuda",
    "cpuexecutionprovider": "cpu",
}
SUPPORTED_PROVIDER_SHORTHANDS = {"auto", "cpu", "cuda", "gpu"}
ACCELERATED_PROVIDERS_PRIORITY = (
    "CUDAExecutionProvider",
    "TensorrtExecutionProvider",
    "ROCMExecutionProvider",
    "DmlExecutionProvider",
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


def resolve_execution_providers(
    providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
) -> list[str | tuple[str, dict[str, Any]]]:
    """Resolve ONNX Runtime execution provider configuration list.

    Translates shorthand aliases ('auto', 'cuda', 'gpu', 'cpu'), full provider names,
    or explicit provider specifications into an ordered provider list for session initialization.

    Args:
        providers: Execution provider specification. Accepts:
            - None or 'auto': Automatically select best available hardware providers with CPU fallback.
            - 'cpu': Target host CPU ('CPUExecutionProvider').
            - 'cuda': Target NVIDIA CUDA ('CUDAExecutionProvider', 'CPUExecutionProvider').
            - 'gpu': Target any accelerated GPU provider available on the host.
            - Full provider name string: e.g., 'CUDAExecutionProvider', 'CPUExecutionProvider'.
            - Explicit provider list: Sequence of provider names or (name, options) tuples.

    Returns:
        list[str | tuple[str, dict[str, Any]]]: Ordered provider list for InferenceSession initialization.

    Raises:
        ValueError: If a string provider or shorthand is unrecognized.
        RuntimeError: If 'cuda' or 'gpu' is requested but no suitable provider is available.
    """
    avail = ort.get_available_providers()

    if providers is None:
        active = [p for p in ACCELERATED_PROVIDERS_PRIORITY if p in avail]
        return [*active, "CPUExecutionProvider"] if active else ["CPUExecutionProvider"]

    if isinstance(providers, str):
        target = providers.lower().strip()
        if target in ("auto", "default"):
            active = [p for p in ACCELERATED_PROVIDERS_PRIORITY if p in avail]
            return [*active, "CPUExecutionProvider"] if active else ["CPUExecutionProvider"]
        if target == "cpu":
            return ["CPUExecutionProvider"]
        if target == "cuda":
            if "CUDAExecutionProvider" not in avail:
                raise RuntimeError(
                    f"CUDA execution was requested, but 'CUDAExecutionProvider' is not available. "
                    f"Available providers: {avail}"
                )
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if target == "gpu":
            active = [p for p in ACCELERATED_PROVIDERS_PRIORITY if p in avail]
            if not active:
                raise RuntimeError(
                    f"GPU execution was requested, but no accelerated provider is available. "
                    f"Available providers: {avail}"
                )
            return [*active, "CPUExecutionProvider"]

        # Case-insensitive match against registered ORT provider names
        matched_provider = next((p for p in avail if p.lower() == target), None)
        if matched_provider is not None:
            return [matched_provider]

        raise ValueError(
            f"Unrecognized execution provider '{providers}'. "
            f"Supported shorthands: 'auto', 'cpu', 'cuda', 'gpu'. "
            f"Available providers on this system: {avail}"
        )

    if isinstance(providers, tuple):
        return [providers]

    return list(providers)


class IOBindingRunner:
    """Manages cross-device zero-copy memory binding for ONNX Runtime inference sessions."""

    def __init__(
        self,
        session: ort.InferenceSession,
        device: str | None = None,
        device_id: int | None = None,
    ) -> None:
        """Initialize IOBindingRunner wrapper around an active ONNX Runtime InferenceSession.

        Args:
            session: Active ONNX Runtime InferenceSession instance.
            device: Target execution device ('cuda', 'cpu'). If None, resolved from active provider.
            device_id: Target GPU device ordinal. If None, resolved from active provider options.
        """
        self.session = session

        self.input_names: list[str] = [inp.name for inp in session.get_inputs()]
        self.output_names: list[str] = [out.name for out in session.get_outputs()]

        active_provider = session.get_providers()[0]

        if device is not None:
            dev = device.lower().strip()
            if dev not in VALID_IO_DEVICES:
                raise ValueError(f"Invalid device '{device}'. Supported devices are: {sorted(VALID_IO_DEVICES)}")
            self.device = dev
        else:
            self.device = _PROVIDER_TO_DEVICE.get(active_provider.lower(), "cpu")

        if device_id is not None:
            self.device_id = int(device_id)
        elif self.device in _DIRECT_PTR_DEVICES:
            prov_opts = session.get_provider_options().get(active_provider, {})
            try:
                self.device_id = int(prov_opts.get("device_id", 0))
            except (ValueError, TypeError):
                self.device_id = 0
        else:
            self.device_id = 0

        self.io_binding: ort.IOBinding = self.session.io_binding()
        self._bound_output_names: list[str] = []
        self._bound_output_targets: dict[str, tuple[str, int]] = {}
        self._outputs_user_bound: bool = False
        self._pinned_inputs: dict[str, Any] = {}
        self._pinned_outputs: dict[str, Any] = {}
        self._last_input_sigs: dict[str, tuple[Any, ...]] | None = None

    @classmethod
    def from_model(
        cls,
        model_path: str | Path | None = None,
        repo_id: str | None = None,
        filename: str | None = None,
        providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
        session_options: ort.SessionOptions | None = None,
        log_severity_level: int | None = None,
        device: str | None = None,
        device_id: int | None = None,
    ) -> IOBindingRunner:
        """Resolve a model path, configure execution providers, and create an IOBindingRunner.

        Args:
            model_path: Local path to model binary.
            repo_id: Remote repository identifier when downloading missing weights.
            filename: Model filename in repository.
            providers: Execution provider shorthand, provider name, or explicit provider list.
            session_options: Custom ONNX Runtime SessionOptions instance.
            log_severity_level: Session logging severity level.
            device: Target execution device ('cuda' or 'cpu'). If None, resolved from active provider.
            device_id: Target GPU device ordinal. If None, resolved from active provider options.

        Returns:
            Initialized IOBindingRunner wrapping the created InferenceSession.
        """
        resolved_path = resolve_model_path(
            model_path=model_path,
            repo_id=repo_id,
            filename=filename,
        )
        resolved_providers = resolve_execution_providers(providers=providers)
        session = create_ort_session(
            model_path=resolved_path,
            providers=resolved_providers,
            session_options=session_options,
            log_severity_level=log_severity_level,
        )
        return cls(session=session, device=device, device_id=device_id)

    def _resolve_device(self, device: str | None) -> str:
        """Resolve and validate memory target device against supported devices."""
        dev = self.device if device is None else str(device).lower().strip()
        if dev not in VALID_IO_DEVICES:
            raise ValueError(f"Invalid device '{device}'. Supported devices are: {sorted(VALID_IO_DEVICES)}")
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

    def spec(self) -> dict[str, Any]:
        """Return model graph input/output specifications and active execution providers."""
        self._require_open()

        def _format_nodes(nodes: list[Any]) -> list[dict[str, Any]]:
            return [
                {
                    "name": node.name,
                    "shape": list(node.shape) if isinstance(node.shape, (list, tuple)) else node.shape,
                    "dtype": node.type,
                }
                for node in nodes
            ]

        return {
            "device": self.device,
            "device_id": self.device_id,
            "providers": list(self.session.get_providers()),
            "inputs": _format_nodes(self.session.get_inputs()),
            "outputs": _format_nodes(self.session.get_outputs()),
        }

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

        dt = as_device_tensor(tensor)

        if dt.ort_value is not None:
            self.io_binding.bind_ortvalue_input(name, dt.ort_value)
            self._pinned_inputs[name] = dt
            return

        if dt.device in _DIRECT_PTR_DEVICES:
            self.io_binding.bind_input(
                name=name,
                device_type=dt.device,
                device_id=dt.device_id,
                element_type=dt.dtype.type,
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
            if not isinstance(buffer, DeviceTensor):
                raise TypeError(
                    f"Unsupported output buffer type: {type(buffer).__name__}. "
                    "Expected DeviceTensor or None."
                )
            if buffer.ort_value is not None:
                resolved_dev = buffer.device if buffer.device in VALID_IO_DEVICES else target_device
                resolved_dev_id = 0 if resolved_dev == "cpu" else buffer.device_id
                self.io_binding.bind_ortvalue_output(name, buffer.ort_value)
            elif buffer.device in _DIRECT_PTR_DEVICES:
                resolved_dev = buffer.device
                resolved_dev_id = buffer.device_id
                self.io_binding.bind_output(
                    name=name,
                    device_type=buffer.device,
                    device_id=buffer.device_id,
                    element_type=buffer.dtype.type,
                    shape=list(buffer.shape),
                    buffer_ptr=buffer.data_ptr(),
                )
            else:
                raise TypeError(
                    f"Unsupported DeviceTensor backing for pre-bound output on device='{buffer.device}'. "
                    f"Expected an OrtValue-backed or direct-pointer-backed ({sorted(_DIRECT_PTR_DEVICES)}) DeviceTensor."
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
            normalized_feed = {name: as_device_tensor(val) for name, val in feed_dict.items()}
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
            out_dict[name] = DeviceTensor.from_ortvalue(val, device_id=out_device_id)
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


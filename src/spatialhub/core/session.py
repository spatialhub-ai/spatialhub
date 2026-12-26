"""Zero-copy ONNX inference sessions with I/O binding and lifecycle management."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from . import loader as _loader
from .loader import ort
from .tensor import DeviceTensor, _ORT_DTYPE_MAP, as_device_tensor

logger = logging.getLogger(__name__)

# Device identifiers supported by ONNX Runtime I/O binding targets
VALID_IO_DEVICES: tuple[str, ...] = ("cpu", "cuda", "dml", "rocm", "cann")
# Only backends with linear virtual device pointers support raw buffer_ptr offset arithmetic
_LINEAR_PTR_DEVICES: frozenset[str] = frozenset(("cuda", "rocm"))

# Map active ORT provider names to OrtDevice names (CoreML/OpenVINO use host-bound execution)
_PROVIDER_DEVICE_MAP: dict[str, str] = {
    "cudaexecutionprovider": "cuda",
    "tensorrtexecutionprovider": "cuda",
    "dmlexecutionprovider": "dml",
    "rocmexecutionprovider": "rocm",
    "migraphxexecutionprovider": "rocm",
    "cannexecutionprovider": "cann",
    "coremlexecutionprovider": "cpu",
    "openvinoexecutionprovider": "cpu",
    "cpuexecutionprovider": "cpu",
}


@dataclass(frozen=True)
class TensorSpec:
    """Metadata describing an ONNX graph input or output tensor.

    Attributes:
        name: ONNX graph tensor node name.
        shape: Declared static integers or dynamic symbolic dimension names.
        dtype: Resolved NumPy dtype, or raw ORT type string for non-numeric tensors.
    """

    name: str
    shape: tuple[int | str, ...]
    dtype: np.dtype | str


def _extract_provider_name(provider: str | tuple[str, dict[str, Any]]) -> str:
    """Return the provider identifier string from a bare name or `(name, options)` pair."""
    return provider[0] if isinstance(provider, tuple) else provider


def create_ort_session(
    model_path: str | Path | bytes,
    providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
    session_options: ort.SessionOptions | None = None,
    log_severity_level: int | None = None,
) -> ort.InferenceSession:
    """Create an ONNX Runtime inference session from a file path or serialized bytes.

    Args:
        model_path: Path to an `.onnx` model file or serialized ONNX protobuf `bytes`.
        providers: Execution provider names or `(name, options)` configurations.
            Defaults to `["CPUExecutionProvider"]` when `None`.
        session_options: Custom `ort.SessionOptions` instance.
        log_severity_level: Session log verbosity level (`0`-`4`) applied when
            `session_options` is not supplied.

    Returns:
        Initialized ONNX Runtime inference session.

    Raises:
        FileNotFoundError: If a path-based `model_path` does not exist on disk.
        TypeError: If `model_path` is not a path string, `Path`, or `bytes`.
    """
    model_source: str | bytes
    if isinstance(model_path, (bytes, bytearray)):
        model_source = bytes(model_path)
    elif isinstance(model_path, (str, Path)):
        path_obj = Path(model_path)
        if not path_obj.exists():
            raise FileNotFoundError(f"Cannot initialize session. File does not exist at: {path_obj}")
        model_source = str(path_obj)
    else:
        raise TypeError(
            f"Expected model_path to be str, Path, or bytes; got {type(model_path).__name__}"
        )

    # Normalize provider input to the sequence shape expected by ort.InferenceSession
    if providers is None:
        execution_providers: list[str | tuple[str, dict[str, Any]]] = ["CPUExecutionProvider"]
    elif isinstance(providers, (str, tuple)):
        execution_providers = [providers]
    else:
        execution_providers = list(providers)

    if session_options is None:
        session_options = ort.SessionOptions()
        if log_severity_level is not None:
            session_options.log_severity_level = log_severity_level

    session = ort.InferenceSession(
        model_source,
        sess_options=session_options,
        providers=execution_providers,
    )

    session_providers = session.get_providers()
    active_provider = session_providers[0] if session_providers else "unknown"
    requested_names = [_extract_provider_name(p) for p in execution_providers]

    # Warn explicitly when ONNX Runtime silently drops down to a different fallback provider
    if active_provider not in requested_names:
        logger.warning("Requested providers %s, but session initialized on '%s'.", requested_names, active_provider)
    else:
        logger.debug("Session initialized on provider: %s", active_provider)

    return session


def _is_raw_device_buffer(value: Any) -> bool:
    """Return True for external device views (e.g. `CudaGLTensor`) exposing pointer metadata."""
    # Duck-typed check avoids importing optional cuda_gl or coupling session execution to NVIDIA APIs
    return (
        not isinstance(value, (DeviceTensor, np.ndarray, ort.OrtValue))
        and callable(getattr(value, "data_ptr", None))
        and hasattr(value, "shape")
        and hasattr(value, "dtype")
        and hasattr(value, "device")
    )


def _find_tensor_spec(specs: tuple[TensorSpec, ...], key: str | int, kind: str) -> TensorSpec:
    """Resolve a `TensorSpec` by positional index or exact tensor name."""
    # Exclude bool because bool subclasses int in Python
    if isinstance(key, int) and not isinstance(key, bool):
        return specs[key]
    if isinstance(key, str):
        for spec in specs:
            if spec.name == key:
                return spec
        raise KeyError(f"Unknown {kind} tensor {key!r}. Available: {[s.name for s in specs]}")
    raise TypeError(f"Tensor lookup key must be str or int, got {type(key).__name__}")


def _parse_tensor_spec(node_arg: Any) -> TensorSpec:
    """Convert an ONNX Runtime `NodeArg` into an immutable `TensorSpec`."""
    raw_type = getattr(node_arg, "type", "")
    dtype: np.dtype | str = _ORT_DTYPE_MAP.get(raw_type, str(raw_type))
    raw_shape = getattr(node_arg, "shape", ()) or ()
    shape = tuple(int(dim) if isinstance(dim, int) else str(dim) for dim in raw_shape)
    return TensorSpec(name=node_arg.name, shape=shape, dtype=dtype)


def _coerce_input_buffer(value: Any) -> Any:
    """Wrap raw inputs in `DeviceTensor` while preserving external device buffers."""
    if _is_raw_device_buffer(value):
        return value
    return as_device_tensor(value)


def _is_ort_session(value: Any) -> bool:
    """Return True for real `ort.InferenceSession` objects or compatible mock sessions."""
    return isinstance(value, ort.InferenceSession) or (
        hasattr(value, "get_inputs")
        and hasattr(value, "get_outputs")
        and hasattr(value, "io_binding")
    )


# Preserve concrete subclass types in `with` across Python <3.11 (`typing.Self` requires 3.11+)
_SessionT = TypeVar("_SessionT", bound="Session")

class Session:
    """Executable ONNX session with zero-copy `DeviceTensor` I/O and lifecycle management.

    Accepts a local `.onnx` path, serialized `bytes` (such as from `GraphBuilder.build`),
    or an already-initialized `ort.InferenceSession`. Uses `session.run()` directly on
    host-bound backends (CPU, CoreML, OpenVINO) when no pre-allocated `out` buffers or
    non-CPU `output_device` targets are requested, and delegates to `ort.IOBinding`
    otherwise.

    Attributes:
        session: Underlying ONNX Runtime `InferenceSession` (or `None` after `close()`).
        inputs: Ordered graph input `TensorSpec` metadata.
        outputs: Ordered graph output `TensorSpec` metadata.
        providers: Active ORT execution providers ordered by priority.
        device: Target ORT device string derived from the primary active provider.
        device_id: Accelerator device ordinal (always `0` on `'cpu'`).
        input_names: Ordered list of graph input node names.
        output_names: Ordered list of graph output node names.
        io_binding: Active `ort.IOBinding` handle (or `None` after `close()`).
    """

    def __init__(
        self,
        source: str | Path | bytes | ort.InferenceSession,
        *,
        providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
        session_options: ort.SessionOptions | None = None,
        log_severity_level: int | None = None,
    ) -> None:
        """Initialize a session from a file path, serialized bytes, or ORT session.

        Args:
            source: Path to an `.onnx` model file, serialized ONNX protobuf `bytes`,
                or an already-initialized `ort.InferenceSession`.
            providers: Execution provider shorthand, provider name, `(name, options)` tuple,
                explicit provider sequence, or `None` for automatic hardware selection.
            session_options: Optional custom `ort.SessionOptions` instance.
            log_severity_level: Session log verbosity level (`0`-`4`) applied when
                `session_options` is not supplied.

        Raises:
            ValueError: If `providers`, `session_options`, or `log_severity_level`
                are passed alongside an already-initialized `ort.InferenceSession`.
            TypeError: If `source` is not a path, `bytes`, or `ort.InferenceSession`.
        """
        if isinstance(source, (str, Path, bytes, bytearray)):
            resolved_providers = _loader.resolve_execution_providers(providers=providers)
            model_src: Path | bytes = Path(source) if isinstance(source, (str, Path)) else bytes(source)
            session = create_ort_session(
                model_path=model_src,
                providers=resolved_providers,
                session_options=session_options,
                log_severity_level=log_severity_level,
            )
        elif _is_ort_session(source):
            if providers is not None or session_options is not None or log_severity_level is not None:
                raise ValueError(
                    "providers, session_options, and log_severity_level cannot be specified "
                    "when wrapping an existing InferenceSession."
                )
            session = source
        else:
            raise TypeError(
                f"Expected model path, bytes, or ort.InferenceSession; got {type(source).__name__}"
            )

        self.session = session

        self.inputs: tuple[TensorSpec, ...] = tuple(_parse_tensor_spec(inp) for inp in session.get_inputs())
        self.outputs: tuple[TensorSpec, ...] = tuple(_parse_tensor_spec(out) for out in session.get_outputs())
        self.providers: tuple[str, ...] = tuple(session.get_providers())

        active_provider = self.providers[0] if self.providers else "CPUExecutionProvider"
        self.device: str = _PROVIDER_DEVICE_MAP.get(active_provider.lower(), "cpu")

        if self.device != "cpu":
            all_opts = session.get_provider_options()
            prov_opts = all_opts.get(active_provider, {}) if isinstance(all_opts, dict) else {}
            # Parse ordinal defensively because ORT exposes option values as strings or ints
            try:
                self.device_id = int(prov_opts.get("device_id", 0)) if isinstance(prov_opts, dict) else 0
            except (ValueError, TypeError):
                self.device_id = 0
        else:
            # Host memory always binds to ordinal 0
            self.device_id = 0

        self.input_names: list[str] = [spec.name for spec in self.inputs]
        self.output_names: list[str] = [spec.name for spec in self.outputs]
        self._input_names_set: frozenset[str] = frozenset(self.input_names)
        self._output_names_set: frozenset[str] = frozenset(self.output_names)

        self.io_binding: ort.IOBinding = self.session.io_binding()
        # Keep bound Python wrappers and staging arrays alive across async ORT execution
        self._pinned_inputs: dict[str, Any] = {}
        self._pinned_outputs: dict[str, Any] = {}
        self._last_output_key: tuple[Any, ...] | None = None

    def input(self, key: str | int = 0) -> TensorSpec:
        """Return an input `TensorSpec` by positional index or tensor name.

        Args:
            key: Zero-based input index (default: `0`) or exact graph input name.

        Returns:
            Matching input specification.
        """
        return _find_tensor_spec(self.inputs, key, "input")

    def output(self, key: str | int = 0) -> TensorSpec:
        """Return an output `TensorSpec` by positional index or tensor name.

        Args:
            key: Zero-based output index (default: `0`) or exact graph output name.

        Returns:
            Matching output specification.
        """
        return _find_tensor_spec(self.outputs, key, "output")

    def _resolve_device(self, device: str | None) -> str:
        """Resolve and validate memory target device against supported ORT devices."""
        dev = self.device if device is None else str(device).lower().strip()
        if dev not in VALID_IO_DEVICES:
            raise ValueError(f"Invalid device '{device}'. Supported devices are: {list(VALID_IO_DEVICES)}")
        return dev

    def _default_device_id(self, device: str) -> int:
        """Return device ordinal for target ORT device, defaulting host memory to `0`."""
        return 0 if device == "cpu" else self.device_id

    def _require_open(self) -> None:
        """Ensure underlying session and `IOBinding` have not been closed."""
        if self.session is None or self.io_binding is None:
            raise RuntimeError(f"{type(self).__name__} session has been closed.")

    def _clear_bindings(self) -> None:
        """Clear active ORT input/output descriptors and release pinned references."""
        if self.io_binding is not None:
            self.io_binding.clear_binding_inputs()
            self.io_binding.clear_binding_outputs()
        self._pinned_inputs.clear()
        self._pinned_outputs.clear()
        self._last_output_key = None

    def _bind_input(self, name: str, dt: Any) -> tuple[Any, ...]:
        """Bind a single input `DeviceTensor` or external device view onto `io_binding`."""
        ov = getattr(dt, "ort_value", None)
        if ov is not None:
            # Fast path: OrtValue already carries ORT device allocation and shape metadata
            self.io_binding.bind_ortvalue_input(name, ov)
            self._pinned_inputs[name] = dt
        elif dt.device == "cpu":
            # Host numpy binding requires a C-contiguous buffer in ORT
            arr = dt.numpy()
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            self.io_binding.bind_cpu_input(name, arr)
            # Hold both wrapper and any contiguous copy alive across async ORT execution
            self._pinned_inputs[name] = (dt, arr)
        elif dt.device in _LINEAR_PTR_DEVICES:
            # Bind sliced DeviceTensors or CudaGLTensor views directly via linear VRAM address
            ptr = dt.data_ptr()
            if not ptr:
                raise ValueError(f"Device tensor for input '{name}' returned null device pointer.")
            self.io_binding.bind_input(
                name=name,
                device_type=dt.device,
                device_id=int(dt.device_id),
                element_type=dt.dtype.type,
                shape=list(dt.shape),
                buffer_ptr=ptr,
            )
            self._pinned_inputs[name] = dt
        else:
            # Non-linear backends (e.g. DirectML opaque D3D12 handles) cannot bind sliced pointers directly
            arr = np.ascontiguousarray(dt.numpy())
            self.io_binding.bind_cpu_input(name, arr)
            self._pinned_inputs[name] = (dt, arr)

        return (dt.shape, dt.dtype.str, dt.device, int(dt.device_id))

    def _bind_output(
        self,
        name: str,
        *,
        buffer: Any | None = None,
        device: str | None = None,
        device_id: int = 0,
    ) -> None:
        """Bind an output tensor destination into a caller buffer or by ORT allocation."""
        if buffer is None:
            target_dev = self._resolve_device(device)
            self.io_binding.bind_output(name, target_dev, int(device_id))
            return

        ov = getattr(buffer, "ort_value", None)
        if ov is not None:
            self.io_binding.bind_ortvalue_output(name, ov)
            self._pinned_outputs[name] = buffer
            return

        if buffer.device in _LINEAR_PTR_DEVICES:
            ptr = buffer.data_ptr()
            if not ptr:
                raise ValueError(f"Output buffer for '{name}' returned null device pointer.")
            self.io_binding.bind_output(
                name=name,
                device_type=buffer.device,
                device_id=int(buffer.device_id),
                element_type=buffer.dtype.type,
                shape=list(buffer.shape),
                buffer_ptr=ptr,
            )
            self._pinned_outputs[name] = buffer
            return

        raise TypeError(
            f"Unsupported output buffer backing for '{name}' on device '{buffer.device}'. "
            "Output buffers must wrap an onnxruntime.OrtValue or reside on a linear-pointer "
            "device ('cuda' or 'rocm')."
        )

    def _validate_feed(self, feed_dict: Mapping[str, Any]) -> dict[str, Any]:
        """Validate input names and coerce values into `DeviceTensor` or raw device buffers."""
        if not isinstance(feed_dict, Mapping):
            raise TypeError(f"feed_dict must be a mapping, got {type(feed_dict).__name__}")

        coerced: dict[str, Any] = {}
        for name, value in feed_dict.items():
            if name not in self._input_names_set:
                raise ValueError(f"Unknown input name '{name}'. Expected one of: {self.input_names}")
            coerced[name] = _coerce_input_buffer(value)
        return coerced

    def _validate_out(self, out: Mapping[str, Any] | None) -> dict[str, Any] | None:
        """Validate optional pre-allocated output destinations."""
        if out is None:
            return None
        if not isinstance(out, Mapping):
            raise TypeError(f"out must be a mapping of output names to buffers, got {type(out).__name__}")

        validated: dict[str, Any] = {}
        for name, buf in out.items():
            if name not in self._output_names_set:
                raise ValueError(f"Unknown output name '{name}'. Expected one of: {self.output_names}")
            if not (isinstance(buf, DeviceTensor) or _is_raw_device_buffer(buf)):
                raise TypeError(
                    f"Invalid output buffer type '{type(buf).__name__}' for '{name}'. Expected DeviceTensor."
                )
            validated[name] = buf
        return validated

    def run(
        self,
        feed_dict: Mapping[str, Any],
        *,
        out: Mapping[str, Any] | None = None,
        output_device: str | None = None,
        sync: bool = False,
        reuse_output_bindings: bool = True,
    ) -> dict[str, DeviceTensor]:
        """Execute inference and return outputs keyed by graph output name.

        Args:
            feed_dict: Mapping of graph input names to `DeviceTensor`, NumPy arrays,
                `ort.OrtValue`, or compatible device views (`CudaGLTensor`).
            out: Optional mapping of output names to pre-allocated destination buffers
                (`DeviceTensor` backed by `OrtValue` or linear-pointer GPU memory, or
                `CudaGLTensor`). Omitted outputs allocate on `output_device`.
            output_device: Target device for ORT-allocated outputs (`'cpu'`, `'cuda'`,
                `'dml'`, `'rocm'`, `'cann'`, or `None` to match `self.device`).
            sync: When `True`, synchronizes output device streams before returning.
            reuse_output_bindings: When `True` (default), skips re-binding outputs when
                output buffer signatures (or input shapes/dtypes/devices for auto outputs)
                match the previous call. Set `False` for data-dependent output shapes.

        Returns:
            Mapping from graph output name to output `DeviceTensor` (or the caller-supplied
            `out` buffer instance when provided).

        Raises:
            RuntimeError: If the session has already been closed.
            ValueError: If input/output names or target device names are invalid.
            TypeError: If `feed_dict` entries or `out` buffers have unsupported types.
        """
        self._require_open()
        target_out_dev = self._resolve_device(output_device)
        target_out_id = self._default_device_id(target_out_dev)
        coerced_feed = self._validate_feed(feed_dict)
        validated_out = self._validate_out(out)

        # Host-bound backends avoid IOBinding setup overhead when outputs stay host NumPy arrays
        if self.device == "cpu" and validated_out is None and target_out_dev == "cpu":
            # Clear prior IOBinding descriptors so prior pinned tensors do not linger across host runs
            if self._last_output_key is not None or self._pinned_inputs or self._pinned_outputs:
                self._clear_bindings()
            numpy_feed: dict[str, np.ndarray] = {}
            for name, buf in coerced_feed.items():
                arr = buf.numpy()
                numpy_feed[name] = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
            raw_outputs = self.session.run(self.output_names, numpy_feed)
            return {
                name: DeviceTensor(np.asarray(arr))
                for name, arr in zip(self.output_names, raw_outputs, strict=True)
            }

        # Always rebind inputs because source pointers or pool slices may change each iteration
        self.io_binding.clear_binding_inputs()
        self._pinned_inputs.clear()
        input_sigs = {name: self._bind_input(name, buf) for name, buf in coerced_feed.items()}
        sig_key = tuple(sorted(input_sigs.items()))

        if validated_out is not None:
            # Include both id(buf) and data_ptr() so replaced objects or shifted pool slices trigger rebinding
            out_sig = tuple(
                (
                    name,
                    id(buf),
                    buf.shape,
                    buf.dtype.str,
                    buf.device,
                    int(buf.device_id),
                    buf.data_ptr() if buf.device in _LINEAR_PTR_DEVICES else 0,
                )
                for name, buf in sorted(validated_out.items())
            )
            # Partial `out` dicts mix fixed buffers with auto outputs whose shapes still track inputs
            has_auto_outputs = len(validated_out) < len(self.output_names)
            output_key: tuple[Any, ...] = (
                "out",
                out_sig,
                target_out_dev,
                target_out_id,
                sig_key if has_auto_outputs else None,
            )
        else:
            output_key = ("auto", target_out_dev, target_out_id, sig_key)

        need_rebind = (not reuse_output_bindings) or (output_key != self._last_output_key)
        if need_rebind:
            # Clear cached key first so a binding error leaves no stale output state behind
            self._last_output_key = None
            self.io_binding.clear_binding_outputs()
            self._pinned_outputs.clear()
            for name in self.output_names:
                buf = validated_out.get(name) if validated_out is not None else None
                self._bind_output(
                    name,
                    buffer=buf,
                    device=target_out_dev,
                    device_id=target_out_id,
                )
            self._last_output_key = output_key

        self.session.run_with_iobinding(self.io_binding)
        if sync:
            self.io_binding.synchronize_outputs()

        raw_ort_outputs = self.io_binding.get_outputs()
        results: dict[str, DeviceTensor] = {}
        for idx, name in enumerate(self.output_names):
            # Return caller-provided buffers directly so view slices and external handles keep their identity
            if validated_out is not None and name in validated_out:
                results[name] = validated_out[name]
            else:
                results[name] = DeviceTensor(raw_ort_outputs[idx], device_id=target_out_id)
        return results

    def close(self) -> None:
        """Release active bindings and the underlying inference session reference.

        Safe to call multiple times; leaves cached `inputs`, `outputs`,
        `providers`, `device`, and `device_id` readable.
        """
        self._clear_bindings()
        self.io_binding = None  # type: ignore[assignment]
        self.session = None  # type: ignore[assignment]

    def __enter__(self: _SessionT) -> _SessionT:
        """Validate session state and enter context manager scope."""
        self._require_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any | None,
    ) -> None:
        """Release bindings and session on context manager exit."""
        self.close()

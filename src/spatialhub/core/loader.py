"""Model weight acquisition and ONNX Runtime execution provider selection."""

from __future__ import annotations

from collections.abc import Sequence
import logging
import mmap
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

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

# Direct GPU backends precede TensorRT so unspecified sessions avoid cold JIT engine compilation stalls
ACCELERATED_PROVIDERS_PRIORITY: tuple[str, ...] = (
    "CUDAExecutionProvider",
    "ROCMExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
    "OpenVINOExecutionProvider",
    "TensorrtExecutionProvider",
    "MIGraphXExecutionProvider",
)

# Short aliases requiring an explicit accelerator check + CPU fallback (handled separately: 'cpu', 'tensorrt', 'gpu')
_PROVIDER_SHORTHANDS: dict[str, str] = {
    "cuda": "CUDAExecutionProvider",
    "dml": "DmlExecutionProvider",
    "directml": "DmlExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
}

_CANONICAL_PROVIDERS: dict[str, str] = {
    name.lower(): name
    for name in (
        *ACCELERATED_PROVIDERS_PRIORITY,
        "CPUExecutionProvider",
        "CANNExecutionProvider",
    )
}


def _get_external_data_filenames(model_path: Path) -> list[str]:
    """Extract referenced external tensor data filenames from a serialized ONNX file.

    Uses read-only memory mapping to scan protobuf `StringStringEntryProto` entries
    whose key equals `'location'` without importing the full `onnx` package.

    Args:
        model_path: Local path to the `.onnx` model binary.

    Returns:
        Unique relative filenames referenced as external tensor data.
    """
    external_files: set[str] = set()

    try:
        if not model_path.exists() or model_path.stat().st_size == 0:
            return []

        # Protobuf wire tag+value for key="location" (field 1 len 8 + field 2 value tag)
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

                    # Decode base-128 protobuf varint length prefix for the value string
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
                        # Guard against truncated or malformed varints in raw binary scans
                        if shift > 64:
                            break

                    end_ptr = ptr + val_len
                    # Skip implausibly long slices so false-positive byte sequences cannot decode arbitrarily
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
    """Resolve a model binary path locally or download it from Hugging Face Hub.

    Checks `model_path` on disk first. If absent and both `repo_id` and
    `filename` are provided, downloads the `.onnx` binary along with any companion
    external tensor data files referenced inside the model protobuf.

    Args:
        model_path: Optional local path to an `.onnx` model binary.
        repo_id: Hugging Face Hub repository identifier used when downloading.
        filename: Model filename within `repo_id`.

    Returns:
        Local path to the resolved `.onnx` model binary.

    Raises:
        FileNotFoundError: If no local file exists and Hub coordinates are incomplete.
        RuntimeError: If downloading from Hugging Face Hub fails.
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

        # Split ONNX models >2GB reference separate weight files that ORT expects alongside the graph
        for companion in _get_external_data_filenames(resolved_path):
            try:
                hf_hub_download(repo_id=repo_id, filename=companion)
                logger.debug("Fetched companion data file: %s", companion)
            except Exception as sidecar_exc:
                # Keep sidecar failures non-fatal here so ORT reports missing weight details if required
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


def _apply_trt_cache_options(
    providers: list[str | tuple[str, dict[str, Any]]],
    trt_cache_dir: str | Path | None,
    trt_fp16: bool,
) -> list[str | tuple[str, dict[str, Any]]]:
    """Attach TensorRT engine cache options to bare `TensorrtExecutionProvider` entries."""
    # Skip creating cache directories when TensorRT is not part of the resolved provider chain
    if trt_cache_dir is None or "TensorrtExecutionProvider" not in providers:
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


def _select_accelerated_providers(
    *,
    require_accelerated: bool,
    trt_cache_dir: str | Path | None,
    trt_fp16: bool,
) -> list[str | tuple[str, dict[str, Any]]]:
    """Build priority-ordered accelerated providers with trailing CPU fallback."""
    available = ort.get_available_providers()
    active_gpu = [p for p in ACCELERATED_PROVIDERS_PRIORITY if p in available]
    if require_accelerated and not active_gpu:
        raise RuntimeError(
            "GPU execution requested via providers='gpu', but no accelerated execution "
            f"providers are available. Installed providers: {available}"
        )
    return _apply_trt_cache_options(
        [*active_gpu, "CPUExecutionProvider"],
        trt_cache_dir,
        trt_fp16,
    )


def resolve_execution_providers(
    providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
    trt_cache_dir: str | Path | None = None,
    trt_fp16: bool = True,
) -> list[str | tuple[str, dict[str, Any]]]:
    """Resolve hardware execution provider targets into an ordered ONNX Runtime provider list.

    Args:
        providers: Hardware shorthand (`'cpu'`, `'cuda'`, `'dml'`, `'directml'`,
            `'rocm'`, `'coreml'`, `'openvino'`, `'tensorrt'`, `'trt'`, `'gpu'`),
            canonical ORT provider string, `(name, options)` tuple, explicit sequence,
            or `None` to select installed accelerators in priority order with CPU fallback.
        trt_cache_dir: Optional directory for persistent TensorRT engine caching.
        trt_fp16: Enable FP16 mode when configuring TensorRT engine caching.

    Returns:
        Ordered provider specifications ready for `onnxruntime.InferenceSession`.

    Raises:
        RuntimeError: If an explicitly requested accelerated backend or `'gpu'`
            target has no matching provider installed.
        ValueError: If `providers` is an unrecognized string.
        TypeError: If `providers` is not a string, tuple, sequence, or `None`.
    """
    if providers is None:
        return _select_accelerated_providers(
            require_accelerated=False,
            trt_cache_dir=trt_cache_dir,
            trt_fp16=trt_fp16,
        )

    if isinstance(providers, tuple):
        return _apply_trt_cache_options([providers], trt_cache_dir, trt_fp16)

    if isinstance(providers, str):
        target = providers.strip().lower()

        if target == "cpu":
            # Avoid querying available GPU backends when CPU execution is explicitly requested
            return ["CPUExecutionProvider"]

        if target == "gpu":
            return _select_accelerated_providers(
                require_accelerated=True,
                trt_cache_dir=trt_cache_dir,
                trt_fp16=trt_fp16,
            )

        if target in ("tensorrt", "trt"):
            available = ort.get_available_providers()
            if "TensorrtExecutionProvider" not in available:
                raise RuntimeError(
                    "Execution provider 'TensorrtExecutionProvider' is not available. "
                    f"Installed providers: {available}"
                )
            resolved: list[str | tuple[str, dict[str, Any]]] = ["TensorrtExecutionProvider"]
            # Prefer CUDA over CPU for ops unsupported by TensorRT
            if "CUDAExecutionProvider" in available:
                resolved.append("CUDAExecutionProvider")
            resolved.append("CPUExecutionProvider")
            return _apply_trt_cache_options(resolved, trt_cache_dir, trt_fp16)

        if target in _PROVIDER_SHORTHANDS:
            matched_provider = _PROVIDER_SHORTHANDS[target]
            available = ort.get_available_providers()
            if matched_provider not in available:
                raise RuntimeError(
                    f"Execution provider '{matched_provider}' is not available. "
                    f"Installed providers: {available}"
                )
            return _apply_trt_cache_options(
                [matched_provider, "CPUExecutionProvider"],
                trt_cache_dir,
                trt_fp16,
            )

        if target in _CANONICAL_PROVIDERS:
            return _apply_trt_cache_options([_CANONICAL_PROVIDERS[target]], trt_cache_dir, trt_fp16)

        raise ValueError(
            f"Unrecognized execution provider '{providers}'. "
            "Supported shorthands: 'cpu', 'cuda', 'dml', 'directml', 'rocm', 'coreml', "
            "'openvino', 'tensorrt', 'trt', 'gpu'. Or pass explicit ONNX Runtime provider "
            "names or ('ProviderName', options_dict) tuples."
        )

    if isinstance(providers, Sequence):
        # Preserve caller-supplied provider ordering while still applying TRT cache settings if unconfigured
        return _apply_trt_cache_options(list(providers), trt_cache_dir, trt_fp16)

    raise TypeError(
        f"Invalid providers type '{type(providers).__name__}'. Expected str, tuple, list, or None."
    )

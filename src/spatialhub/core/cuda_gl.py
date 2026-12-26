"""Lightweight ctypes CUDA-OpenGL buffer interoperability."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
import ctypes
import ctypes.util
import glob
import importlib
import logging
import os
import sys
from typing import Any, Literal

import numpy as np

from .tensor import DeviceTensor

logger = logging.getLogger(__name__)

# cudaMemcpyKind and cudaGraphicsRegisterFlags enum values from driver_types.h
_CUDA_MEMCPY_DEVICE_TO_HOST = 2
_CUDA_MEMCPY_DEVICE_TO_DEVICE = 3
_GL_TEXTURE_2D = 0x0DE1
CudaGLAccess = Literal["read_write", "read_only", "write_discard"]
_ACCESS_FLAGS: dict[CudaGLAccess, int] = {
    "read_write": 0,
    "read_only": 1,
    "write_discard": 2,
}
_MODERNGL_DTYPE_MAP: dict[str, np.dtype] = {
    "f1": np.dtype(np.uint8),
    "u1": np.dtype(np.uint8),
    "f2": np.dtype(np.float16),
    "f4": np.dtype(np.float32),
    "i1": np.dtype(np.int8),
    "i2": np.dtype(np.int16),
    "u2": np.dtype(np.uint16),
    "i4": np.dtype(np.int32),
    "u4": np.dtype(np.uint32),
}

# cache lookup result globally so repeated instantiations avoid repeated library probing
_CUDART_LIB: ctypes.CDLL | None = None
_CUDART_SEARCHED = False


def _configure_cudart(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Bind ctypes argument and return types for required CUDA Runtime symbols."""
    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_void_p = ctypes.c_void_p
    c_void_pp = ctypes.POINTER(ctypes.c_void_p)
    c_size_p = ctypes.POINTER(ctypes.c_size_t)

    lib.cudaGetDeviceCount.argtypes = [c_int_p]
    lib.cudaGetDeviceCount.restype = ctypes.c_int

    lib.cudaSetDevice.argtypes = [ctypes.c_int]
    lib.cudaSetDevice.restype = ctypes.c_int

    lib.cudaGetErrorString.argtypes = [ctypes.c_int]
    lib.cudaGetErrorString.restype = ctypes.c_char_p

    lib.cudaGraphicsGLRegisterBuffer.argtypes = [c_void_pp, ctypes.c_uint, ctypes.c_uint]
    lib.cudaGraphicsGLRegisterBuffer.restype = ctypes.c_int

    lib.cudaGraphicsUnregisterResource.argtypes = [c_void_p]
    lib.cudaGraphicsUnregisterResource.restype = ctypes.c_int

    lib.cudaGraphicsMapResources.argtypes = [ctypes.c_int, c_void_pp, c_void_p]
    lib.cudaGraphicsMapResources.restype = ctypes.c_int

    lib.cudaGraphicsUnmapResources.argtypes = [ctypes.c_int, c_void_pp, c_void_p]
    lib.cudaGraphicsUnmapResources.restype = ctypes.c_int

    lib.cudaGraphicsResourceGetMappedPointer.argtypes = [c_void_pp, c_size_p, c_void_p]
    lib.cudaGraphicsResourceGetMappedPointer.restype = ctypes.c_int

    lib.cudaMemcpy.argtypes = [c_void_p, c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.cudaMemcpy.restype = ctypes.c_int

    lib.cudaMalloc.argtypes = [c_void_pp, ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int

    lib.cudaFree.argtypes = [c_void_p]
    lib.cudaFree.restype = ctypes.c_int

    lib.cudaGraphicsGLRegisterImage.argtypes = [c_void_pp, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
    lib.cudaGraphicsGLRegisterImage.restype = ctypes.c_int

    lib.cudaGraphicsSubResourceGetMappedArray.argtypes = [c_void_pp, c_void_p, ctypes.c_uint, ctypes.c_uint]
    lib.cudaGraphicsSubResourceGetMappedArray.restype = ctypes.c_int

    lib.cudaMemcpy2DFromArray.argtypes = [
        c_void_p,
        ctypes.c_size_t,
        c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.cudaMemcpy2DFromArray.restype = ctypes.c_int

    lib.cudaMemcpy2DToArray.argtypes = [
        c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.cudaMemcpy2DToArray.restype = ctypes.c_int

    return lib


def _discover_cudart_paths() -> list[str]:
    """Collect candidate cudart shared library paths across CUDA_PATH, venv wheels, ORT, and system paths."""
    candidates: list[str] = []
    cuda_home = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    is_windows = sys.platform == "win32"
    package_subdir = "bin" if is_windows else "lib"
    pattern = "cudart64_*.dll" if is_windows else "libcudart.so*"

    if cuda_home:
        search_dirs = ("bin",) if is_windows else ("lib64", "lib")
        for sub in search_dirs:
            # sort descending to prefer the newest versioned library when multiple exist
            candidates.extend(sorted(glob.glob(os.path.join(cuda_home, sub, pattern)), reverse=True))

    # check pip/uv runtime wheel for clean venvs without a system cuda installation
    try:
        nvidia_cuda_runtime = importlib.import_module("nvidia.cuda_runtime")

        for pkg_dir in getattr(nvidia_cuda_runtime, "__path__", []):
            candidates.extend(sorted(glob.glob(os.path.join(pkg_dir, package_subdir, pattern)), reverse=True))
    except ImportError:
        pass

    # fallback to cudart bundled inside onnxruntime-gpu if present
    try:
        import onnxruntime as ort

        ort_capi = os.path.join(os.path.dirname(ort.__file__), "capi")
        ort_pattern = "*cudart*.dll" if is_windows else "libcudart.so*"
        candidates.extend(sorted(glob.glob(os.path.join(ort_capi, ort_pattern)), reverse=True))
    except ImportError:
        pass

    if is_windows:
        candidates.extend(["cudart64_12.dll", "cudart64_110.dll", "cudart64_11.dll"])
    else:
        found = ctypes.util.find_library("cudart")
        if found:
            candidates.append(found)
        candidates.extend(["libcudart.so.12", "libcudart.so.11.0", "libcudart.so"])

    return candidates


def _load_cudart() -> ctypes.CDLL | None:
    """Load and cache the CUDA Runtime library if available on this host."""
    global _CUDART_LIB, _CUDART_SEARCHED
    if _CUDART_SEARCHED:
        return _CUDART_LIB

    _CUDART_SEARCHED = True
    candidates = _discover_cudart_paths()
    for candidate in candidates:
        try:
            lib = ctypes.CDLL(candidate)
            _CUDART_LIB = _configure_cudart(lib)
            logger.debug("Loaded CUDA Runtime library for CUDA-GL interop: %s", candidate)
            return _CUDART_LIB
        except (OSError, AttributeError):
            continue
    logger.warning(
        "CUDA Runtime (cudart) library not found; CUDA-GL interop unavailable. Searched: %s",
        candidates,
    )
    return None


def _raise_on_cuda_error(lib: ctypes.CDLL, status: int, op: str) -> None:
    """Raise RuntimeError with CUDA error string when a cudart call returns non-zero."""
    if status == 0:
        return
    msg_bytes = lib.cudaGetErrorString(status)
    msg = msg_bytes.decode("utf-8", errors="replace") if msg_bytes else "unknown error"
    raise RuntimeError(f"{op} failed with CUDA error {status}: {msg}")


class CudaGLTensor:
    """Non-owning CUDA view over a mapped OpenGL buffer or staging allocation."""

    def __init__(
        self,
        ptr: int,
        shape: tuple[int, ...],
        dtype: np.dtype | type,
        *,
        device_id: int = 0,
        owner: Any | None = None,
        downloader: Any | None = None,
    ) -> None:
        if isinstance(ptr, (bool, np.bool_)) or not isinstance(ptr, (int, np.integer)):
            raise TypeError(f"Pointer address must be an integer, got {type(ptr).__name__}")
        addr = int(ptr)
        if addr <= 0:
            raise ValueError(f"Pointer address must be positive and non-null, got {addr}")
        parsed_shape = tuple(int(dim) for dim in shape)
        if any(dim < 0 for dim in parsed_shape):
            raise ValueError(f"Tensor dimensions must be non-negative, got {parsed_shape}")

        self._ptr = addr
        self._shape = parsed_shape
        self._dtype = np.dtype(dtype)
        self._device_id = int(device_id)
        self._owner = owner
        self._downloader = downloader

    @property
    def shape(self) -> tuple[int, ...]:
        """Tensor dimensions tuple."""
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        """NumPy element data type."""
        return self._dtype

    @property
    def ndim(self) -> int:
        """Number of tensor dimensions."""
        return len(self._shape)

    @property
    def size(self) -> int:
        """Total number of elements."""
        return int(np.prod(self._shape)) if self._shape else 1

    @property
    def nbytes(self) -> int:
        """Total byte size of the mapped view."""
        return self.size * self._dtype.itemsize

    @property
    def device(self) -> str:
        """Memory device identifier (`'cuda'`)."""
        return "cuda"

    @property
    def device_id(self) -> int:
        """CUDA device ordinal."""
        return self._device_id

    @property
    def is_cpu(self) -> bool:
        """False for CUDA-mapped OpenGL storage."""
        return False

    @property
    def is_gpu(self) -> bool:
        """True for CUDA-mapped OpenGL storage."""
        return True

    def data_ptr(self) -> int:
        """Return mapped CUDA device pointer, or raise if released."""
        if self._ptr <= 0:
            raise RuntimeError("Mapped CUDA-GL view has been released.")
        return self._ptr

    def numpy(self) -> np.ndarray:
        """Download mapped CUDA memory to host NumPy array via `cudaMemcpy`."""
        if self._ptr <= 0 or self._downloader is None:
            raise RuntimeError("Cannot materialize released CudaGLTensor to host NumPy array.")
        return self._downloader(self)

    def __array__(self, dtype: np.dtype | None = None, copy: bool | None = None) -> np.ndarray:
        """Support NumPy array conversion while enforcing NumPy 2.0 `copy=False` errors."""
        if copy is False:
            raise ValueError("Unable to avoid copy when converting GPU CudaGLTensor to NumPy array.")
        arr = self.numpy()
        if copy:
            return np.array(arr, dtype=dtype, copy=True)
        return arr.astype(dtype, copy=False) if dtype is not None else arr

    def release(self) -> None:
        """Invalidate pointer reference and release owner handle."""
        self._ptr = 0
        self._owner = None
        self._downloader = None


class _CudaGLResource:
    """Shared lifecycle, mapping, CudaGLTensor view, and host readback base for CUDA-GL resources."""

    def __init__(
        self,
        gl_object: Any,
        *,
        device_id: int = 0,
        access: CudaGLAccess = "read_write",
        label: str = "gl_object",
    ) -> None:
        if access not in _ACCESS_FLAGS:
            raise ValueError(f"Invalid access mode '{access}'. Expected one of: {list(_ACCESS_FLAGS)}")

        glo = getattr(gl_object, "glo", None)
        # exclude bool because bool is a subclass of int in python
        if not isinstance(glo, int) or isinstance(glo, bool) or glo <= 0:
            raise ValueError(f"{label} must expose a positive integer .glo handle, got {glo!r}")

        lib = _load_cudart()
        if lib is None:
            raise RuntimeError("CUDA Runtime (cudart) library is not available for CUDA-GL interop.")

        self._lib = lib
        self._gl_object = gl_object
        self._glo = glo
        self._device_id = int(device_id)
        self._access: CudaGLAccess = access
        self._resource = ctypes.c_void_p()
        self._mapped = False
        self._mapped_ptr = 0
        self._mapped_size = 0

    @property
    def device_id(self) -> int:
        """CUDA device ordinal this resource is registered on."""
        return self._device_id

    @property
    def is_mapped(self) -> bool:
        """Whether the underlying OpenGL resource is currently mapped into CUDA address space."""
        return self._mapped

    def map(self) -> int:
        """Map the registered OpenGL resource into CUDA address space and return a linear device pointer."""
        raise NotImplementedError

    def _before_unmap(self) -> None:
        """Hook for subclasses to flush staging memory before unmapping."""

    def _clear_mapping_state(self) -> None:
        """Reset local mapping descriptors after unmap."""
        self._mapped = False
        self._mapped_ptr = 0
        self._mapped_size = 0

    def _release_staging(self) -> None:
        """Hook for subclasses to free any auxiliary CUDA staging allocations."""

    def unmap(self) -> None:
        """Unmap the OpenGL resource from CUDA so OpenGL shaders can safely access it again."""
        if not self._mapped or self._resource.value is None:
            return
        resource_ptr = ctypes.c_void_p(self._resource.value)
        try:
            _raise_on_cuda_error(self._lib, self._lib.cudaSetDevice(self._device_id), "cudaSetDevice")
            self._before_unmap()
            status = self._lib.cudaGraphicsUnmapResources(1, ctypes.byref(resource_ptr), None)
            _raise_on_cuda_error(self._lib, status, "cudaGraphicsUnmapResources")
        finally:
            # reset local state even if driver unmap fails so caller can recover or release
            self._clear_mapping_state()

    @contextmanager
    def mapped(self) -> Generator[int, None, None]:
        """Context manager mapping the resource on entry and unmapping on exit."""
        already_mapped = self._mapped
        ptr = self.map()
        try:
            yield ptr
        finally:
            # preserve outer mapped state when nested
            if not already_mapped:
                self.unmap()

    @contextmanager
    def mapped_tensor(
        self,
        shape: tuple[int, ...],
        dtype: np.dtype | type,
    ) -> Generator[CudaGLTensor, None, None]:
        """Context manager yielding a mapped CudaGLTensor and releasing/unmapping on exit."""
        already_mapped = self._mapped
        self.map()
        tensor: CudaGLTensor | None = None
        try:
            tensor = self.as_tensor(shape, dtype)
            yield tensor
        finally:
            # invalidate pointer view before unmapping to prevent dangling gpu access
            if tensor is not None:
                tensor.release()
            if not already_mapped:
                self.unmap()

    def _download_to_host(self, tensor: CudaGLTensor) -> np.ndarray:
        """Download a mapped CudaGLTensor view to host memory via cudaMemcpy."""
        if not self._mapped or self._resource.value is None:
            raise RuntimeError(f"Cannot download from an unmapped or released {type(self).__name__}.")
        out = np.empty(tensor.shape, dtype=tensor.dtype)
        if tensor.nbytes > 0:
            _raise_on_cuda_error(self._lib, self._lib.cudaSetDevice(self._device_id), "cudaSetDevice")
            status = self._lib.cudaMemcpy(
                ctypes.c_void_p(out.ctypes.data),
                ctypes.c_void_p(tensor.data_ptr()),
                ctypes.c_size_t(tensor.nbytes),
                ctypes.c_int(_CUDA_MEMCPY_DEVICE_TO_HOST),
            )
            _raise_on_cuda_error(self._lib, status, "cudaMemcpy")
        return out

    def as_tensor(
        self,
        shape: tuple[int, ...],
        dtype: np.dtype | type,
    ) -> CudaGLTensor:
        """Return a non-owning CudaGLTensor view over an already-mapped resource.

        Raises:
            RuntimeError: If the resource is released or not currently mapped.
            ValueError: If the requested view exceeds the mapped byte size.
        """
        if self._resource.value is None:
            raise RuntimeError(f"{type(self).__name__} has been released.")
        if not self._mapped:
            raise RuntimeError(f"{type(self).__name__} must be mapped before creating a CudaGLTensor view.")

        required_bytes = (int(np.prod(shape)) if shape else 1) * np.dtype(dtype).itemsize
        if required_bytes > self._mapped_size:
            raise ValueError(
                f"Requested view size ({required_bytes} bytes) exceeds mapped buffer size ({self._mapped_size} bytes)."
            )
        return CudaGLTensor(
            self._mapped_ptr,
            shape=shape,
            dtype=dtype,
            device_id=self._device_id,
            owner=self,
            downloader=self._download_to_host,
        )

    def _resolve_copy_source(
        self,
        src: DeviceTensor | CudaGLTensor | int,
        nbytes: int | None,
    ) -> tuple[int, int]:
        """Validate source CUDA tensor or raw pointer for device-to-device copy."""
        if self._access == "read_only":
            raise ValueError(f"Cannot copy into a {type(self).__name__} registered with access='read_only'.")
        if isinstance(src, (DeviceTensor, CudaGLTensor)):
            if src.device != "cuda":
                raise ValueError(f"Expected a CUDA tensor source, got device='{src.device}'.")
            if src.device_id != self._device_id:
                raise ValueError(
                    f"Device mismatch: source tensor is on cuda:{src.device_id}, "
                    f"{type(self).__name__} is on cuda:{self._device_id}."
                )
            src_ptr = src.data_ptr()
            copy_bytes = src.nbytes if nbytes is None else int(nbytes)
            if copy_bytes > src.nbytes:
                raise ValueError(
                    f"Copy size ({copy_bytes} bytes) exceeds source tensor size ({src.nbytes} bytes)."
                )
        elif isinstance(src, int) and not isinstance(src, bool):
            if nbytes is None:
                raise ValueError("nbytes must be specified when copying from a raw device pointer.")
            src_ptr = src
            copy_bytes = int(nbytes)
        else:
            raise TypeError(f"Expected DeviceTensor, CudaGLTensor, or int pointer, got {type(src).__name__}")

        if src_ptr <= 0:
            raise ValueError(f"Source device pointer must be positive, got {src_ptr}")
        if copy_bytes < 0:
            raise ValueError(f"copy_bytes must be non-negative, got {copy_bytes}")
        return src_ptr, copy_bytes

    def release(self) -> None:
        """Unmap if needed, unregister the CUDA graphics resource, and free staging memory."""
        if self._resource.value is None:
            self._release_staging()
            self._gl_object = None
            return
        try:
            if self._mapped:
                self.unmap()
        finally:
            try:
                if self._resource.value is not None:
                    # ensure active device matches resource before unregistering on multi-gpu hosts
                    self._lib.cudaSetDevice(self._device_id)
                    self._lib.cudaGraphicsUnregisterResource(self._resource)
                    self._resource = ctypes.c_void_p()
            finally:
                self._release_staging()
                self._gl_object = None

    @staticmethod
    def is_supported(gl_context: Any, device_id: int = 0) -> bool:
        """Return True if OpenGL and CUDA share the same NVIDIA GPU and CUDA-GL interop succeeds."""
        if gl_context is None:
            return False

        # interop requires opengl and cuda to execute on the same nvidia gpu
        vendor = str(getattr(gl_context, "info", {}).get("GL_VENDOR", "")).upper()
        if "NVIDIA" not in vendor:
            logger.debug("CUDA-GL interop disabled: OpenGL vendor '%s' is not NVIDIA.", vendor)
            return False

        lib = _load_cudart()
        if lib is None:
            logger.debug("CUDA-GL interop disabled: cudart library not found.")
            return False

        device_count = ctypes.c_int(0)
        if lib.cudaGetDeviceCount(ctypes.byref(device_count)) != 0 or device_id >= device_count.value or device_id < 0:
            logger.debug("CUDA-GL interop disabled: CUDA device %d unavailable.", device_id)
            return False

        probe_gl_buffer = None
        probe_interop = None
        try:
            probe_gl_buffer = gl_context.buffer(reserve=16)
            probe_interop = CudaGLBuffer(probe_gl_buffer, device_id=device_id)
            with probe_interop.mapped() as ptr:
                return ptr > 0
        except Exception as exc:
            logger.debug("CUDA-GL interop probe failed: %s", exc)
            return False
        finally:
            if probe_interop is not None:
                try:
                    probe_interop.release()
                except Exception:
                    pass
            if probe_gl_buffer is not None:
                try:
                    probe_gl_buffer.release()
                except Exception:
                    pass

    def __enter__(self) -> _CudaGLResource:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any | None,
    ) -> None:
        self.release()

    def __del__(self) -> None:
        # driver calls during interpreter teardown can segfault after gl context destruction
        if sys.is_finalizing():
            return
        try:
            self.release()
        except Exception:
            pass


class CudaGLBuffer(_CudaGLResource):
    """CUDA graphics resource wrapper exposing a ModernGL Buffer as a CUDA device pointer."""

    def __init__(
        self,
        gl_buffer: Any,
        *,
        device_id: int = 0,
        access: CudaGLAccess = "read_write",
    ) -> None:
        """Register an OpenGL buffer object with CUDA for zero-copy device pointer mapping.

        Note:
            If the underlying OpenGL buffer is reallocated via `gl_buffer.orphan()`,
            this CudaGLBuffer must be released and re-created around the new storage.

        Args:
            gl_buffer: ModernGL Buffer instance exposing a positive `.glo` handle.
            device_id: Target CUDA device ordinal.
            access: CUDA access mode ('read_write', 'read_only', or 'write_discard').

        Raises:
            RuntimeError: If cudart cannot be loaded or CUDA registration fails.
            ValueError: If gl_buffer does not expose a valid OpenGL handle or access mode is invalid.
        """
        super().__init__(gl_buffer, device_id=device_id, access=access, label="gl_buffer")
        _raise_on_cuda_error(self._lib, self._lib.cudaSetDevice(self._device_id), "cudaSetDevice")
        status = self._lib.cudaGraphicsGLRegisterBuffer(
            ctypes.byref(self._resource),
            ctypes.c_uint(self._glo),
            ctypes.c_uint(_ACCESS_FLAGS[access]),
        )
        _raise_on_cuda_error(self._lib, status, "cudaGraphicsGLRegisterBuffer")

    @property
    def gl_buffer(self) -> Any:
        """Underlying ModernGL Buffer object."""
        return self._gl_object

    def map(self) -> int:
        """Map the registered OpenGL buffer into CUDA address space and return its device pointer."""
        if self._resource.value is None:
            raise RuntimeError("CudaGLBuffer has been released.")
        if self._mapped:
            return self._mapped_ptr

        _raise_on_cuda_error(self._lib, self._lib.cudaSetDevice(self._device_id), "cudaSetDevice")
        # cudaGraphicsMapResources expects a pointer to an array of handles
        resource_ptr = ctypes.c_void_p(self._resource.value)
        _raise_on_cuda_error(
            self._lib,
            self._lib.cudaGraphicsMapResources(1, ctypes.byref(resource_ptr), None),
            "cudaGraphicsMapResources",
        )

        device_ptr = ctypes.c_void_p()
        mapped_bytes = ctypes.c_size_t()
        try:
            status = self._lib.cudaGraphicsResourceGetMappedPointer(
                ctypes.byref(device_ptr),
                ctypes.byref(mapped_bytes),
                self._resource,
            )
            _raise_on_cuda_error(self._lib, status, "cudaGraphicsResourceGetMappedPointer")
        except Exception:
            # avoid leaving the gl buffer locked in cuda if pointer query fails
            self._lib.cudaGraphicsUnmapResources(1, ctypes.byref(resource_ptr), None)
            raise

        self._mapped = True
        self._mapped_ptr = int(device_ptr.value or 0)
        self._mapped_size = int(mapped_bytes.value)
        return self._mapped_ptr

    def copy_from(self, src: DeviceTensor | CudaGLTensor | int, nbytes: int | None = None) -> None:
        """Copy device memory (cudaMemcpyDeviceToDevice) from a CUDA tensor or pointer into this buffer."""
        src_ptr, copy_bytes = self._resolve_copy_source(src, nbytes)
        already_mapped = self._mapped
        dst_ptr = self.map()
        try:
            if copy_bytes > self._mapped_size:
                raise ValueError(
                    f"Copy size ({copy_bytes} bytes) exceeds mapped buffer size ({self._mapped_size} bytes)."
                )
            if copy_bytes > 0:
                status = self._lib.cudaMemcpy(
                    ctypes.c_void_p(dst_ptr),
                    ctypes.c_void_p(src_ptr),
                    ctypes.c_size_t(copy_bytes),
                    ctypes.c_int(_CUDA_MEMCPY_DEVICE_TO_DEVICE),
                )
                _raise_on_cuda_error(self._lib, status, "cudaMemcpy")
        finally:
            if not already_mapped:
                self.unmap()

class CudaGLTexture(_CudaGLResource):
    """CUDA graphics resource wrapper exposing a 2D ModernGL Texture as a linear CUDA DeviceTensor."""

    def __init__(
        self,
        gl_texture: Any,
        *,
        device_id: int = 0,
        access: CudaGLAccess = "read_write",
    ) -> None:
        """Register a 2D OpenGL texture with CUDA via cudaGraphicsGLRegisterImage and a linear staging buffer.

        Note:
            Because OpenGL textures map to tiled CUDA arrays while ONNX Runtime requires
            linear device pointers, this wrapper maintains a reusable GPU-resident linear
            staging buffer synced via cudaMemcpy2DFromArray / cudaMemcpy2DToArray on map/unmap.

        Args:
            gl_texture: ModernGL Texture instance exposing `.glo`, `.width`, `.height`, `.components`, and `.dtype`.
            device_id: Target CUDA device ordinal.
            access: CUDA access mode ('read_write', 'read_only', or 'write_discard').

        Raises:
            RuntimeError: If cudart cannot be loaded, registration fails, or staging allocation fails.
            ValueError: If gl_texture metadata or access mode is invalid.
        """
        width = getattr(gl_texture, "width", None)
        height = getattr(gl_texture, "height", None)
        components = getattr(gl_texture, "components", None)
        gl_dtype = getattr(gl_texture, "dtype", None)
        if not isinstance(width, int) or width <= 0 or not isinstance(height, int) or height <= 0:
            raise ValueError(f"gl_texture must have positive integer width/height, got {width!r}x{height!r}")
        if not isinstance(components, int) or components <= 0:
            raise ValueError(f"gl_texture must have positive integer components, got {components!r}")
        np_dtype = _MODERNGL_DTYPE_MAP.get(str(gl_dtype))
        if np_dtype is None:
            raise ValueError(
                f"Unsupported gl_texture dtype {gl_dtype!r}. Expected one of: {list(_MODERNGL_DTYPE_MAP)}"
            )

        super().__init__(gl_texture, device_id=device_id, access=access, label="gl_texture")
        self._width = width
        self._height = height
        self._components = components
        self._dtype = np_dtype
        self._row_bytes = width * components * np_dtype.itemsize
        self._total_bytes = self._row_bytes * height
        self._linear_ptr = 0
        self._mapped_array = ctypes.c_void_p()
        self._write_back_on_unmap = False

        _raise_on_cuda_error(self._lib, self._lib.cudaSetDevice(self._device_id), "cudaSetDevice")
        status = self._lib.cudaGraphicsGLRegisterImage(
            ctypes.byref(self._resource),
            ctypes.c_uint(self._glo),
            ctypes.c_uint(_GL_TEXTURE_2D),
            ctypes.c_uint(_ACCESS_FLAGS[access]),
        )
        _raise_on_cuda_error(self._lib, status, "cudaGraphicsGLRegisterImage")

        staging_ptr = ctypes.c_void_p()
        try:
            alloc_status = self._lib.cudaMalloc(ctypes.byref(staging_ptr), ctypes.c_size_t(self._total_bytes))
            _raise_on_cuda_error(self._lib, alloc_status, "cudaMalloc")
        except Exception:
            self._lib.cudaGraphicsUnregisterResource(self._resource)
            self._resource = ctypes.c_void_p()
            raise
        self._linear_ptr = int(staging_ptr.value or 0)

    @property
    def gl_texture(self) -> Any:
        """Underlying ModernGL Texture object."""
        return self._gl_object

    @property
    def shape(self) -> tuple[int, int, int]:
        """Texture tensor shape in (height, width, components) order."""
        return (self._height, self._width, self._components)

    @property
    def dtype(self) -> np.dtype:
        """NumPy element dtype corresponding to the OpenGL texture format."""
        return self._dtype

    @property
    def nbytes(self) -> int:
        """Total texture byte size."""
        return self._total_bytes

    def _clear_mapping_state(self) -> None:
        self._mapped_array = ctypes.c_void_p()
        self._write_back_on_unmap = False
        super()._clear_mapping_state()

    def _release_staging(self) -> None:
        if self._linear_ptr:
            self._lib.cudaSetDevice(self._device_id)
            self._lib.cudaFree(ctypes.c_void_p(self._linear_ptr))
            self._linear_ptr = 0

    def map(self) -> int:
        """Map the registered OpenGL texture and return the linear CUDA staging pointer."""
        if self._resource.value is None:
            raise RuntimeError("CudaGLTexture has been released.")
        if self._mapped:
            return self._mapped_ptr

        _raise_on_cuda_error(self._lib, self._lib.cudaSetDevice(self._device_id), "cudaSetDevice")
        resource_ptr = ctypes.c_void_p(self._resource.value)
        _raise_on_cuda_error(
            self._lib,
            self._lib.cudaGraphicsMapResources(1, ctypes.byref(resource_ptr), None),
            "cudaGraphicsMapResources",
        )

        mapped_array = ctypes.c_void_p()
        try:
            status = self._lib.cudaGraphicsSubResourceGetMappedArray(
                ctypes.byref(mapped_array),
                self._resource,
                ctypes.c_uint(0),
                ctypes.c_uint(0),
            )
            _raise_on_cuda_error(self._lib, status, "cudaGraphicsSubResourceGetMappedArray")
            if self._access != "write_discard" and self._total_bytes > 0:
                copy_status = self._lib.cudaMemcpy2DFromArray(
                    ctypes.c_void_p(self._linear_ptr),
                    ctypes.c_size_t(self._row_bytes),
                    mapped_array,
                    ctypes.c_size_t(0),
                    ctypes.c_size_t(0),
                    ctypes.c_size_t(self._row_bytes),
                    ctypes.c_size_t(self._height),
                    ctypes.c_int(_CUDA_MEMCPY_DEVICE_TO_DEVICE),
                )
                _raise_on_cuda_error(self._lib, copy_status, "cudaMemcpy2DFromArray")
        except Exception:
            self._lib.cudaGraphicsUnmapResources(1, ctypes.byref(resource_ptr), None)
            raise

        self._mapped_array = mapped_array
        self._mapped = True
        self._mapped_ptr = self._linear_ptr
        self._mapped_size = self._total_bytes
        self._write_back_on_unmap = self._access != "read_only"
        return self._mapped_ptr

    def _before_unmap(self) -> None:
        if self._write_back_on_unmap and self._mapped_array.value and self._total_bytes > 0:
            status = self._lib.cudaMemcpy2DToArray(
                self._mapped_array,
                ctypes.c_size_t(0),
                ctypes.c_size_t(0),
                ctypes.c_void_p(self._linear_ptr),
                ctypes.c_size_t(self._row_bytes),
                ctypes.c_size_t(self._row_bytes),
                ctypes.c_size_t(self._height),
                ctypes.c_int(_CUDA_MEMCPY_DEVICE_TO_DEVICE),
            )
            _raise_on_cuda_error(self._lib, status, "cudaMemcpy2DToArray")

    def as_tensor(
        self,
        shape: tuple[int, ...] | None = None,
        dtype: np.dtype | type | None = None,
    ) -> CudaGLTensor:
        """Return a non-owning CudaGLTensor view over the mapped linear staging buffer."""
        resolved_shape = self.shape if shape is None else shape
        resolved_dtype = self._dtype if dtype is None else dtype
        return super().as_tensor(resolved_shape, resolved_dtype)

    @contextmanager
    def mapped_tensor(
        self,
        shape: tuple[int, ...] | None = None,
        dtype: np.dtype | type | None = None,
    ) -> Generator[CudaGLTensor, None, None]:
        """Context manager yielding a mapped CudaGLTensor for the texture and unmapping on exit."""
        resolved_shape = self.shape if shape is None else shape
        resolved_dtype = self._dtype if dtype is None else dtype
        with super().mapped_tensor(resolved_shape, resolved_dtype) as tensor:
            yield tensor

    def copy_from(self, src: DeviceTensor | CudaGLTensor | int, nbytes: int | None = None) -> None:
        """Copy linear CUDA device memory directly into this OpenGL texture via cudaMemcpy2DToArray."""
        src_ptr, copy_bytes = self._resolve_copy_source(src, nbytes)
        if copy_bytes > self._total_bytes:
            raise ValueError(
                f"Copy size ({copy_bytes} bytes) exceeds texture size ({self._total_bytes} bytes)."
            )
        already_mapped = self._mapped
        self.map()
        try:
            if copy_bytes > 0:
                if not already_mapped and copy_bytes == self._total_bytes:
                    # bypass staging buffer when updating the whole texture in one shot
                    status = self._lib.cudaMemcpy2DToArray(
                        self._mapped_array,
                        ctypes.c_size_t(0),
                        ctypes.c_size_t(0),
                        ctypes.c_void_p(src_ptr),
                        ctypes.c_size_t(self._row_bytes),
                        ctypes.c_size_t(self._row_bytes),
                        ctypes.c_size_t(self._height),
                        ctypes.c_int(_CUDA_MEMCPY_DEVICE_TO_DEVICE),
                    )
                    _raise_on_cuda_error(self._lib, status, "cudaMemcpy2DToArray")
                    self._write_back_on_unmap = False
                else:
                    status = self._lib.cudaMemcpy(
                        ctypes.c_void_p(self._linear_ptr),
                        ctypes.c_void_p(src_ptr),
                        ctypes.c_size_t(copy_bytes),
                        ctypes.c_int(_CUDA_MEMCPY_DEVICE_TO_DEVICE),
                    )
                    _raise_on_cuda_error(self._lib, status, "cudaMemcpy")
                    self._write_back_on_unmap = True
        finally:
            if not already_mapped:
                self.unmap()


def write_gl_buffer(
    gl_buffer: Any,
    tensor: DeviceTensor | CudaGLTensor,
    *,
    interop: CudaGLBuffer | None = None,
) -> None:
    """Upload a tensor to a ModernGL Buffer using CUDA-GL interop when available, else host write."""
    if interop is not None and tensor.device == "cuda":
        interop.copy_from(tensor)
        return
    host_arr = np.ascontiguousarray(tensor.numpy())
    gl_buffer.write(host_arr.tobytes())


__all__ = [
    "CudaGLBuffer",
    "CudaGLTensor",
    "CudaGLTexture",
    "write_gl_buffer",
]

"""Unified device-resident tensor container for cross-backend SpatialHub pipelines."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np

import onnxruntime as ort

MemoryFormat = Literal["generic", "hw", "hwc", "chw", "nhwc", "nchw"]

_UNSQUEEZE_FORMAT_MAP: dict[MemoryFormat, MemoryFormat] = {
    "chw": "nchw",
    "hwc": "nhwc",
}

_SQUEEZE_FORMAT_MAP: dict[MemoryFormat, MemoryFormat] = {
    "nchw": "chw",
    "nhwc": "hwc",
}

_ORT_DTYPE_MAP: dict[str, np.dtype] = {
    "tensor(float)": np.dtype(np.float32),
    "tensor(float16)": np.dtype(np.float16),
    "tensor(double)": np.dtype(np.float64),
    "tensor(uint8)": np.dtype(np.uint8),
    "tensor(int8)": np.dtype(np.int8),
    "tensor(uint16)": np.dtype(np.uint16),
    "tensor(int16)": np.dtype(np.int16),
    "tensor(int32)": np.dtype(np.int32),
    "tensor(uint32)": np.dtype(np.uint32),
    "tensor(int64)": np.dtype(np.int64),
    "tensor(uint64)": np.dtype(np.uint64),
    "tensor(bool)": np.dtype(np.bool_),
}


class DeviceTensor:
    """Unified buffer wrapper over host NumPy arrays, ORT OrtValues, OpenGL handles, and vendor buffers."""

    def __init__(
        self,
        *,
        shape: tuple[int, ...],
        dtype: np.dtype | type,
        device: str,
        device_id: int = 0,
        memory_format: MemoryFormat = "generic",
        host_array: np.ndarray | None = None,
        ort_value: ort.OrtValue | None = None,
        gl_handle: Any | None = None,
        raw_ptr: int = 0,
        byte_offset: int = 0,
        vendor_handle: Any | None = None,
        owner: Any | None = None,
        owns_handle: bool = False,
        host_downloader: Callable[[DeviceTensor], np.ndarray] | None = None,
    ) -> None:
        """Initialize a DeviceTensor descriptor around host or device storage.

        Args:
            shape: Tensor dimensions tuple.
            dtype: Element NumPy data type.
            device: Memory device identifier ('cpu', 'cuda', 'rocm', 'dml', 'gl', etc.).
            device_id: Accelerator device ordinal (default: 0).
            memory_format: Layout descriptor tag (default: 'generic').
            host_array: Host NumPy backing array when device is 'cpu'.
            ort_value: ONNX Runtime OrtValue handle.
            gl_handle: ModernGL Texture or Buffer handle.
            raw_ptr: Base linear memory pointer address.
            byte_offset: Byte offset from the base storage pointer for views.
            vendor_handle: Optional opaque vendor memory handle.
            owner: Owning object kept alive as long as this tensor view exists.
            owns_handle: Whether release() should destroy gl_handle.
            host_downloader: Optional callback materializing a host array via
                tensor.data_ptr(), tensor.shape, and tensor.dtype.

        Raises:
            ValueError: If any shape dimension is negative.
        """
        parsed_shape = tuple(int(dim) for dim in shape)
        if any(dim < 0 for dim in parsed_shape):
            raise ValueError(f"Tensor dimensions must be non-negative, got {parsed_shape}")

        self._shape = parsed_shape
        self._dtype = np.dtype(dtype)
        self._device = str(device).lower().strip()
        self._device_id = int(device_id)
        self._memory_format: MemoryFormat = memory_format

        # Reserve _host strictly for CPU-native tensors so GPU tensors never serve stale cached frames.
        self._host = host_array if self._device == "cpu" else None
        self._ort_value = ort_value
        self._gl_handle = gl_handle
        self._raw_ptr = int(raw_ptr)
        self._byte_offset = int(byte_offset)
        self._vendor_handle = vendor_handle
        self._owner = owner
        self._owns_handle = bool(owns_handle)
        self._host_downloader = host_downloader

    @classmethod
    def from_numpy(
        cls,
        array: np.ndarray,
        *,
        copy: bool = False,
        memory_format: MemoryFormat = "generic",
    ) -> DeviceTensor:
        """Wrap a host NumPy array."""
        arr = np.array(array, copy=True) if copy else np.asarray(array)
        return cls(
            shape=arr.shape,
            dtype=arr.dtype,
            device="cpu",
            device_id=0,
            memory_format=memory_format,
            host_array=arr,
        )

    @classmethod
    def from_ortvalue(
        cls,
        ort_value: ort.OrtValue,
        *,
        device_id: int = 0,
        memory_format: MemoryFormat = "generic",
    ) -> DeviceTensor:
        """Wrap an ONNX Runtime OrtValue without copying."""
        if not ort_value.is_tensor():
            raise TypeError("DeviceTensor.from_ortvalue only supports dense tensor OrtValues.")
        dtype = _ORT_DTYPE_MAP.get(ort_value.data_type())
        if dtype is None:
            raise TypeError(f"Unsupported OrtValue element type: {ort_value.data_type()}")
        dev_name = ort_value.device_name().lower()
        host_arr = ort_value.numpy() if dev_name == "cpu" else None
        return cls(
            shape=tuple(ort_value.shape()),
            dtype=dtype,
            device=dev_name,
            device_id=device_id,
            memory_format=memory_format,
            host_array=host_arr,
            ort_value=ort_value,
        )

    @classmethod
    def from_gl(
        cls,
        gl_handle: Any,
        shape: tuple[int, ...],
        dtype: np.dtype | type,
        *,
        memory_format: MemoryFormat = "hwc",
        owns_handle: bool = False,
        owner: Any | None = None,
    ) -> DeviceTensor:
        """Wrap a ModernGL Texture or Buffer."""
        return cls(
            shape=shape,
            dtype=dtype,
            device="gl",
            device_id=0,
            memory_format=memory_format,
            gl_handle=gl_handle,
            owns_handle=owns_handle,
            owner=owner,
        )

    @classmethod
    def from_pointer(
        cls,
        ptr: int,
        shape: tuple[int, ...],
        dtype: np.dtype | type,
        *,
        device: str = "cuda",
        device_id: int = 0,
        memory_format: MemoryFormat = "nchw",
        owner: Any | None = None,
        host_downloader: Callable[[DeviceTensor], np.ndarray] | None = None,
    ) -> DeviceTensor:
        """Wrap a raw device memory pointer while pinning its owning resource.

        Args:
            ptr: Non-null device memory address.
            shape: Tensor shape tuple.
            dtype: Element data type.
            device: Target memory device identifier.
            device_id: Device ordinal.
            memory_format: Layout descriptor tag.
            owner: Optional owning object kept alive with this view.
            host_downloader: Optional callback downloading host array from
                tensor.data_ptr(), tensor.shape, and tensor.dtype.

        Raises:
            TypeError: If ptr is boolean or non-integer.
            ValueError: If ptr is non-positive.
        """
        if isinstance(ptr, (bool, np.bool_)):
            raise TypeError(f"Pointer address must be an integer, got {type(ptr).__name__}")
        addr = int(ptr)
        if addr <= 0:
            raise ValueError(f"Pointer address must be positive and non-null, got {addr}")
        return cls(
            shape=shape,
            dtype=dtype,
            device=device,
            device_id=device_id,
            memory_format=memory_format,
            raw_ptr=addr,
            owner=owner,
            host_downloader=host_downloader,
        )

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
        """Total byte size of the tensor view."""
        return self.size * self._dtype.itemsize

    @property
    def byte_offset(self) -> int:
        """Byte offset into the underlying linear storage."""
        return self._byte_offset

    @property
    def device(self) -> str:
        """Memory device identifier ('cpu', 'cuda', 'rocm', 'dml', 'gl', etc.)."""
        return self._device

    @property
    def device_id(self) -> int:
        """Device ordinal."""
        return self._device_id

    @property
    def memory_format(self) -> MemoryFormat:
        """Dimension layout tag."""
        return self._memory_format

    @property
    def is_cpu(self) -> bool:
        """Whether storage resides in host CPU memory."""
        return self._device == "cpu"

    @property
    def is_gpu(self) -> bool:
        """Whether storage resides in non-CPU accelerator/graphics memory."""
        return self._device != "cpu"

    @property
    def is_contiguous_view(self) -> bool:
        """Whether underlying view storage is C-contiguous."""
        if self._host is not None:
            return bool(self._host.flags["C_CONTIGUOUS"])
        return True

    def __len__(self) -> int:
        if not self._shape:
            raise TypeError("len() of unsized DeviceTensor")
        return self._shape[0]

    def _linear_view(
        self,
        new_shape: tuple[int, ...],
        byte_offset: int,
        memory_format: MemoryFormat | None = None,
    ) -> DeviceTensor:
        """Create a view descriptor sharing underlying linear storage."""
        return DeviceTensor(
            shape=new_shape,
            dtype=self._dtype,
            device=self._device,
            device_id=self._device_id,
            memory_format=memory_format or self._memory_format,
            ort_value=self._ort_value,
            raw_ptr=self._raw_ptr,
            byte_offset=byte_offset,
            vendor_handle=self._vendor_handle,
            owner=self._owner if self._owner is not None else self,
            host_downloader=self._host_downloader,
        )

    def view(self, new_shape: tuple[int, ...], *, memory_format: MemoryFormat | None = None) -> DeviceTensor:
        """Return a reshaped zero-copy view over C-contiguous underlying storage.

        Raises:
            ValueError: If element counts mismatch or host storage is non-contiguous.
            RuntimeError: If backed by a non-linear OpenGL handle or released storage.
        """
        if int(np.prod(new_shape)) != self.size:
            raise ValueError(f"Cannot reshape tensor of size {self.size} into {new_shape}")
        if self._gl_handle is not None:
            raise RuntimeError("Reshape view is not supported directly on OpenGL Texture/Buffer handles.")
        if self._host is not None:
            if not self.is_contiguous_view:
                raise ValueError("Zero-copy view() requires a C-contiguous host array.")
            return DeviceTensor.from_numpy(
                self._host.reshape(new_shape),
                memory_format=memory_format or self._memory_format,
            )
        if self._ort_value is None and not self._raw_ptr and self._vendor_handle is None:
            raise RuntimeError("Cannot create view over released or unbacked DeviceTensor.")
        return self._linear_view(new_shape, self._byte_offset, memory_format=memory_format)

    def _resolve_slice_memory_format(self, new_ndim: int, dropped_leading: bool) -> MemoryFormat:
        """Update memory_format consistently across rank-preserving and rank-reducing indexing."""
        if new_ndim == self.ndim:
            return self._memory_format
        if dropped_leading and new_ndim == self.ndim - 1:
            return _SQUEEZE_FORMAT_MAP.get(self._memory_format, "generic")
        return "generic"

    def unsqueeze_batch(self) -> DeviceTensor:
        """Promote leading dimension without copying and update memory_format."""
        next_fmt = _UNSQUEEZE_FORMAT_MAP.get(self._memory_format, "generic")
        return self.view((1, *self._shape), memory_format=next_fmt)

    def squeeze_batch(self) -> DeviceTensor:
        """Drop a leading singleton batch dimension without copying and update memory_format."""
        if self.ndim <= 1 or self._shape[0] != 1:
            return self
        next_fmt = _SQUEEZE_FORMAT_MAP.get(self._memory_format, "generic")
        return self.view(self._shape[1:], memory_format=next_fmt)

    def __getitem__(self, index: int | slice | np.ndarray) -> DeviceTensor:
        """Slice along leading dimension; keeps integer and unit-step slices zero-copy on linear GPU buffers."""
        is_leading_int = isinstance(index, (int, np.integer)) and not isinstance(index, (bool, np.bool_))

        if self._host is not None:
            sliced = self._host[index]
            fmt = self._resolve_slice_memory_format(sliced.ndim, dropped_leading=is_leading_int)
            return DeviceTensor.from_numpy(sliced, memory_format=fmt)

        if not self._shape or self._gl_handle is not None:
            sliced = self.numpy()[index]
            fmt = self._resolve_slice_memory_format(sliced.ndim, dropped_leading=is_leading_int)
            return DeviceTensor.from_numpy(sliced, memory_format=fmt)

        if is_leading_int:
            idx = int(index)
            if idx < 0:
                idx += self._shape[0]
            if idx < 0 or idx >= self._shape[0]:
                raise IndexError(f"Index {index} out of bounds for axis 0 with size {self._shape[0]}")
            stride_elems = int(np.prod(self._shape[1:])) if len(self._shape) > 1 else 1
            fmt = self._resolve_slice_memory_format(len(self._shape) - 1, dropped_leading=True)
            return self._linear_view(
                self._shape[1:],
                self._byte_offset + idx * stride_elems * self._dtype.itemsize,
                memory_format=fmt,
            )

        if isinstance(index, slice) and (index.step is None or index.step == 1):
            start, stop, _ = index.indices(self._shape[0])
            new_batch = max(0, stop - start)
            stride_elems = int(np.prod(self._shape[1:])) if len(self._shape) > 1 else 1
            return self._linear_view(
                (new_batch, *self._shape[1:]),
                self._byte_offset + start * stride_elems * self._dtype.itemsize,
                memory_format=self._memory_format,
            )

        sliced = self.numpy()[index]
        fmt = self._resolve_slice_memory_format(sliced.ndim, dropped_leading=False)
        return DeviceTensor.from_numpy(sliced, memory_format=fmt)

    def data_ptr(self) -> int:
        """Return raw linear memory pointer (plus view offset), or raise if unavailable."""
        if self._raw_ptr:
            return self._raw_ptr + self._byte_offset
        if self._ort_value is not None:
            return int(self._ort_value.data_ptr()) + self._byte_offset
        if self._host is not None:
            arr = np.ascontiguousarray(self._host)
            self._host = arr
            return int(arr.ctypes.data)
        raise RuntimeError(f"No linear memory pointer available for device='{self._device}'.")

    @property
    def ort_value(self) -> ort.OrtValue | None:
        """Underlying OrtValue when backed directly without slice or reshape offset."""
        if (
            self._ort_value is not None
            and self._byte_offset == 0
            and self._shape == tuple(self._ort_value.shape())
        ):
            return self._ort_value
        return None

    @property
    def gl_handle(self) -> Any | None:
        """Underlying ModernGL Texture or Buffer handle, if GL-backed."""
        return self._gl_handle

    def numpy(self) -> np.ndarray:
        """Return host NumPy array; downloads lazily without caching when stored on GPU."""
        if self._host is not None:
            return self._host

        if self._ort_value is not None:
            arr = self._ort_value.numpy()
            if self._byte_offset == 0 and self._shape == arr.shape:
                return arr
            flat = arr.reshape(-1).view(np.uint8)
            sliced = flat[self._byte_offset : self._byte_offset + self.nbytes]
            return sliced.view(self._dtype).reshape(self._shape)

        if self._gl_handle is not None:
            gl_type = type(self._gl_handle).__name__
            if gl_type == "Buffer":
                out = np.empty(self._shape, dtype=self._dtype)
                self._gl_handle.read_into(out, size=self.nbytes)
                return out
            if gl_type == "Texture":
                out = np.empty(self._shape, dtype=self._dtype)
                self._gl_handle.read_into(out, alignment=1)
                return out
            if hasattr(self._gl_handle, "read"):
                raw = self._gl_handle.read()
                return np.frombuffer(raw, dtype=self._dtype).reshape(self._shape)
            raise TypeError(f"Unsupported OpenGL handle type: {gl_type}")

        if self._host_downloader is not None:
            return self._host_downloader(self)

        raise RuntimeError(f"Cannot materialize DeviceTensor on device='{self._device}' to host NumPy array.")

    def __array__(self, dtype: np.dtype | None = None, copy: bool | None = None) -> np.ndarray:
        """Allow NumPy interoperability while honoring NumPy 2.0 copy semantics."""
        if copy is False:
            if self.is_gpu:
                raise ValueError("Unable to avoid copy when converting GPU DeviceTensor to NumPy array.")
            if dtype is not None and np.dtype(dtype) != self._dtype:
                raise ValueError(
                    f"Unable to avoid copy when casting DeviceTensor from {self._dtype} to {np.dtype(dtype)}."
                )
        arr = self.numpy()
        if copy:
            return np.array(arr, dtype=dtype, copy=True)
        return arr.astype(dtype, copy=False) if dtype is not None else arr

    def cpu(self) -> DeviceTensor:
        """Return a host CPU-backed DeviceTensor (zero-copy if already on CPU)."""
        if self._device == "cpu":
            return self
        return DeviceTensor.from_numpy(self.numpy(), memory_format=self._memory_format)

    def release(self) -> None:
        """Release owned resources and clear all backing references and pointers."""
        if self._owns_handle and self._gl_handle is not None and hasattr(self._gl_handle, "release"):
            self._gl_handle.release()
        self._gl_handle = None
        self._vendor_handle = None
        self._ort_value = None
        self._host = None
        self._owner = None
        self._owns_handle = False
        self._raw_ptr = 0
        self._byte_offset = 0
        self._host_downloader = None


def as_device_tensor(
    data: DeviceTensor | np.ndarray | ort.OrtValue,
    *,
    memory_format: MemoryFormat = "generic",
) -> DeviceTensor:
    """Wrap a NumPy array or OrtValue into a DeviceTensor, returning existing instances unchanged."""
    if isinstance(data, DeviceTensor):
        return data
    if isinstance(data, np.ndarray):
        return DeviceTensor.from_numpy(data, memory_format=memory_format)
    if isinstance(data, ort.OrtValue):
        return DeviceTensor.from_ortvalue(data, memory_format=memory_format)
    raise TypeError(f"Expected DeviceTensor, np.ndarray, or ort.OrtValue, got {type(data).__name__}")


def as_numpy(data: DeviceTensor | np.ndarray | ort.OrtValue | None) -> np.ndarray | None:
    """Materialize a DeviceTensor or OrtValue to a NumPy array, leaving arrays and None unchanged."""
    if data is None or isinstance(data, np.ndarray):
        return data
    if isinstance(data, (DeviceTensor, ort.OrtValue)):
        return data.numpy()
    raise TypeError(f"Expected DeviceTensor, np.ndarray, ort.OrtValue, or None, got {type(data).__name__}")

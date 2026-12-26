"""Unified device-resident tensor container for cross-backend SpatialHub pipelines."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort

# Map ONNX Runtime element type strings to concrete NumPy dtypes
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
    """Linear tensor wrapper over host NumPy arrays and ONNX Runtime OrtValues."""

    def __init__(self, data: np.ndarray | ort.OrtValue, *, device_id: int = 0) -> None:
        """Wrap a NumPy array or dense ONNX Runtime `OrtValue` without copying.

        Args:
            data: Host `np.ndarray` or dense tensor `ort.OrtValue`.
            device_id: Accelerator device ordinal when wrapping a non-CPU `OrtValue`.

        Raises:
            TypeError: If `data` is unsupported or `OrtValue` holds a sparse/unsupported type.
        """
        if isinstance(data, np.ndarray):
            self._shape: tuple[int, ...] = data.shape
            self._dtype: np.dtype = data.dtype
            self._device: str = "cpu"
            self._device_id: int = 0
            self._host: np.ndarray | None = data
            self._ort_value: ort.OrtValue | None = None
            self._byte_offset: int = 0
            self._parent: DeviceTensor | None = None
            return

        if isinstance(data, ort.OrtValue):
            if not data.is_tensor():
                raise TypeError("DeviceTensor only supports dense tensor OrtValues.")
            dtype = _ORT_DTYPE_MAP.get(data.data_type())
            if dtype is None:
                raise TypeError(f"Unsupported OrtValue element type: {data.data_type()}")
            dev_name = data.device_name().lower().strip()
            self._shape = tuple(int(dim) for dim in data.shape())
            self._dtype = dtype
            self._device = dev_name
            # CPU OrtValues share host memory at device_id 0 and can expose their NumPy buffer directly
            self._device_id = 0 if dev_name == "cpu" else int(device_id)
            self._host = data.numpy() if dev_name == "cpu" else None
            self._ort_value = data
            self._byte_offset = 0
            self._parent = None
            return

        raise TypeError(f"Expected np.ndarray or ort.OrtValue, got {type(data).__name__}")

    @classmethod
    def _from_view(cls, parent: DeviceTensor, shape: tuple[int, ...], byte_offset: int) -> DeviceTensor:
        """Construct a zero-copy view descriptor sharing a root tensor's `OrtValue`."""
        obj = cls.__new__(cls)
        obj._shape = shape
        obj._dtype = parent._dtype
        obj._device = parent._device
        obj._device_id = parent._device_id
        # Leave _host unset so device views never cache stale host snapshots
        obj._host = None
        obj._ort_value = parent._ort_value
        obj._byte_offset = int(byte_offset)
        # Pin the root DeviceTensor rather than intermediate slices so chaining views stays O(1)
        obj._parent = parent._parent if parent._parent is not None else parent
        return obj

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
        """Total number of elements (1 for 0-D scalars)."""
        return int(np.prod(self._shape)) if self._shape else 1

    @property
    def nbytes(self) -> int:
        """Total byte size of the tensor view."""
        return self.size * self._dtype.itemsize

    @property
    def device(self) -> str:
        """Memory device identifier reported by backing storage (e.g. `'cpu'`, `'cuda'`, `'dml'`)."""
        return self._device

    @property
    def device_id(self) -> int:
        """Device ordinal (`0` for CPU storage)."""
        return self._device_id

    @property
    def is_cpu(self) -> bool:
        """Whether storage resides in host CPU memory."""
        return self._device == "cpu"

    @property
    def is_gpu(self) -> bool:
        """Whether storage resides on a non-CPU accelerator device."""
        return self._device != "cpu"

    def __len__(self) -> int:
        """Return leading batch size or raise `TypeError` for 0-D scalars."""
        if not self._shape:
            raise TypeError("len() of unsized DeviceTensor")
        return self._shape[0]

    def view(self, new_shape: tuple[int, ...]) -> DeviceTensor:
        """Return a reshaped zero-copy view over C-contiguous backing storage.

        Args:
            new_shape: Target dimensions whose product matches `self.size`.

        Returns:
            New `DeviceTensor` sharing underlying storage without copying bytes.

        Raises:
            ValueError: If dimensions are negative, total elements mismatch, or CPU storage is non-contiguous.
            RuntimeError: If called after `release()`.
        """
        parsed_shape = tuple(int(dim) for dim in new_shape)
        if any(dim < 0 for dim in parsed_shape):
            raise ValueError(f"Tensor dimensions must be non-negative, got {parsed_shape}")
        if int(np.prod(parsed_shape)) != self.size:
            raise ValueError(f"Cannot reshape tensor of size {self.size} into {parsed_shape}")

        if self._host is not None:
            # Disallow silent copy when reshaping strided host arrays such as transposes
            if not self._host.flags["C_CONTIGUOUS"]:
                raise ValueError("Zero-copy view() requires a C-contiguous host array.")
            return DeviceTensor(self._host.reshape(parsed_shape))

        if self._ort_value is None:
            raise RuntimeError("Cannot create view over released DeviceTensor.")
        return DeviceTensor._from_view(self, parsed_shape, self._byte_offset)

    def unsqueeze_batch(self) -> DeviceTensor:
        """Prepend a singleton leading batch dimension without copying."""
        return self.view((1, *self._shape))

    def squeeze_batch(self) -> DeviceTensor:
        """Drop a leading singleton batch dimension without copying, if `ndim > 1` and `shape[0] == 1`."""
        if self.ndim <= 1 or self._shape[0] != 1:
            return self
        return self.view(self._shape[1:])

    def __getitem__(self, index: int | slice | np.ndarray) -> DeviceTensor:
        """Index or slice the tensor; keeps axis-0 integer and unit-step slices zero-copy on device.

        Args:
            index: Integer index, slice, boolean mask, or index array.

        Returns:
            Sliced `DeviceTensor` staying on device for contiguous axis-0 views, or on CPU otherwise.
        """
        if self._host is not None:
            return DeviceTensor(np.asarray(self._host[index]))

        # Scalar 0-D tensors have no axis 0; delegate indexing semantics to NumPy
        if not self._shape:
            return DeviceTensor(np.asarray(self.numpy()[index]))

        # Exclude bool because isinstance(True, int) is True in Python
        is_leading_int = isinstance(index, (int, np.integer)) and not isinstance(index, (bool, np.bool_))
        if is_leading_int:
            idx = int(index)
            if idx < 0:
                idx += self._shape[0]
            if idx < 0 or idx >= self._shape[0]:
                raise IndexError(f"Index {index} out of bounds for axis 0 with size {self._shape[0]}")
            stride_elems = int(np.prod(self._shape[1:])) if len(self._shape) > 1 else 1
            return DeviceTensor._from_view(
                self,
                self._shape[1:],
                self._byte_offset + idx * stride_elems * self._dtype.itemsize,
            )

        # Unit-step axis-0 slices cover a single contiguous memory range
        if isinstance(index, slice) and (index.step is None or index.step == 1):
            start, stop, _ = index.indices(self._shape[0])
            new_batch = max(0, stop - start)
            stride_elems = int(np.prod(self._shape[1:])) if len(self._shape) > 1 else 1
            return DeviceTensor._from_view(
                self,
                (new_batch, *self._shape[1:]),
                self._byte_offset + start * stride_elems * self._dtype.itemsize,
            )

        # Stepped, multi-axis, and boolean indexing break linear contiguity; download to CPU NumPy
        return DeviceTensor(np.asarray(self.numpy()[index]))

    def data_ptr(self) -> int:
        """Return base memory address plus any slice offset.

        Raises:
            RuntimeError: If the tensor has been released.
        """
        if self._ort_value is not None:
            return int(self._ort_value.data_ptr()) + self._byte_offset
        if self._host is not None:
            # Materialize C-contiguous host storage once so raw pointer consumers see packed bytes
            arr = np.ascontiguousarray(self._host)
            self._host = arr
            return int(arr.ctypes.data)
        raise RuntimeError(f"No linear memory pointer available for device='{self._device}'.")

    @property
    def ort_value(self) -> ort.OrtValue | None:
        """Underlying `OrtValue` when unshifted and matching the original allocation shape."""
        if (
            self._ort_value is not None
            and self._byte_offset == 0
            and self._shape == tuple(self._ort_value.shape())
        ):
            return self._ort_value
        return None

    def numpy(self) -> np.ndarray:
        """Return a host NumPy array, copying on demand without caching on non-CPU storage.

        Returns:
            Host `np.ndarray` matching `self.shape` and `self.dtype`.

        Raises:
            RuntimeError: If called after `release()`.
        """
        if self._host is not None:
            return self._host

        if self._ort_value is not None:
            arr = self._ort_value.numpy()
            if self._byte_offset == 0 and self._shape == arr.shape:
                return arr
            # Reinterpret downloaded full buffer as raw bytes so sliced or reshaped sub-views align cleanly
            flat = arr.reshape(-1).view(np.uint8)
            sliced = flat[self._byte_offset : self._byte_offset + self.nbytes]
            return sliced.view(self._dtype).reshape(self._shape)

        raise RuntimeError(f"Cannot materialize released DeviceTensor on device='{self._device}'.")

    def __array__(self, dtype: np.dtype | None = None, copy: bool | None = None) -> np.ndarray:
        """Support `np.asarray()` / `np.array()` while honoring NumPy 2.0 `copy=False` guarantees.

        Args:
            dtype: Optional target NumPy dtype.
            copy: NumPy copy directive (`False` forbids silent copies or GPU downloads).

        Returns:
            Host `np.ndarray`.

        Raises:
            ValueError: If `copy=False` is requested for GPU storage or a dtype cast.
        """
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

    def release(self) -> None:
        """Drop references to backing storage and root views."""
        self._ort_value = None
        self._host = None
        self._parent = None
        self._byte_offset = 0


def as_device_tensor(data: DeviceTensor | np.ndarray | ort.OrtValue) -> DeviceTensor:
    """Wrap a NumPy array or `OrtValue` as a `DeviceTensor`, returning existing instances unchanged.

    Args:
        data: Input `DeviceTensor`, `np.ndarray`, or `ort.OrtValue`.

    Returns:
        `DeviceTensor` handle over `data`.

    Raises:
        TypeError: If `data` is not one of the supported tensor/array types.
    """
    if isinstance(data, DeviceTensor):
        return data
    if isinstance(data, (np.ndarray, ort.OrtValue)):
        return DeviceTensor(data)
    raise TypeError(f"Expected DeviceTensor, np.ndarray, or ort.OrtValue, got {type(data).__name__}")


def as_numpy(data: DeviceTensor | np.ndarray | ort.OrtValue | None) -> np.ndarray | None:
    """Convert `DeviceTensor` or `OrtValue` to `np.ndarray`, leaving arrays and `None` unchanged.

    Args:
        data: Input `DeviceTensor`, `np.ndarray`, `ort.OrtValue`, or `None`.

    Returns:
        Host `np.ndarray` or `None`.

    Raises:
        TypeError: If `data` is not one of the supported types.
    """
    if data is None or isinstance(data, np.ndarray):
        return data
    if isinstance(data, (DeviceTensor, ort.OrtValue)):
        return data.numpy()
    raise TypeError(f"Expected DeviceTensor, np.ndarray, ort.OrtValue, or None, got {type(data).__name__}")


__all__ = [
    "DeviceTensor",
    "as_device_tensor",
    "as_numpy",
]

"""Fixed-capacity pre-allocated DeviceTensor pool for zero-allocation multi-stage pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np
import onnxruntime as ort

from .tensor import DeviceTensor


class TensorPool:
    """Pre-allocated fixed-capacity `DeviceTensor` pool for variable batch-size stages."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: np.dtype | type,
        *,
        device: str = "cuda",
        device_id: int = 0,
    ) -> None:
        """Allocate a reusable backing tensor with capacity `shape[0]` along the leading axis.

        Args:
            shape: Non-empty tuple of positive dimensions `(max_batch, ...)`.
            dtype: NumPy element data type.
            device: Target backing device (`'cpu'` or `'cuda'`).
            device_id: Accelerator device ordinal (default: `0`).

        Raises:
            ValueError: If `shape` or `device` is invalid.
        """
        parsed_shape = tuple(int(dim) for dim in shape)
        if not parsed_shape or any(dim <= 0 for dim in parsed_shape):
            raise ValueError(f"shape must be a non-empty tuple of positive dimensions, got {parsed_shape}")

        target_device = str(device).lower().strip()
        if target_device not in ("cpu", "cuda"):
            raise ValueError(f"Invalid device '{device}'. Expected 'cpu' or 'cuda'.")

        self._shape = parsed_shape
        self._dtype = np.dtype(dtype)
        self._device = target_device
        # CPU allocations always bind to device ordinal 0
        self._device_id = 0 if target_device == "cpu" else int(device_id)

        # Allocate one contiguous OrtValue up front so slices share linear memory via byte offsets
        ort_val = ort.OrtValue.ortvalue_from_shape_and_type(
            list(self._shape),
            self._dtype.type,
            self._device,
            self._device_id,
        )
        self._backing: DeviceTensor | None = DeviceTensor(ort_val, device_id=self._device_id)

    @property
    def shape(self) -> tuple[int, ...]:
        """Full pre-allocated tensor shape."""
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        """NumPy element data type."""
        return self._dtype

    @property
    def max_batch(self) -> int:
        """Maximum leading batch capacity (`shape[0]`)."""
        return self._shape[0]

    @property
    def device(self) -> str:
        """Backing device (`'cpu'` or `'cuda'`)."""
        return self._device

    @property
    def device_id(self) -> int:
        """Backing device ordinal."""
        return self._device_id

    @property
    def backing(self) -> DeviceTensor:
        """Full pre-allocated `DeviceTensor` buffer.

        Raises:
            RuntimeError: If the pool has already been released.
        """
        if self._backing is None:
            raise RuntimeError("TensorPool has been released.")
        return self._backing

    def acquire(self, count: int) -> DeviceTensor | None:
        """Return a zero-copy `pool[:count]` view, or `None` when `count == 0`.

        Args:
            count: Requested leading batch count in `[0, max_batch]`.

        Returns:
            Zero-copy slice `DeviceTensor` with leading dimension `count`, or `None`.

        Raises:
            RuntimeError: If the pool has been released.
            ValueError: If `count` is outside `[0, max_batch]`.
        """
        if self._backing is None:
            raise RuntimeError("TensorPool has been released.")
        n = int(count)
        if n < 0 or n > self.max_batch:
            raise ValueError(f"Requested batch count {n} is outside [0, {self.max_batch}].")
        if n == 0:
            return None
        return self._backing[:n]

    def release(self) -> None:
        """Release the underlying pre-allocated `DeviceTensor`."""
        if self._backing is not None:
            self._backing.release()
            self._backing = None

    def __enter__(self) -> TensorPool:
        """Enter context scope and verify the backing buffer is active."""
        if self._backing is None:
            raise RuntimeError("TensorPool has been released.")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any | None,
    ) -> None:
        """Release the pre-allocated buffer when leaving a `with` block."""
        self.release()


__all__ = [
    "TensorPool",
]

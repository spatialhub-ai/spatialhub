"""Fixed-capacity pre-allocated DeviceTensor pool for zero-allocation multi-stage pipelines."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import onnxruntime as ort

from .tensor import DeviceTensor, MemoryFormat


class TensorPool:
    """Pre-allocated fixed-capacity DeviceTensor pool for variable batch-size stages."""

    def __init__(
        self,
        max_batch: int,
        sample_shape: tuple[int, ...],
        dtype: np.dtype | type,
        *,
        device: str = "cuda",
        device_id: int = 0,
        memory_format: MemoryFormat = "nchw",
        buckets: Sequence[int] | None = None,
    ) -> None:
        """Allocate a reusable backing tensor of shape `(max_batch, *sample_shape)`.

        Args:
            max_batch: Maximum leading batch capacity (positive integer).
            sample_shape: Per-item tensor dimensions excluding the leading batch axis.
            dtype: NumPy element data type.
            device: Target backing device ('cpu' or 'cuda').
            device_id: Accelerator device ordinal (default: 0).
            memory_format: Layout descriptor tag for the full tensor (default: 'nchw').
            buckets: Optional sorted batch buckets (e.g. (1, 4, 8, 16)) for TensorRT profiles.

        Raises:
            ValueError: If capacity, shape, device, or buckets are invalid.
        """
        if max_batch <= 0:
            raise ValueError(f"max_batch must be positive, got {max_batch}")
        parsed_sample = tuple(int(dim) for dim in sample_shape)
        if any(dim <= 0 for dim in parsed_sample):
            raise ValueError(f"sample_shape dimensions must be positive, got {parsed_sample}")

        target_device = str(device).lower().strip()
        if target_device not in ("cpu", "cuda"):
            raise ValueError(f"Invalid device '{device}'. Expected 'cpu' or 'cuda'.")

        parsed_buckets: tuple[int, ...] = ()
        if buckets is not None:
            parsed_buckets = tuple(sorted({int(b) for b in buckets}))
            if not parsed_buckets or any(b <= 0 or b > max_batch for b in parsed_buckets):
                raise ValueError(f"Bucket sizes must be in [1, {max_batch}], got {parsed_buckets}")

        self._max_batch = int(max_batch)
        self._sample_shape = parsed_sample
        self._dtype = np.dtype(dtype)
        self._device = target_device
        self._device_id = int(device_id)
        self._buckets = parsed_buckets

        full_shape = (self._max_batch, *self._sample_shape)
        ort_val = ort.OrtValue.ortvalue_from_shape_and_type(
            list(full_shape),
            self._dtype.type,
            self._device,
            0 if self._device == "cpu" else self._device_id,
        )
        self._backing: DeviceTensor | None = DeviceTensor.from_ortvalue(
            ort_val,
            device_id=0 if self._device == "cpu" else self._device_id,
            memory_format=memory_format,
        )

    @property
    def max_batch(self) -> int:
        """Maximum batch capacity of the pool."""
        return self._max_batch

    @property
    def sample_shape(self) -> tuple[int, ...]:
        """Per-sample shape excluding the leading batch axis."""
        return self._sample_shape

    @property
    def device(self) -> str:
        """Backing device ('cpu' or 'cuda')."""
        return self._device

    @property
    def device_id(self) -> int:
        """Backing device ordinal."""
        return self._device_id

    @property
    def buckets(self) -> tuple[int, ...]:
        """Configured sorted batch bucket sizes, if any."""
        return self._buckets

    @property
    def backing(self) -> DeviceTensor:
        """Full pre-allocated `(max_batch, *sample_shape)` DeviceTensor."""
        if self._backing is None:
            raise RuntimeError("TensorPool has been released.")
        return self._backing

    def acquire(self, count: int) -> DeviceTensor | None:
        """Return a zero-copy `pool[:count]` view, or None when `count == 0`.

        Raises:
            RuntimeError: If the pool has been released.
            ValueError: If `count` is outside `[0, max_batch]`.
        """
        if self._backing is None:
            raise RuntimeError("TensorPool has been released.")
        n = int(count)
        if n < 0 or n > self._max_batch:
            raise ValueError(f"Requested batch count {n} is outside [0, {self._max_batch}].")
        if n == 0:
            return None
        return self._backing[:n]

    def acquire_bucketed(self, count: int) -> tuple[DeviceTensor | None, int]:
        """Return a bucket-aligned zero-copy view and the active `count`, or `(None, 0)` when empty."""
        if self._backing is None:
            raise RuntimeError("TensorPool has been released.")
        n = int(count)
        if n < 0 or n > self._max_batch:
            raise ValueError(f"Requested batch count {n} is outside [0, {self._max_batch}].")
        if n == 0:
            return None, 0
        if not self._buckets:
            return self._backing[:n], n
        bucket_size = next((b for b in self._buckets if b >= n), self._max_batch)
        return self._backing[:bucket_size], n

    def release(self) -> None:
        """Release the underlying pre-allocated DeviceTensor."""
        if self._backing is not None:
            self._backing.release()
            self._backing = None

    def __enter__(self) -> TensorPool:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any | None,
    ) -> None:
        self.release()


__all__ = [
    "TensorPool",
]

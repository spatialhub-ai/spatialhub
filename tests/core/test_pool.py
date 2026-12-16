"""Unit tests for TensorPool fixed-capacity pre-allocated DeviceTensor pooling."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
import pytest

from spatialhub.core import DeviceTensor, TensorPool


class TestTensorPool:
    """Tests validation, zero-copy slicing, bucket alignment, and lifecycle."""

    def test_invalid_arguments_raise(self):
        with pytest.raises(ValueError, match="max_batch"):
            TensorPool(0, (3, 4, 4), np.float32, device="cpu")
        with pytest.raises(ValueError, match="sample_shape"):
            TensorPool(4, (3, 0, 4), np.float32, device="cpu")
        with pytest.raises(ValueError, match="Invalid device"):
            TensorPool(4, (3, 4, 4), np.float32, device="tpu")
        with pytest.raises(ValueError, match="Bucket sizes"):
            TensorPool(4, (3, 4, 4), np.float32, device="cpu", buckets=(1, 8))

    def test_cpu_pool_acquire_and_release(self):
        with TensorPool(8, (3, 4, 4), np.float32, device="cpu", memory_format="nchw") as pool:
            assert pool.max_batch == 8
            assert pool.sample_shape == (3, 4, 4)
            assert pool.device == "cpu"
            assert pool.device_id == 0
            assert pool.backing.shape == (8, 3, 4, 4)

            assert pool.acquire(0) is None

            view = pool.acquire(3)
            assert isinstance(view, DeviceTensor)
            assert view.shape == (3, 3, 4, 4)
            assert view.memory_format == "nchw"
            assert view.data_ptr() == pool.backing.data_ptr()

            with pytest.raises(ValueError, match="outside"):
                pool.acquire(-1)
            with pytest.raises(ValueError, match="outside"):
                pool.acquire(9)

        with pytest.raises(RuntimeError, match="released"):
            pool.acquire(1)
        with pytest.raises(RuntimeError, match="released"):
            _ = pool.backing

    def test_bucketed_acquire(self):
        with TensorPool(10, (2, 2), np.float32, device="cpu", buckets=(1, 4, 8)) as pool:
            assert pool.buckets == (1, 4, 8)
            assert pool.acquire_bucketed(0) == (None, 0)

            view_1, count_1 = pool.acquire_bucketed(1)
            assert view_1 is not None and view_1.shape == (1, 2, 2) and count_1 == 1

            view_3, count_3 = pool.acquire_bucketed(3)
            assert view_3 is not None and view_3.shape == (4, 2, 2) and count_3 == 3

            view_9, count_9 = pool.acquire_bucketed(9)
            assert view_9 is not None and view_9.shape == (10, 2, 2) and count_9 == 9

    def test_cuda_pool_real_allocation_and_slicing(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            pytest.skip("CUDAExecutionProvider is not available")

        with TensorPool(4, (3, 16, 16), np.float32, device="cuda", device_id=0) as pool:
            assert pool.backing.device == "cuda"
            assert pool.backing.device_id == 0
            view = pool.acquire(2)
            assert view is not None
            assert view.shape == (2, 3, 16, 16)
            assert view.device == "cuda"
            assert view.data_ptr() == pool.backing.data_ptr()

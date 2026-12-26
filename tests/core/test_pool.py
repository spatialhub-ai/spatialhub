"""Unit tests for TensorPool fixed-capacity pre-allocated DeviceTensor pooling."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
import pytest

from spatialhub.core import DeviceTensor, TensorPool


class TestTensorPool:
    """Tests validation, zero-copy slicing, and lifecycle."""

    def test_invalid_arguments_raise(self):
        with pytest.raises(ValueError, match="shape"):
            TensorPool((), np.float32, device="cpu")
        with pytest.raises(ValueError, match="shape"):
            TensorPool((0, 3, 4, 4), np.float32, device="cpu")
        with pytest.raises(ValueError, match="shape"):
            TensorPool((4, 3, -2, 4), np.float32, device="cpu")
        with pytest.raises(ValueError, match="shape"):
            TensorPool((4, 3, 0, 4), np.float32, device="cpu")
        with pytest.raises(ValueError, match="Invalid device"):
            TensorPool((4, 3, 4, 4), np.float32, device="tpu")

    def test_cpu_pool_acquire_and_release(self):
        with TensorPool((8,), np.int64, device="cpu") as pool_1d:
            view_1d = pool_1d.acquire(5)
            assert view_1d is not None and view_1d.shape == (5,)
            full_1d = pool_1d.acquire(8)
            assert full_1d is not None and full_1d.shape == (8,)

        with TensorPool((8, 3, 4, 4), np.float32, device="cpu", device_id=3) as pool:
            assert pool.shape == (8, 3, 4, 4)
            assert pool.dtype == np.dtype(np.float32)
            assert pool.max_batch == 8
            assert pool.device == "cpu"
            assert pool.device_id == 0
            assert pool.backing.shape == (8, 3, 4, 4)

            assert pool.acquire(0) is None

            view = pool.acquire(3)
            assert isinstance(view, DeviceTensor)
            assert view.shape == (3, 3, 4, 4)
            assert view.data_ptr() == pool.backing.data_ptr()

            with pytest.raises(ValueError, match="outside"):
                pool.acquire(-1)
            with pytest.raises(ValueError, match="outside"):
                pool.acquire(9)

        with pytest.raises(RuntimeError, match="released"):
            pool.acquire(1)
        with pytest.raises(RuntimeError, match="released"):
            _ = pool.backing
        with pytest.raises(RuntimeError, match="released"):
            with pool:
                pass

    def test_cuda_pool_real_allocation_and_slicing(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            pytest.skip("CUDAExecutionProvider is not available")

        with TensorPool((4, 3, 16, 16), np.float32, device="cuda", device_id=0) as pool:
            assert pool.backing.device == "cuda"
            assert pool.backing.device_id == 0
            view = pool.acquire(2)
            assert view is not None
            assert view.shape == (2, 3, 16, 16)
            assert view.device == "cuda"
            assert view.data_ptr() == pool.backing.data_ptr()

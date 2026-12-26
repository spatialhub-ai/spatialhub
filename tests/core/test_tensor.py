"""Unit tests for DeviceTensor container, views, memory semantics, and backend interop."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import onnxruntime as ort
import pytest

from spatialhub.core import DeviceTensor, as_device_tensor, as_numpy


class TestDeviceTensorHostAndValidation:
    """Tests host NumPy wrapping, metadata, validation, and NumPy protocol."""

    def test_numpy_wrapping_and_explicit_copy(self):
        arr = np.arange(12, dtype=np.float32).reshape(3, 4)
        t_view = DeviceTensor(arr)
        t_copy = DeviceTensor(arr.copy())

        assert t_view.shape == (3, 4)
        assert t_view.dtype == np.float32
        assert t_view.ndim == 2
        assert t_view.size == 12
        assert t_view.nbytes == 48
        assert t_view.device == "cpu"
        assert t_view.is_cpu
        assert not t_view.is_gpu
        assert t_view.data_ptr() == arr.ctypes.data
        assert t_copy.data_ptr() != arr.ctypes.data

        np.testing.assert_array_equal(np.asarray(t_view), arr)
        np.testing.assert_array_equal(np.asarray(t_view, dtype=np.float64), arr.astype(np.float64))

    def test_view_and_unsqueeze_on_contiguous_host(self):
        arr = np.arange(6, dtype=np.float32).reshape(2, 3)
        t = DeviceTensor(arr)
        batched = t.unsqueeze_batch()
        assert batched.shape == (1, 2, 3)
        assert batched.data_ptr() == t.data_ptr()

        squeezed = batched.squeeze_batch()
        assert squeezed.shape == (2, 3)
        assert squeezed.data_ptr() == t.data_ptr()
        assert t.squeeze_batch() is t

        with pytest.raises(ValueError, match="Cannot reshape"):
            t.view((5, 5))

    def test_non_contiguous_host_view_raises(self):
        arr = np.arange(12, dtype=np.float32).reshape(3, 4).T
        t = DeviceTensor(arr)
        with pytest.raises(ValueError, match="C-contiguous"):
            t.view((2, 6))

    def test_invalid_init_and_negative_view_raises(self):
        with pytest.raises(TypeError, match="Expected np.ndarray or ort.OrtValue"):
            DeviceTensor([1, 2, 3])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="non-negative"):
            DeviceTensor(np.zeros((4,), dtype=np.float32)).view((-1, 4))

    def test_as_device_tensor(self):
        arr = np.ones((2, 2), dtype=np.float32)
        dt = as_device_tensor(arr)
        assert isinstance(dt, DeviceTensor)
        assert as_device_tensor(dt) is dt

        ov = ort.OrtValue.ortvalue_from_numpy(arr, "cpu", 0)
        dt_ov = as_device_tensor(ov)
        assert dt_ov.ort_value is ov

        with pytest.raises(TypeError, match="Expected DeviceTensor"):
            as_device_tensor([1, 2, 3])

    def test_as_numpy(self):
        arr = np.ones((2, 2), dtype=np.float32)
        assert as_numpy(None) is None
        assert as_numpy(arr) is arr

        dt = DeviceTensor(arr)
        np.testing.assert_array_equal(as_numpy(dt), arr)

        ov = ort.OrtValue.ortvalue_from_numpy(arr, "cpu", 0)
        np.testing.assert_array_equal(as_numpy(ov), arr)

        with pytest.raises(TypeError, match="Expected DeviceTensor"):
            as_numpy([1, 2, 3])

    @pytest.mark.parametrize(
        "dtype",
        [
            np.float32,
            np.float16,
            np.float64,
            np.uint8,
            np.int8,
            np.uint16,
            np.int16,
            np.int32,
            np.uint32,
            np.int64,
            np.uint64,
            np.bool_,
        ],
    )
    def test_ortvalue_all_supported_dtypes(self, dtype):
        arr = np.zeros((2, 2), dtype=dtype)
        ov = ort.OrtValue.ortvalue_from_numpy(arr, "cpu", 0)
        dt = DeviceTensor(ov)
        assert dt.dtype == np.dtype(dtype)
        assert dt.shape == (2, 2)

    def test_numpy2_array_copy_false_enforcement(self):
        arr = np.ones((2, 2), dtype=np.float32)
        t_cpu = DeviceTensor(arr)

        # Same dtype + copy=False succeeds zero-copy
        same = np.array(t_cpu, dtype=np.float32, copy=False)
        assert same.ctypes.data == arr.ctypes.data

        # Mismatched dtype + copy=False raises ValueError per NumPy 2 protocol
        with pytest.raises(ValueError, match="Unable to avoid copy"):
            np.array(t_cpu, dtype=np.float64, copy=False)

        # GPU tensor + copy=False raises ValueError since download is required
        mock_ov = MagicMock(spec=ort.OrtValue)
        mock_ov.is_tensor.return_value = True
        mock_ov.data_type.return_value = "tensor(float)"
        mock_ov.device_name.return_value = "cuda"
        mock_ov.shape.return_value = [2, 2]
        mock_ov.data_ptr.return_value = 0x100000
        mock_ov.numpy.return_value = arr

        t_gpu = DeviceTensor(mock_ov)
        with pytest.raises(ValueError, match="Unable to avoid copy"):
            np.array(t_gpu, copy=False)
        np.testing.assert_array_equal(np.asarray(t_gpu), arr)


class TestDeviceTensorOrtValueAndGPUSemantics:
    """Tests OrtValue wrapping, GPU view slicing, stale-read prevention, and boolean guards."""

    def test_gpu_numpy_does_not_cache_host(self):
        state = {"val": 1.0}
        mock_ov = MagicMock(spec=ort.OrtValue)
        mock_ov.is_tensor.return_value = True
        mock_ov.data_type.return_value = "tensor(float)"
        mock_ov.device_name.return_value = "cuda"
        mock_ov.shape.return_value = [2, 3]
        mock_ov.data_ptr.return_value = 0x100000
        mock_ov.numpy.side_effect = lambda: np.full((2, 3), state["val"], dtype=np.float32)

        t = DeviceTensor(mock_ov)
        assert t.is_gpu
        assert t.ort_value is mock_ov

        first = t.numpy()
        assert np.all(first == 1.0)
        assert t._host is None

        # Simulate underlying GPU buffer mutation across frames
        state["val"] = 5.0
        second = t.numpy()
        assert np.all(second == 5.0)

        # Slicing after calling .numpy() still returns a GPU view
        sliced = t[1]
        assert sliced.device == "cuda"
        assert sliced.shape == (3,)
        assert sliced.data_ptr() == 0x100000 + 3 * 4
        assert sliced.ort_value is None

    def test_gpu_ortvalue_slicing_and_bool_guard(self):
        raw = np.arange(24, dtype=np.float32).reshape(4, 2, 3)

        # Simulate GPU OrtValue backed by real linear buffer semantics via mock wrapper
        mock_ov = MagicMock(spec=ort.OrtValue)
        mock_ov.is_tensor.return_value = True
        mock_ov.data_type.return_value = "tensor(float)"
        mock_ov.device_name.return_value = "cuda"
        mock_ov.shape.return_value = [4, 2, 3]
        mock_ov.data_ptr.return_value = raw.ctypes.data
        mock_ov.numpy.return_value = raw

        t = DeviceTensor(mock_ov)

        s_int = t[-1]
        assert s_int.shape == (2, 3)
        assert s_int.device == "cuda"
        np.testing.assert_array_equal(s_int.numpy(), raw[3])

        s_slice = t[1:3]
        assert s_slice.shape == (2, 2, 3)
        assert s_slice.device == "cuda"
        np.testing.assert_array_equal(s_slice.numpy(), raw[1:3])

        # Boolean index must NOT enter integer index branch
        s_bool = t[True]
        assert s_bool.device == "cpu"
        np.testing.assert_array_equal(s_bool.numpy(), raw[True])

        s_np_bool = t[np.bool_(False)]
        assert s_np_bool.device == "cpu"
        np.testing.assert_array_equal(s_np_bool.numpy(), raw[np.bool_(False)])

        # Stepped slice falls back cleanly
        s_step = t[::2]
        assert s_step.device == "cpu"
        np.testing.assert_array_equal(s_step.numpy(), raw[::2])

    def test_0d_scalar_gpu_tensor_indexing(self):
        scalar = np.array(3.5, dtype=np.float32)
        mock_ov = MagicMock(spec=ort.OrtValue)
        mock_ov.is_tensor.return_value = True
        mock_ov.data_type.return_value = "tensor(float)"
        mock_ov.device_name.return_value = "cuda"
        mock_ov.shape.return_value = []
        mock_ov.data_ptr.return_value = scalar.ctypes.data
        mock_ov.numpy.return_value = scalar

        t = DeviceTensor(mock_ov)
        assert t.ndim == 0
        assert t.size == 1

        with pytest.raises(TypeError, match="unsized"):
            len(t)
        with pytest.raises(IndexError):
            _ = t[:]
        with pytest.raises(IndexError):
            _ = t[0]

        t.release()
        assert t._byte_offset == 0
        with pytest.raises(RuntimeError, match="Cannot create view"):
            t.view((1,))
        with pytest.raises(RuntimeError, match="No linear memory pointer"):
            t.data_ptr()
        with pytest.raises(RuntimeError, match="Cannot materialize released DeviceTensor"):
            t.numpy()

    def test_chained_views_parent_pinning_empty_slice_and_vendor_devices(self):
        raw = np.arange(24, dtype=np.float32).reshape(4, 2, 3)
        mock_ov = MagicMock(spec=ort.OrtValue)
        mock_ov.is_tensor.return_value = True
        mock_ov.data_type.return_value = "tensor(float)"
        mock_ov.device_name.return_value = "dml"
        mock_ov.shape.return_value = [4, 2, 3]
        mock_ov.data_ptr.return_value = raw.ctypes.data
        mock_ov.numpy.return_value = raw

        root = DeviceTensor(mock_ov, device_id=1)
        assert root.device == "dml"
        assert root.device_id == 1
        assert root.is_gpu and not root.is_cpu
        assert root.ort_value is mock_ov

        # Chained slices keep O(1) root reference and accumulate byte offsets
        mid = root[1:3]
        assert mid.ort_value is None
        leaf = mid[1]
        assert leaf._parent is root
        assert leaf.shape == (2, 3)
        assert leaf.data_ptr() == raw.ctypes.data + 2 * 6 * 4
        np.testing.assert_array_equal(leaf.numpy(), raw[2])

        # Array fancy index, multi-axis slice, and scalar coordinate fallback cleanly to CPU
        fancy = root[np.array([0, 3])]
        assert fancy.is_cpu
        np.testing.assert_array_equal(fancy.numpy(), raw[[0, 3]])

        sub_box = root[:, :1, 1:]
        assert sub_box.is_cpu
        np.testing.assert_array_equal(sub_box.numpy(), raw[:, :1, 1:])

        elem = root[1, 0, 2]
        assert elem.is_cpu and elem.shape == ()
        assert float(elem.numpy()) == float(raw[1, 0, 2])

        # Empty leading slice and out-of-bounds integer indexing
        empty = root[2:2]
        assert empty.shape == (0, 2, 3) and empty.nbytes == 0
        with pytest.raises(IndexError, match="out of bounds"):
            _ = root[4]
        with pytest.raises(IndexError, match="out of bounds"):
            _ = root[-5]

    def test_ortvalue_error_guards(self):
        sparse_ov = MagicMock(spec=ort.OrtValue)
        sparse_ov.is_tensor.return_value = False
        with pytest.raises(TypeError, match="dense tensor"):
            DeviceTensor(sparse_ov)

        bad_dtype_ov = MagicMock(spec=ort.OrtValue)
        bad_dtype_ov.is_tensor.return_value = True
        bad_dtype_ov.data_type.return_value = "tensor(bfloat16)"
        with pytest.raises(TypeError, match="Unsupported OrtValue"):
            DeviceTensor(bad_dtype_ov)

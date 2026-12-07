"""Unit tests for DeviceTensor container, views, memory semantics, and backend interop."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import onnxruntime as ort
import pytest

from spatialhub.core import DeviceTensor, as_device_tensor, as_numpy

try:
    import moderngl

    _ctx = moderngl.create_context(standalone=True)
    _ctx.release()
    MODERNGL_AVAILABLE = True
except Exception:
    MODERNGL_AVAILABLE = False


class TestDeviceTensorHostAndValidation:
    """Tests host NumPy wrapping, metadata, validation, and NumPy protocol."""

    def test_from_numpy_zero_copy_and_copy(self):
        arr = np.arange(12, dtype=np.float32).reshape(3, 4)
        t_view = DeviceTensor.from_numpy(arr, copy=False, memory_format="hw")
        t_copy = DeviceTensor.from_numpy(arr, copy=True)

        assert t_view.shape == (3, 4)
        assert t_view.dtype == np.float32
        assert t_view.ndim == 2
        assert t_view.size == 12
        assert t_view.nbytes == 48
        assert t_view.device == "cpu"
        assert t_view.is_cpu
        assert not t_view.is_gpu
        assert t_view.memory_format == "hw"
        assert t_view.data_ptr() == arr.ctypes.data
        assert t_copy.data_ptr() != arr.ctypes.data
        assert t_view.cpu() is t_view

        np.testing.assert_array_equal(np.asarray(t_view), arr)
        np.testing.assert_array_equal(np.asarray(t_view, dtype=np.float64), arr.astype(np.float64))

    def test_view_and_unsqueeze_on_contiguous_host(self):
        arr = np.arange(6, dtype=np.float32).reshape(2, 3)
        t = DeviceTensor.from_numpy(arr)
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
        t = DeviceTensor.from_numpy(arr)
        assert not t.is_contiguous_view
        with pytest.raises(ValueError, match="C-contiguous"):
            t.view((2, 6))

    def test_negative_shape_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            DeviceTensor(shape=(-1, 4), dtype=np.float32, device="cpu")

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

        dt = DeviceTensor.from_numpy(arr)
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
    def test_from_ortvalue_all_supported_dtypes(self, dtype):
        arr = np.zeros((2, 2), dtype=dtype)
        ov = ort.OrtValue.ortvalue_from_numpy(arr, "cpu", 0)
        dt = DeviceTensor.from_ortvalue(ov)
        assert dt.dtype == np.dtype(dtype)
        assert dt.shape == (2, 2)

    def test_memory_format_rank_transitions(self):
        t_chw = DeviceTensor.from_numpy(np.zeros((3, 4, 4), dtype=np.float32), memory_format="chw")
        t_nchw = t_chw.unsqueeze_batch()
        assert t_nchw.shape == (1, 3, 4, 4)
        assert t_nchw.memory_format == "nchw"
        assert t_nchw[0].memory_format == "chw"
        assert t_nchw[0:1].memory_format == "nchw"
        assert t_nchw[0, 0].memory_format == "generic"

        t_hwc = DeviceTensor.from_numpy(np.zeros((4, 4, 3), dtype=np.float32), memory_format="hwc")
        t_nhwc = t_hwc.unsqueeze_batch()
        assert t_nhwc.memory_format == "nhwc"
        assert t_nhwc[0].memory_format == "hwc"

        # Verify GPU OrtValue view path updates memory_format identically
        raw = np.zeros((2, 3, 4, 4), dtype=np.float32)
        mock_ov = MagicMock(spec=ort.OrtValue)
        mock_ov.is_tensor.return_value = True
        mock_ov.data_type.return_value = "tensor(float)"
        mock_ov.device_name.return_value = "cuda"
        mock_ov.shape.return_value = [2, 3, 4, 4]
        mock_ov.data_ptr.return_value = raw.ctypes.data
        mock_ov.numpy.return_value = raw

        gpu_nchw = DeviceTensor.from_ortvalue(mock_ov, memory_format="nchw")
        assert gpu_nchw[0].memory_format == "chw"
        assert gpu_nchw[0:1].memory_format == "nchw"
        assert gpu_nchw[0].unsqueeze_batch().memory_format == "nchw"

    def test_numpy2_array_copy_false_enforcement(self):
        arr = np.ones((2, 2), dtype=np.float32)
        t_cpu = DeviceTensor.from_numpy(arr)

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

        t_gpu = DeviceTensor.from_ortvalue(mock_ov)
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

        t = DeviceTensor.from_ortvalue(mock_ov)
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
        assert sliced.byte_offset == 3 * 4
        assert sliced.data_ptr() == 0x100000 + 3 * 4
        assert sliced.ort_value is None

    def test_gpu_ortvalue_slicing_and_bool_guard(self):
        raw = np.arange(24, dtype=np.float32).reshape(4, 2, 3)
        ov = ort.OrtValue.ortvalue_from_numpy(raw, "cpu", 0)

        # Simulate GPU OrtValue backed by real linear buffer semantics via mock wrapper
        mock_ov = MagicMock(spec=ort.OrtValue)
        mock_ov.is_tensor.return_value = True
        mock_ov.data_type.return_value = "tensor(float)"
        mock_ov.device_name.return_value = "cuda"
        mock_ov.shape.return_value = [4, 2, 3]
        mock_ov.data_ptr.return_value = raw.ctypes.data
        mock_ov.numpy.return_value = raw

        t = DeviceTensor.from_ortvalue(mock_ov)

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

        assert t.cpu().device == "cpu"
        np.testing.assert_array_equal(t.cpu().numpy(), raw)

    def test_0d_scalar_gpu_tensor_indexing(self):
        scalar = np.array(3.5, dtype=np.float32)
        mock_ov = MagicMock(spec=ort.OrtValue)
        mock_ov.is_tensor.return_value = True
        mock_ov.data_type.return_value = "tensor(float)"
        mock_ov.device_name.return_value = "cuda"
        mock_ov.shape.return_value = []
        mock_ov.data_ptr.return_value = scalar.ctypes.data
        mock_ov.numpy.return_value = scalar

        t = DeviceTensor.from_ortvalue(mock_ov)
        assert t.ndim == 0
        assert t.size == 1

        with pytest.raises(TypeError, match="unsized"):
            len(t)
        with pytest.raises(IndexError):
            _ = t[:]
        with pytest.raises(IndexError):
            _ = t[0]


class TestDeviceTensorPointerAndLifetime:
    """Tests raw pointer validation, byte offsets, host_downloader, and release()."""

    def test_from_pointer_validation(self):
        with pytest.raises(TypeError, match="integer"):
            DeviceTensor.from_pointer(True, shape=(1, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="positive"):
            DeviceTensor.from_pointer(0, shape=(1, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="positive"):
            DeviceTensor.from_pointer(-16, shape=(1, 3), dtype=np.float32)

    def test_pointer_slice_uses_adjusted_data_ptr_in_downloader(self):
        backing = np.arange(12, dtype=np.float32).reshape(3, 4)

        def download(tensor: DeviceTensor) -> np.ndarray:
            arr = (np.ctypeslib.as_array(
                (np.ctypeslib.ctypes.c_float * tensor.size).from_address(tensor.data_ptr())
            )).reshape(tensor.shape)
            return arr.copy()

        t = DeviceTensor.from_pointer(
            backing.ctypes.data,
            shape=(3, 4),
            dtype=np.float32,
            device="cuda",
            owner=backing,
            host_downloader=download,
        )
        sliced = t[1]
        assert sliced.byte_offset == 4 * 4
        np.testing.assert_array_equal(sliced.numpy(), backing[1])

        t.release()
        assert t.byte_offset == 0
        with pytest.raises(RuntimeError, match="No linear memory pointer"):
            t.data_ptr()
        with pytest.raises(RuntimeError, match="Cannot materialize"):
            t.numpy()


class TestDeviceTensorOpenGL:
    """Tests ModernGL Texture/Buffer handling, GL slicing, and release ownership."""

    def test_mock_texture_and_buffer_read_into_dispatch(self):
        class Buffer:
            def read_into(self, dst, size=-1):
                dst.fill(2.0)

        class Texture:
            def read_into(self, dst, level=0, alignment=1, write_offset=0):
                assert alignment == 1
                dst.fill(7.0)

        t_buf = DeviceTensor.from_gl(Buffer(), shape=(2, 3), dtype=np.float32)
        np.testing.assert_array_equal(t_buf.numpy(), np.full((2, 3), 2.0, dtype=np.float32))

        t_tex = DeviceTensor.from_gl(Texture(), shape=(2, 3, 4), dtype=np.float32)
        np.testing.assert_array_equal(t_tex.numpy(), np.full((2, 3, 4), 7.0, dtype=np.float32))

        # Slicing GL tensor returns a valid CPU DeviceTensor, never a broken zombie GL handle
        sliced = t_tex[0]
        assert sliced.device == "cpu"
        assert sliced.gl_handle is None
        np.testing.assert_array_equal(sliced.numpy(), np.full((3, 4), 7.0, dtype=np.float32))

        with pytest.raises(RuntimeError, match="Reshape view is not supported"):
            t_tex.view((6, 4))

    def test_gl_ownership_release(self):
        owned_handle = MagicMock()
        borrowed_handle = MagicMock()

        t_owned = DeviceTensor.from_gl(owned_handle, shape=(4, 4), dtype=np.float32, owns_handle=True)
        t_borrowed = DeviceTensor.from_gl(borrowed_handle, shape=(4, 4), dtype=np.float32, owns_handle=False)

        t_owned.release()
        t_borrowed.release()

        owned_handle.release.assert_called_once()
        borrowed_handle.release.assert_not_called()

    @pytest.mark.skipif(not MODERNGL_AVAILABLE, reason="ModernGL context required")
    def test_real_moderngl_texture_and_buffer(self):
        ctx = moderngl.create_context(standalone=True)
        try:
            tex_arr = np.arange(4 * 3 * 3, dtype=np.float32).reshape(3, 4, 3)
            tex = ctx.texture((4, 3), 3, tex_arr, dtype="f4")
            t_tex = DeviceTensor.from_gl(tex, shape=(3, 4, 3), dtype=np.float32, owns_handle=True)
            np.testing.assert_allclose(t_tex.numpy(), tex_arr)
            np.testing.assert_allclose(t_tex[1].numpy(), tex_arr[1])
            t_tex.release()

            buf_arr = np.arange(16, dtype=np.float32).reshape(4, 4)
            buf = ctx.buffer(buf_arr)
            t_buf = DeviceTensor.from_gl(buf, shape=(4, 4), dtype=np.float32, owns_handle=True)
            np.testing.assert_allclose(t_buf.numpy(), buf_arr)
            np.testing.assert_allclose(t_buf[1:3].numpy(), buf_arr[1:3])
            t_buf.release()
        finally:
            ctx.release()

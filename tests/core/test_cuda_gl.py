"""Unit tests for spatialhub.core.cuda_gl CUDA-OpenGL interop helpers."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from spatialhub.core import CudaGLBuffer, CudaGLTexture, DeviceTensor
from spatialhub.core.cuda_gl import CudaGLTensor

try:
    import moderngl

    _HAS_MODERNGL = True
except ImportError:
    _HAS_MODERNGL = False


def _make_fake_cudart(mapped_ptr: int = 0xDEAD0000, mapped_size: int = 1024, device_count: int = 1) -> MagicMock:
    lib = MagicMock()
    lib.memcpy_calls = []

    def cuda_get_device_count(count_ptr):
        ctypes.cast(count_ptr, ctypes.POINTER(ctypes.c_int))[0] = device_count
        return 0

    def cuda_set_device(device_id):
        return 0

    def cuda_get_error_string(err):
        return f"error_{err}".encode("utf-8")

    def cuda_register(res_pp, glo, flags):
        ctypes.cast(res_pp, ctypes.POINTER(ctypes.c_void_p))[0] = 0xBEEF01
        return 0

    def cuda_unregister(res):
        return 0

    def cuda_map(count, res_pp, stream):
        return 0

    def cuda_unmap(count, res_pp, stream):
        return 0

    def cuda_get_ptr(ptr_pp, size_p, res):
        ctypes.cast(ptr_pp, ctypes.POINTER(ctypes.c_void_p))[0] = mapped_ptr
        ctypes.cast(size_p, ctypes.POINTER(ctypes.c_size_t))[0] = mapped_size
        return 0

    def cuda_memcpy(dst, src, size, kind):
        lib.memcpy_calls.append((dst.value, src.value, size.value, kind.value))
        return 0

    def cuda_malloc(ptr_pp, size):
        ctypes.cast(ptr_pp, ctypes.POINTER(ctypes.c_void_p))[0] = mapped_ptr
        return 0

    def cuda_free(ptr):
        return 0

    def cuda_register_image(res_pp, image, target, flags):
        ctypes.cast(res_pp, ctypes.POINTER(ctypes.c_void_p))[0] = 0xBEEF02
        return 0

    def cuda_get_mapped_array(array_pp, res, array_idx, mip_level):
        ctypes.cast(array_pp, ctypes.POINTER(ctypes.c_void_p))[0] = 0xCAFE01
        return 0

    def cuda_memcpy_2d_from_array(dst, dpitch, src, w_off, h_off, width, height, kind):
        lib.memcpy_calls.append(("from_array", dst.value, dpitch.value, src.value, width.value, height.value, kind.value))
        return 0

    def cuda_memcpy_2d_to_array(dst, w_off, h_off, src, spitch, width, height, kind):
        lib.memcpy_calls.append(("to_array", dst.value, src.value, spitch.value, width.value, height.value, kind.value))
        return 0

    lib.cudaGetDeviceCount.side_effect = cuda_get_device_count
    lib.cudaSetDevice.side_effect = cuda_set_device
    lib.cudaGetErrorString.side_effect = cuda_get_error_string
    lib.cudaGraphicsGLRegisterBuffer.side_effect = cuda_register
    lib.cudaGraphicsUnregisterResource.side_effect = cuda_unregister
    lib.cudaGraphicsMapResources.side_effect = cuda_map
    lib.cudaGraphicsUnmapResources.side_effect = cuda_unmap
    lib.cudaGraphicsResourceGetMappedPointer.side_effect = cuda_get_ptr
    lib.cudaMemcpy.side_effect = cuda_memcpy
    lib.cudaMalloc.side_effect = cuda_malloc
    lib.cudaFree.side_effect = cuda_free
    lib.cudaGraphicsGLRegisterImage.side_effect = cuda_register_image
    lib.cudaGraphicsSubResourceGetMappedArray.side_effect = cuda_get_mapped_array
    lib.cudaMemcpy2DFromArray.side_effect = cuda_memcpy_2d_from_array
    lib.cudaMemcpy2DToArray.side_effect = cuda_memcpy_2d_to_array
    return lib


class TestCudaGLBuffer:
    """Tests for CudaGLBuffer registration, mapping, tensor views, and cleanup."""

    def test_invalid_gl_buffer_raises(self):
        with pytest.raises(ValueError, match="positive integer .glo"):
            CudaGLBuffer(SimpleNamespace(glo=0))
        with pytest.raises(ValueError, match="positive integer .glo"):
            CudaGLBuffer(SimpleNamespace(glo=True))
        with pytest.raises(ValueError, match="positive integer .glo"):
            CudaGLBuffer(SimpleNamespace())
        with pytest.raises(ValueError, match="Invalid access mode"):
            CudaGLBuffer(SimpleNamespace(glo=5), access="invalid")  # type: ignore[arg-type]

    def test_access_modes_map_to_cuda_flags(self):
        recorded_flags = []
        fake_lib = _make_fake_cudart()

        def capture_register(res_pp, glo, flags):
            recorded_flags.append(flags.value)
            ctypes.cast(res_pp, ctypes.POINTER(ctypes.c_void_p))[0] = 0xBEEF01
            return 0

        fake_lib.cudaGraphicsGLRegisterBuffer.side_effect = capture_register

        with patch("spatialhub.core.cuda_gl._load_cudart", return_value=fake_lib):
            CudaGLBuffer(SimpleNamespace(glo=1), access="read_write").release()
            CudaGLBuffer(SimpleNamespace(glo=2), access="read_only").release()
            CudaGLBuffer(SimpleNamespace(glo=3), access="write_discard").release()

        assert recorded_flags == [0, 1, 2]

    def test_missing_cudart_raises(self):
        with patch("spatialhub.core.cuda_gl._load_cudart", return_value=None):
            with pytest.raises(RuntimeError, match="cudart"):
                CudaGLBuffer(SimpleNamespace(glo=5))

    def test_map_unmap_and_mapped_tensor_lifecycle(self):
        fake_lib = _make_fake_cudart(mapped_ptr=0xABCD0000, mapped_size=256)
        gl_buf = SimpleNamespace(glo=7)

        with patch("spatialhub.core.cuda_gl._load_cudart", return_value=fake_lib):
            with CudaGLBuffer(gl_buf, device_id=1) as interop:
                assert interop.device_id == 1
                assert not interop.is_mapped

                with interop.mapped_tensor((2, 4, 4), np.float32) as dt:
                    assert interop.is_mapped
                    assert isinstance(dt, CudaGLTensor)
                    assert dt.device == "cuda"
                    assert dt.device_id == 1
                    assert dt.data_ptr() == 0xABCD0000

                    arr = dt.numpy()
                    assert arr.shape == (2, 4, 4)
                    assert arr.dtype == np.float32
                    assert len(fake_lib.memcpy_calls) == 1
                    assert fake_lib.memcpy_calls[0][1:] == (0xABCD0000, 128, 2)

                assert not interop.is_mapped
                with pytest.raises(RuntimeError):
                    dt.data_ptr()
                with pytest.raises(RuntimeError):
                    dt.numpy()

                # as_tensor requires an active map
                with pytest.raises(RuntimeError, match="must be mapped"):
                    interop.as_tensor((2, 4, 4), np.float32)

                # nested mapped() preserves outer mapped state and allows as_tensor()
                with interop.mapped():
                    assert interop.is_mapped
                    view = interop.as_tensor((2, 4, 4), np.float32)
                    assert view.data_ptr() == 0xABCD0000
                    with interop.mapped():
                        assert interop.is_mapped
                    assert interop.is_mapped
                assert not interop.is_mapped

                # oversizing view inside mapped_tensor raises ValueError and unmaps cleanly
                with pytest.raises(ValueError, match="exceeds mapped buffer size"):
                    with interop.mapped_tensor((100, 100), np.float32):
                        pass
                assert not interop.is_mapped

        assert fake_lib.cudaGraphicsUnregisterResource.call_count == 1
        with pytest.raises(RuntimeError, match="released"):
            interop.map()

    def test_map_failure_unmaps_cleanly(self):
        fake_lib = _make_fake_cudart()
        fake_lib.cudaGraphicsResourceGetMappedPointer.side_effect = lambda *args: 30
        gl_buf = SimpleNamespace(glo=3)

        with patch("spatialhub.core.cuda_gl._load_cudart", return_value=fake_lib):
            interop = CudaGLBuffer(gl_buf)
            with pytest.raises(RuntimeError, match="cudaGraphicsResourceGetMappedPointer failed"):
                interop.map()
            assert not interop.is_mapped
            assert fake_lib.cudaGraphicsUnmapResources.call_count == 1
            interop.release()

    def test_copy_from_cuda_tensor_and_validation(self):
        fake_lib = _make_fake_cudart(mapped_ptr=0x10000, mapped_size=64)
        gl_buf = SimpleNamespace(glo=9)

        with patch("spatialhub.core.cuda_gl._load_cudart", return_value=fake_lib):
            with CudaGLBuffer(gl_buf) as interop:
                src_dt = CudaGLTensor(0x20000, shape=(4, 4), dtype=np.float32)
                interop.copy_from(src_dt)
                assert fake_lib.memcpy_calls == [(0x10000, 0x20000, 64, 3)]
                assert not interop.is_mapped

                cpu_dt = DeviceTensor(np.zeros((4, 4), dtype=np.float32))
                with pytest.raises(ValueError, match="Expected a CUDA tensor"):
                    interop.copy_from(cpu_dt)

                too_big = CudaGLTensor(0x20000, shape=(8, 4), dtype=np.float32)
                with pytest.raises(ValueError, match="exceeds mapped buffer size"):
                    interop.copy_from(too_big)

                with pytest.raises(ValueError, match="exceeds source tensor"):
                    interop.copy_from(src_dt, nbytes=src_dt.nbytes + 4)

                other_gpu = CudaGLTensor(0x20000, shape=(4, 4), dtype=np.float32, device_id=1)
                with pytest.raises(ValueError, match="Device mismatch"):
                    interop.copy_from(other_gpu)

            with CudaGLBuffer(gl_buf, access="read_only") as ro_interop:
                with pytest.raises(ValueError, match="access='read_only'"):
                    ro_interop.copy_from(src_dt)

    def test_cuda_gl_tensor_validation_and_release(self):
        with pytest.raises(TypeError, match="integer"):
            CudaGLTensor(True, shape=(1, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="positive"):
            CudaGLTensor(0, shape=(1, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="positive"):
            CudaGLTensor(-16, shape=(1, 3), dtype=np.float32)

        t = CudaGLTensor(0x20000, shape=(2, 3), dtype=np.float32, device_id=0)
        assert t.is_gpu and not t.is_cpu
        with pytest.raises(ValueError, match="Unable to avoid copy"):
            np.array(t, copy=False)
        t.release()
        with pytest.raises(RuntimeError, match="released"):
            t.data_ptr()
        with pytest.raises(RuntimeError, match="released"):
            t.numpy()


class TestCudaGLBufferIsSupported:
    """Tests for CudaGLBuffer.is_supported capability detection and safe fallbacks."""

    def test_rejects_none_and_non_nvidia_vendor(self):
        assert CudaGLBuffer.is_supported(None) is False
        non_nv_ctx = SimpleNamespace(info={"GL_VENDOR": "Intel(R) UHD Graphics"})
        assert CudaGLBuffer.is_supported(non_nv_ctx) is False

    def test_nvidia_probe_success_and_cleanup(self):
        fake_lib = _make_fake_cudart(mapped_ptr=0x50000, mapped_size=16)
        fake_gl_buf = MagicMock()
        fake_gl_buf.glo = 11
        nv_ctx = MagicMock()
        nv_ctx.info = {"GL_VENDOR": "NVIDIA Corporation"}
        nv_ctx.buffer.return_value = fake_gl_buf

        with patch("spatialhub.core.cuda_gl._load_cudart", return_value=fake_lib):
            assert CudaGLBuffer.is_supported(nv_ctx, device_id=0) is True
            assert CudaGLTexture.is_supported(nv_ctx, device_id=0) is True

        assert nv_ctx.buffer.call_count == 2
        assert fake_gl_buf.release.call_count == 2
        assert fake_lib.cudaGraphicsUnregisterResource.call_count == 2

    def test_nvidia_probe_missing_cudart_or_device_returns_false(self):
        nv_ctx = SimpleNamespace(info={"GL_VENDOR": "NVIDIA Corporation"})
        with patch("spatialhub.core.cuda_gl._load_cudart", return_value=None):
            assert CudaGLBuffer.is_supported(nv_ctx) is False

        fake_lib = _make_fake_cudart(device_count=1)
        with patch("spatialhub.core.cuda_gl._load_cudart", return_value=fake_lib):
            assert CudaGLBuffer.is_supported(nv_ctx, device_id=2) is False

    def test_real_moderngl_probe_returns_bool(self):
        if not _HAS_MODERNGL:
            pytest.skip("moderngl is not installed")
        try:
            ctx = moderngl.create_standalone_context()
        except Exception as exc:
            pytest.skip(f"OpenGL standalone context unavailable: {exc}")
        try:
            result = CudaGLBuffer.is_supported(ctx)
            assert isinstance(result, bool)
        finally:
            ctx.release()


class TestCudaGLTexture:
    """Tests for CudaGLTexture registration, 2D array staging, tensor views, and cleanup."""

    def test_invalid_gl_texture_raises(self):
        with pytest.raises(ValueError, match="width/height"):
            CudaGLTexture(SimpleNamespace(glo=1, width=0, height=4, components=3, dtype="f4"))
        with pytest.raises(ValueError, match="components"):
            CudaGLTexture(SimpleNamespace(glo=1, width=4, height=4, components=0, dtype="f4"))
        with pytest.raises(ValueError, match="Unsupported gl_texture dtype"):
            CudaGLTexture(SimpleNamespace(glo=1, width=4, height=4, components=3, dtype="bad"))

    def test_read_write_mapped_tensor_lifecycle_and_cleanup(self):
        fake_lib = _make_fake_cudart(mapped_ptr=0xABCD0000)
        gl_tex = SimpleNamespace(glo=11, width=4, height=3, components=3, dtype="f4")

        with patch("spatialhub.core.cuda_gl._load_cudart", return_value=fake_lib):
            with CudaGLTexture(gl_tex, device_id=0, access="read_write") as interop:
                assert interop.gl_texture is gl_tex
                assert interop.shape == (3, 4, 3)
                assert interop.dtype == np.dtype(np.float32)
                assert interop.nbytes == 3 * 4 * 3 * 4

                with interop.mapped_tensor() as dt:
                    assert interop.is_mapped
                    assert dt.shape == (3, 4, 3)
                    assert dt.dtype == np.float32
                    assert dt.data_ptr() == 0xABCD0000
                    assert fake_lib.memcpy_calls[0] == ("from_array", 0xABCD0000, 48, 0xCAFE01, 48, 3, 3)

                    arr = dt.numpy()
                    assert arr.shape == (3, 4, 3)
                    assert fake_lib.memcpy_calls[1][1:] == (0xABCD0000, 144, 2)

                assert not interop.is_mapped
                # unmap writes staging buffer back to GL texture array
                assert fake_lib.memcpy_calls[2] == ("to_array", 0xCAFE01, 0xABCD0000, 48, 48, 3, 3)
                with pytest.raises(RuntimeError):
                    dt.data_ptr()

        assert fake_lib.cudaFree.call_count == 1
        assert fake_lib.cudaGraphicsUnregisterResource.call_count == 1

    def test_read_only_and_write_discard_and_copy_from(self):
        fake_lib = _make_fake_cudart(mapped_ptr=0xABCD0000)
        gl_tex = SimpleNamespace(glo=12, width=4, height=2, components=4, dtype="f1")

        with patch("spatialhub.core.cuda_gl._load_cudart", return_value=fake_lib):
            with CudaGLTexture(gl_tex, access="read_only") as ro_tex:
                with ro_tex.mapped_tensor() as dt:
                    assert dt.shape == (2, 4, 4)
                    assert dt.dtype == np.uint8
                # read_only copies from array on map, skips write-back on unmap
                assert [c[0] for c in fake_lib.memcpy_calls] == ["from_array"]

                src_dt = CudaGLTensor(0x20000, shape=(2, 4, 4), dtype=np.uint8)
                with pytest.raises(ValueError, match="access='read_only'"):
                    ro_tex.copy_from(src_dt)

            fake_lib.memcpy_calls.clear()
            with CudaGLTexture(gl_tex, access="write_discard") as wd_tex:
                src_dt = CudaGLTensor(0x20000, shape=(2, 4, 4), dtype=np.uint8)
                wd_tex.copy_from(src_dt)
                # write_discard skips from_array and copy_from copies directly to mapped_array
                assert fake_lib.memcpy_calls == [("to_array", 0xCAFE01, 0x20000, 16, 16, 2, 3)]

    def test_malloc_failure_unregisters_resource(self):
        fake_lib = _make_fake_cudart()
        fake_lib.cudaMalloc.side_effect = lambda *args: 2
        gl_tex = SimpleNamespace(glo=13, width=4, height=4, components=3, dtype="f4")

        with patch("spatialhub.core.cuda_gl._load_cudart", return_value=fake_lib):
            with pytest.raises(RuntimeError, match="cudaMalloc failed"):
                CudaGLTexture(gl_tex)
            assert fake_lib.cudaGraphicsUnregisterResource.call_count == 1

    def test_buffer_raw_ptr_and_texture_partial_write_and_fallback(self):
        from spatialhub.core import write_gl_buffer

        fake_lib = _make_fake_cudart(mapped_ptr=0xABCD0000, mapped_size=256)
        gl_buf = SimpleNamespace(glo=14)
        gl_tex = SimpleNamespace(glo=15, width=4, height=4, components=3, dtype="f4")

        with patch("spatialhub.core.cuda_gl._load_cudart", return_value=fake_lib):
            with CudaGLBuffer(gl_buf) as buf_interop:
                buf_interop.copy_from(0x30000, nbytes=128)
                assert fake_lib.memcpy_calls == [(0xABCD0000, 0x30000, 128, 3)]
                buf_interop.unmap()  # idempotent when already unmapped

            fake_lib.memcpy_calls.clear()
            with CudaGLTexture(gl_tex, access="read_write") as tex_interop:
                with tex_interop.mapped_tensor((4, 4, 3), np.float32) as view:
                    assert view.shape == (4, 4, 3)
                    assert tex_interop.as_tensor((1, 4, 4, 3), np.float32).shape == (1, 4, 4, 3)

                fake_lib.memcpy_calls.clear()
                tex_interop.copy_from(0x40000, nbytes=32)  # partial byte count uses staging + write-back on unmap
                assert fake_lib.memcpy_calls[0][0] == "from_array"
                assert (0xABCD0000, 0x40000, 32, 3) in fake_lib.memcpy_calls
                assert fake_lib.memcpy_calls[-1][0] == "to_array"

        # write_gl_buffer falls back to host buffer write when interop=None even for GPU tensors
        host_arr = np.arange(6, dtype=np.float32).reshape(2, 3)
        fake_gpu_dt = SimpleNamespace(
            device="cuda",
            numpy=lambda: host_arr,
        )
        fake_gl_sink = MagicMock()
        write_gl_buffer(fake_gl_sink, fake_gpu_dt, interop=None)  # type: ignore[arg-type]
        fake_gl_sink.write.assert_called_once_with(np.ascontiguousarray(host_arr).tobytes())

"""Unit and integration tests for DepthUnprojector and tiered GL upload."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import onnxruntime as ort
import pytest

from spatialhub.core import DeviceTensor, write_gl_buffer
from spatialhub.graphops import DepthUnprojector
from spatialhub.graphops.blocks import normalized_ray_grid
from spatialhub.utils.camera import unproject_depth_map


class TestDepthUnprojector:
    """Tests ray-grid unprojection parity, depth masking, flatten mode, and CUDA execution."""

    def test_validation(self):
        K = np.eye(3, dtype=np.float32)
        with pytest.raises(ValueError, match="positive"):
            DepthUnprojector(0, 4, K, providers="cpu")
        with pytest.raises(ValueError, match="Focal lengths"):
            DepthUnprojector(4, 4, np.zeros((3, 3), dtype=np.float32), providers="cpu")

    def test_parity_with_utils_unproject_depth_map(self):
        K = np.array([[500.0, 0.0, 2.0], [0.0, 500.0, 1.5], [0.0, 0.0, 1.0]], dtype=np.float32)
        depth = np.array(
            [
                [0.0, 1.0, 2.0, 3.0],
                [4.0, 100.0, 1.5, 2.5],
                [0.5, 0.8, 1.2, 5.0],
            ],
            dtype=np.float32,
        )
        expected = unproject_depth_map(depth, K, z_min=0.1, z_max=10.0)

        with DepthUnprojector(3, 4, K, z_min=0.1, z_max=10.0, providers="cpu") as unproj:
            out_dt = unproj.run(depth, sync=True)
            assert out_dt.shape == (1, 3, 4, 3)
            np.testing.assert_allclose(out_dt.numpy()[0], expected, rtol=1e-5, atol=1e-5)

        with DepthUnprojector(3, 4, K, z_min=0.1, z_max=10.0, flatten=True, providers="cpu") as flat_unproj:
            flat_dt = flat_unproj.run(depth, sync=True)
            assert flat_dt.shape == (1, 12, 3)
            np.testing.assert_allclose(flat_dt.numpy()[0], expected.reshape(12, 3), rtol=1e-5, atol=1e-5)

    def test_cuda_unprojection_and_tiered_gl_upload(self):
        K = np.array([[100.0, 0.0, 1.0], [0.0, 100.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        grid = normalized_ray_grid(3, 4, K)
        assert grid.shape == (1, 3, 3, 4)

        # fallback path writes host bytes when interop is None
        fake_gl_buf = MagicMock()
        cpu_dt = DeviceTensor.from_numpy(np.ones((1, 4, 3), dtype=np.float32))
        write_gl_buffer(fake_gl_buf, cpu_dt, interop=None)
        fake_gl_buf.write.assert_called_once()

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            return

        depth = np.full((1, 1, 3, 4), 2.0, dtype=np.float32)
        with DepthUnprojector(3, 4, K, flatten=True, providers="cuda") as unproj:
            pts_gpu = unproj.run(depth, sync=True)
            assert pts_gpu.device == "cuda"
            assert pts_gpu.shape == (1, 12, 3)

            # fast path calls interop.copy_from when interop is provided and tensor is on cuda
            fake_interop = MagicMock()
            write_gl_buffer(fake_gl_buf, pts_gpu, interop=fake_interop)
            fake_interop.copy_from.assert_called_once_with(pts_gpu)

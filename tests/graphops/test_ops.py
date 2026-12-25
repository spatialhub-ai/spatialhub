"""Unit and integration tests for L2Normalizer, CosineSimilarity, and TopK."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
import pytest

from spatialhub.core import DeviceTensor, TensorPool
from spatialhub.graphops import CosineSimilarity, L2Normalizer, TopK


class TestL2Normalizer:
    """Tests L2 normalization across dtypes, ranks, overflow cases, and zero vectors."""

    def test_validation_errors(self):
        with pytest.raises(ValueError, match="ndim"):
            L2Normalizer(ndim=0, providers="cpu")
        with pytest.raises(ValueError, match="input_dtype"):
            L2Normalizer(input_dtype=np.uint8, providers="cpu")
        with pytest.raises(ValueError, match="eps"):
            L2Normalizer(eps=0.0, providers="cpu")

        with L2Normalizer(ndim=2, providers="cpu") as norm:
            with pytest.raises(ValueError, match="2D"):
                norm.run(np.ones((2, 3, 4), dtype=np.float32))
            with pytest.raises(TypeError, match="dtype"):
                norm.run(np.ones((2, 4), dtype=np.float16))

    def test_fp32_and_zero_vector_guard(self):
        raw = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        with L2Normalizer(providers="cpu") as norm:
            out_dt = norm.run(raw, sync=True)
            assert isinstance(out_dt, DeviceTensor)
            assert out_dt.shape == (2, 3)
            assert out_dt.dtype == np.float32
            arr = out_dt.numpy()
            np.testing.assert_allclose(arr[0], [0.6, 0.8, 0.0], atol=1e-5)
            np.testing.assert_allclose(arr[1], [0.0, 0.0, 0.0], atol=1e-6)

    def test_fp16_casts_to_fp32_and_prevents_overflow(self):
        # 300^2 = 90000 overflows float16 max (65504); Cast to float32 before squaring avoids inf/nan
        raw_fp16 = np.array([[300.0, -400.0, 0.0, 0.0]], dtype=np.float16)
        with L2Normalizer(input_dtype=np.float16, providers="cpu") as norm:
            out_dt = norm.run(raw_fp16, sync=True)
            assert out_dt.dtype == np.float32
            arr = out_dt.numpy()
            assert np.all(np.isfinite(arr))
            np.testing.assert_allclose(arr[0], [0.6, -0.8, 0.0, 0.0], atol=1e-3)

    def test_ranks_and_high_dim_descriptors(self):
        rng = np.random.default_rng(42)

        vec_1d = rng.standard_normal((384,)).astype(np.float32)
        with L2Normalizer(ndim=1, providers="cpu") as norm:
            out_1d = norm.run(vec_1d, sync=True).numpy()
            assert out_1d.shape == (384,)
            np.testing.assert_allclose(np.linalg.norm(out_1d), 1.0, atol=1e-5)

        normals_4d = rng.standard_normal((2, 8, 8, 3)).astype(np.float32)
        with L2Normalizer(ndim=4, providers="cpu") as norm:
            out_4d = norm.run(normals_4d, sync=True).numpy()
            assert out_4d.shape == (2, 8, 8, 3)
            norms = np.linalg.norm(out_4d, axis=-1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_out_buffer_writes_into_cuda_tensor_pool_slice(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            pytest.skip("CUDAExecutionProvider is not available")

        batch_a = np.array([[3.0, 4.0, 0.0], [0.0, 3.0, 4.0]], dtype=np.float32)
        batch_b = np.array([[5.0, 0.0, 12.0]], dtype=np.float32)
        with TensorPool(3, (3,), np.float32, device="cuda", memory_format="generic") as pool:
            bank = pool.acquire(3)
            assert bank is not None
            with L2Normalizer(providers="cuda") as norm:
                norm.run(batch_a, out=bank[0:2], sync=False)
                norm.run(batch_b, out=bank[2:3], sync=True)
                # Subsequent auto-bound call still works after clear_binding()
                auto_out = norm.run(batch_b, sync=True)
                auto_np = auto_out.numpy()
            np.testing.assert_allclose(bank.numpy()[0], [0.6, 0.8, 0.0], atol=1e-5)
            np.testing.assert_allclose(bank.numpy()[1], [0.0, 0.6, 0.8], atol=1e-5)
            np.testing.assert_allclose(bank.numpy()[2], [5.0 / 13.0, 0.0, 12.0 / 13.0], atol=1e-5)
            np.testing.assert_allclose(auto_np[0], [5.0 / 13.0, 0.0, 12.0 / 13.0], atol=1e-5)


class TestCosineSimilarityAndTopK:
    """Tests pairwise cosine similarity and TopK composition, including DeviceTensor slicing."""

    def test_validation_errors(self):
        with CosineSimilarity(providers="cpu") as sim_op, TopK(providers="cpu") as topk_op:
            q = np.ones((2, 4), dtype=np.float32)
            with pytest.raises(ValueError, match="dim mismatch"):
                sim_op.run(q, np.ones((3, 5), dtype=np.float32))
            with pytest.raises(ValueError, match="2D"):
                sim_op.run(np.ones((4,), dtype=np.float32), np.ones((3, 4), dtype=np.float32))
            with pytest.raises(TypeError, match="dtype"):
                sim_op.run(np.ones((2, 4), dtype=np.float16), np.ones((3, 4), dtype=np.float32))
            with pytest.raises(ValueError, match="k must be positive"):
                topk_op.run(np.ones((2, 3), dtype=np.float32), k=0)
            with pytest.raises(ValueError, match="empty"):
                topk_op.run(np.zeros((2, 0), dtype=np.float32), k=1)
            with pytest.raises(TypeError, match="dtype"):
                topk_op.run(np.ones((2, 3), dtype=np.float16), k=1)

    def test_similarity_signed_values_and_singleton_shapes(self):
        db = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
        q = np.array([[1.0, 0.0]], dtype=np.float32)

        with CosineSimilarity(providers="cpu") as sim_op:
            sim = sim_op.run(q, db, sync=True).numpy()
            assert sim.shape == (1, 3)
            np.testing.assert_allclose(sim[0], [1.0, 0.0, -1.0], atol=1e-5)

            single = sim_op.run(q, db[:1], sync=True).numpy()
            assert single.shape == (1, 1)
            np.testing.assert_allclose(single[0, 0], 1.0, atol=1e-5)

    def test_topk_dynamic_k_shrink_grow_and_smallest(self):
        scores = np.array(
            [
                [-0.9, 0.5, -0.2, 0.0],
                [0.1, 0.8, 0.3, -0.5],
            ],
            dtype=np.float32,
        )

        with TopK(largest=True, sorted=True, providers="cpu") as topk_op:
            for k, expected_idx in [
                (3, [[1, 3, 2], [1, 2, 0]]),
                (1, [[1], [1]]),
                (2, [[1, 3], [1, 2]]),
                (10, [[1, 3, 2, 0], [1, 2, 0, 3]]),
            ]:
                s_dt, i_dt = topk_op.run(scores, k=k, sync=True)
                assert s_dt.shape == (2, min(k, 4))
                assert i_dt.dtype == np.int64
                np.testing.assert_array_equal(i_dt.numpy(), expected_idx)

        with TopK(largest=False, sorted=True, providers="cpu") as min_op:
            s_dt, i_dt = min_op.run(scores, k=2, sync=True)
            np.testing.assert_array_equal(i_dt.numpy(), [[0, 2], [3, 0]])
            np.testing.assert_allclose(s_dt.numpy(), [[-0.9, -0.2], [-0.5, 0.1]], atol=1e-5)

    def test_topk_higher_and_lower_ranks(self):
        vec = np.array([0.2, 0.9, -0.4, 0.5], dtype=np.float32)
        with TopK(ndim=1, providers="cpu") as topk_1d:
            s_dt, i_dt = topk_1d.run(vec, k=2, sync=True)
            np.testing.assert_array_equal(i_dt.numpy(), [1, 3])
            np.testing.assert_allclose(s_dt.numpy(), [0.9, 0.5], atol=1e-5)

        tensor_3d = np.arange(2 * 3 * 5, dtype=np.float32).reshape(2, 3, 5)
        with TopK(ndim=3, providers="cpu") as topk_3d:
            s_dt, i_dt = topk_3d.run(tensor_3d, k=2, sync=True)
            assert s_dt.shape == (2, 3, 2)
            assert i_dt.shape == (2, 3, 2)
            np.testing.assert_array_equal(i_dt.numpy()[..., 0], np.full((2, 3), 4))

    def test_cuda_normalize_slice_similarity_topk_dynamic_k_chain(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            pytest.skip("CUDAExecutionProvider is not available")

        rng = np.random.default_rng(0)
        raw = rng.standard_normal((8, 64)).astype(np.float16)

        with (
            L2Normalizer(input_dtype=np.float16, providers="cuda") as norm_op,
            CosineSimilarity(providers="cuda") as sim_op,
            TopK(providers="cuda") as topk_op,
        ):
            bank_gpu = norm_op.run(raw, sync=False)
            assert bank_gpu.device == "cuda"

            # causal retrieval via zero-copy DeviceTensor slicing (no mask needed)
            query_gpu = bank_gpu[6:7]
            past_gpu = bank_gpu[:4]
            sim_gpu = sim_op.run(query_gpu, past_gpu, sync=False)
            assert sim_gpu.device == "cuda"

            for k in (3, 1, 2):
                scores_gpu, indices_gpu = topk_op.run(sim_gpu, k=k, sync=True)
                assert scores_gpu.device == "cuda"
                assert indices_gpu.device == "cuda"
                assert scores_gpu.shape == (1, k)
                assert np.all(indices_gpu.numpy() < 4)

    def test_combined_l2_similarity_topk_graph_builder(self):
        from spatialhub.core import GraphBuilder, IOBindingRunner
        from spatialhub.graphops.blocks import cosine_similarity, l2_normalize, topk

        gb = GraphBuilder("combined_vpr_search")
        q = gb.input("queries", np.float16, ("Q", "D"))
        db = gb.input("database", np.float32, ("N", "D"))
        k = gb.input("k", np.int64, (1,))
        sim = cosine_similarity(gb, l2_normalize(gb, q), l2_normalize(gb, db))
        scores, indices = topk(gb, sim, k)

        queries = np.array([[10.0, 0.0, 0.0], [0.0, 5.0, 5.0]], dtype=np.float16)
        database = np.array([[1.0, 1.0, 0.0], [3.0, 0.0, 0.0], [0.0, 2.0, 2.0]], dtype=np.float32)
        with IOBindingRunner.from_bytes(gb.build({"scores": scores, "indices": indices}), providers="cpu") as runner:
            out = runner.run({"queries": queries, "database": database, "k": np.array([2], np.int64)}, sync=True)
        np.testing.assert_array_equal(out["indices"].numpy(), [[1, 0], [2, 0]])
        np.testing.assert_allclose(out["scores"].numpy()[:, 0], [1.0, 1.0], atol=1e-4)

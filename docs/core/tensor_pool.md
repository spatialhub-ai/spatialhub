# Tensor Pool

Think about what happens in a live multi-stage video loop:

- Frame 1 detects **3** objects -> Stage 2 runs on batch size `3`.
- Frame 2 detects **14** objects -> Stage 2 runs on batch size `14`.
- Frame 3 detects **0** objects -> Stage 2 is skipped.
- Frame 4 detects **7** objects -> Stage 2 runs on batch size `7`.

In offline scripts, asking the GPU driver to allocate fresh memory whenever the batch size changes is fine. In a real-time `30–60 FPS` loop, constantly allocating new buffers—and forcing engines like TensorRT to compile or switch execution plans for every integer batch size `1..32`—causes sudden frame drops (`p95`/`p99` latency spikes).

**`TensorPool`** solves this with a simple idea: **allocate one fixed-capacity block of GPU memory once at startup**, then slice out just the `K` rows needed on each frame with zero new allocations.

---

## Memory Layout

Imagine reserving a parking lot with `max_batch = 32` spots once at startup. When 5 objects arrive on Frame 1, `pool.acquire(5)` hands you a view of slots `0..4` (`pool[:5]`)—**not a single byte of new GPU memory is allocated**. When 0 objects arrive (`count=0`), `pool.acquire(0)` returns `None`.

![TensorPool Memory Layout and Bucketed Slicing](../assets/core_tensor_pool_layout.svg)

```python title="tensor_pool_basics.py"
import numpy as np
import onnxruntime as ort
from spatialhub.core import TensorPool

dev = "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"

with TensorPool(
    max_batch=32,
    sample_shape=(3, 224, 224),
    dtype=np.float32,
    device=dev,
) as pool:
    # Frame 1: 5 objects -> zero-copy (5, 3, 224, 224) view at same base address
    batch_5 = pool.acquire(count=5)
    same_ptr = batch_5.data_ptr() == pool.backing.data_ptr()
    print("5 items:", batch_5.shape, "| Same address:", same_ptr)

    # Frame 2: 0 objects -> None
    batch_0 = pool.acquire(count=0)
    print("0 items:", batch_0)
```

!!! warning "Cap unconstrained detector counts before calling `acquire()`"
    `pool.acquire(count)` raises `ValueError` if `count > max_batch`. When your detector can occasionally return more objects than `max_batch`, keep the top-scoring detections (`boxes = boxes[:pool.max_batch]`) before acquiring a slot.

---

## Bound Outputs

`TensorPool` is especially useful for holding **model outputs** on CUDA without allocating fresh tensors on every `run()`.

When binding a pre-allocated pool to `IOBindingRunner`, pass the sized slice **`out_view = out_pool.acquire(K)`** (not the full `out_pool.backing` tensor) whenever $K$ is smaller than `max_batch`. That gives ONNX Runtime the exact `(K, 256)` shape it expects for that frame while still pointing directly into your pre-allocated buffer:

```python title="bind_output_pool.py"
import numpy as np
import onnxruntime as ort
from spatialhub.core import IOBindingRunner, TensorPool

if "CUDAExecutionProvider" in ort.get_available_providers():
    with (
        TensorPool(
            max_batch=32,
            sample_shape=(256,),
            dtype=np.float32,
            device="cuda",
        ) as out_pool,
        IOBindingRunner.from_model(
            "weights/embedder.onnx",
            providers="cuda",
        ) as embedder,
    ):
        roi_batch = np.zeros((5, 3, 224, 224), dtype=np.float32)

        # Acquire a zero-copy (5, 256) view and bind it as the output destination
        out_view = out_pool.acquire(count=len(roi_batch))
        if out_view is not None:
            embedder.bind_output("embeddings", buffer=out_view)
            embedder.run({"pixel_values": roi_batch}, sync=True)
            embeddings = out_view.numpy()
```

When the next frame has a different object count—say `2` instead of `5`—simply call `out_view = out_pool.acquire(2)` and `embedder.bind_output("embeddings", buffer=out_view)` before running. (Note: sliced output buffer binding applies to `"cuda"` buffers.)

---

## Dynamic Buckets

NVIDIA TensorRT runs fastest when dynamic batch sizes match a small menu of pre-compiled sizes—called **buckets**, such as `(1, 4, 8, 16, 32)`—instead of arbitrary counts like `5`, `13`, or `19`.

Passing `buckets=(1, 4, 8, 16, 32)` lets `pool.acquire_bucketed(count)` round `count` up to the next bucket (`5 -> 8`) and return `(bucket_view, valid_count)`—leaving rows `[5:8]` padded as shown in the lower section of the diagram above:

```python title="tensorrt_buckets.py"
import numpy as np
import onnxruntime as ort
from spatialhub.core import TensorPool

dev = "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"

with TensorPool(
    max_batch=32,
    sample_shape=(3, 224, 224),
    dtype=np.float32,
    device=dev,
    buckets=(1, 4, 8, 16, 32),
) as pool:
    # 5 objects round up to bucket 8
    bucket_view, valid_count = pool.acquire_bucketed(count=5)
    if bucket_view is not None:
        print("Bucket shape:", bucket_view.shape, "| Real items:", valid_count)
        # Keep only outputs[:valid_count] after inference!

    empty_view, empty_count = pool.acquire_bucketed(count=0)
```

!!! danger "Always slice `outputs[:valid_count]` after running a bucket"
    When `acquire_bucketed(5)` hands back an 8-row view, slots `[5:8]` contain leftover numbers from previous frames or uninitialized memory. If you pre-bind an output pool, bind length `8` (`out_pool.acquire(len(bucket_view))`), and always slice `outputs[:valid_count]` before reading or aggregating results.

---

## Next

Memory allocations are now steady across frames. Next, we solve the geometry half of multi-stage pipelines: how to map boxes, keypoints, and camera calibration cleanly back to original pixels in **[Tracking Coordinates & Calibration](spatial_transform.md)**.

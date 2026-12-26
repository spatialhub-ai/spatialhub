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

has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
dev = "cuda" if has_cuda else "cpu"

with TensorPool(
    (32, 3, 224, 224),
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
            (32, 256),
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

When the next frame has a different object count—say `2` instead of `5`—simply call `out_view = out_pool.acquire(2)` and `embedder.bind_output("embeddings", buffer=out_view)` before running.

---

## Supported Devices

`TensorPool` accepts only `device="cpu"` or `device="cuda"`. Because `pool.acquire(count)` creates a smaller leading-axis slice (`self._backing[:count]`) whose shape differs from the full allocated `OrtValue`, `view.ort_value` becomes `None`:

- **On `"cuda"`:** The slice exposes a linear CUDA virtual address (`data_ptr() + offset`), so ONNX Runtime can bind sub-ranges of the pool directly in VRAM.
- **On `"cpu"`:** The backing buffer wraps host NumPy memory, so `pool.acquire(count)` returns a standard zero-copy NumPy slice (`pool[:count]`) without reallocating host memory every frame.
- **On DirectML, CoreML, or OpenVINO:** DirectML returns opaque D3D12 resource handles rather than linear virtual pointers, and CoreML / OpenVINO manage internal device buffers without raw sub-buffer pointer binding. Pass `device="cpu"` to `TensorPool` on those machines even when inference runs on the hardware accelerator.

---

## Next

Memory allocations are now steady across frames. Next, we solve the geometry half of multi-stage pipelines: how to map boxes, keypoints, and camera calibration cleanly back to original pixels in **[Tracking Coordinates & Calibration](spatial_transform.md)**.

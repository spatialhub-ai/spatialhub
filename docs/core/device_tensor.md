# Device Tensors

In normal Python scripts, every image or table of numbers is a NumPy array sitting in **CPU RAM**. The moment you start running models on a CUDA GPU—and optionally sharing results with OpenGL—data can live in three completely different kinds of containers:

- **A NumPy array (`np.ndarray`)**: Lives in CPU RAM. Supports Python slicing like `arr[0:2]` and attributes like `.shape` and `.dtype`.
- **An ONNX Runtime `OrtValue`**: ONNX Runtime's native container for tensors in either CPU RAM or GPU VRAM. It stores GPU tensors nicely, **but you cannot slice it with `ort_val[0:2]` or reshape it directly in Python**.
- **A bare GPU memory address (`int`)**: A raw integer pointer returned by C/CUDA libraries or OpenGL interop. A bare number knows nothing about shape, data type, or when Python is allowed to free the memory.

**`DeviceTensor`** solves this mismatch by putting one consistent wrapper around all three storage types—tracking `shape`, `dtype`, `device`, `memory_format`, and `data_ptr()`—**without copying a single byte of memory**.

![DeviceTensor Storage Modes and Zero-Copy Slicing](../assets/core_memory_lifecycle.svg)

---

## Semantics

Before using `DeviceTensor`, keep one clear boundary in mind: it is a **memory handle and descriptor**, not a math library like NumPy or PyTorch.

- **What it handles**: Wrapping CPU NumPy arrays, GPU `OrtValue`s, and raw GPU pointers; passing them smoothly between models; taking zero-copy slices (`tensor[0:2]`); reshaping (`view()`); and copying back to NumPy (`.numpy()`).
- **What it leaves out**: Arithmetic (`a + b`), averages, matrix multiplication, and gradients. For compact arrays like bounding boxes, copy to CPU with `.numpy()` and use NumPy; for heavy GPU math, export the operation into an `.onnx` subgraph (covered next) or an OpenGL shader.

---

## Tensor Layouts

Cameras and neural networks write pixel dimensions in opposite orders:

- **OpenCV and cameras** put color channels last: `(Height, Width, Channels)` — called **`"hwc"`**.
- **Neural networks** usually put batch first and color channels second: `(Batch, Channels, Height, Width)` — called **`"nchw"`**.

`DeviceTensor` records an optional `memory_format` tag so helper functions can sanity-check your inputs and automatically adjust the tag when adding or removing a batch dimension:

| Tag | Meaning | Typical Example |
| :--- | :--- | :--- |
| `"hwc"` | `(Height, Width, Channels)` | A single RGB frame from `cv2` (`(1080, 1920, 3)`) |
| `"nhwc"` | `(Batch, Height, Width, Channels)` | A stack of raw RGB frames (`(4, 1080, 1920, 3)`) |
| `"chw"` | `(Channels, Height, Width)` | One normalized image sliced out of a batch (`(3, 640, 640)`) |
| `"nchw"` | `(Batch, Channels, Height, Width)` | Input and output tensors for ONNX vision models |
| `"hw"` | `(Height, Width)` | A single depth image or 2D segmentation mask |
| `"generic"` | Any other layout | Bounding boxes `(K, 4)`, feature vectors `(K, 256)`, 3D points `(N, M, 3)` |

---

## Initialization

A `DeviceTensor` never allocates GPU memory on its own—it wraps memory that already exists in one of three places. In everyday code, you mostly call `from_numpy()` on your starting image, and later stages return `DeviceTensor`s to you automatically.

=== "1. From a NumPy Array (Most Common)"

    Use `DeviceTensor.from_numpy()` to wrap a CPU array without making a duplicate copy in memory (`copy=False` by default):

    ```python title="wrap_numpy.py"
    import numpy as np
    from spatialhub.core import DeviceTensor, as_device_tensor

    frame_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    host_tensor = DeviceTensor.from_numpy(frame_rgb, memory_format="hwc")

    print("Shape:", host_tensor.shape, "| Device:", host_tensor.device)
    # Shape: (480, 640, 3) | Device: cpu

    # Helper that turns np.ndarray / OrtValue / DeviceTensor into a DeviceTensor
    normalized = as_device_tensor(frame_rgb, memory_format="hwc")
    ```

=== "2. From an ONNX Runtime OrtValue"

    Model outputs return wrapped `OrtValue`s automatically. If you create or receive an `ort.OrtValue` manually, wrap it with `DeviceTensor.from_ortvalue()`:

    ```python title="wrap_ortvalue.py"
    import numpy as np
    import onnxruntime as ort
    from spatialhub.core import DeviceTensor

    has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    dev = "cuda" if has_cuda else "cpu"
    ort_val = ort.OrtValue.ortvalue_from_shape_and_type(
        [2, 3, 224, 224],
        np.float32,
        dev,
        0,
    )

    gpu_tensor = DeviceTensor.from_ortvalue(
        ort_val,
        device_id=0,
        memory_format="nchw",
    )
    print("Shape:", gpu_tensor.shape, "| Is GPU:", gpu_tensor.is_gpu)
    ```

=== "3. From an External Pointer (Advanced)"

    When bridging external C/CUDA libraries (used internally by OpenGL sharing), `from_pointer()` attaches shape, dtype, `owner` (preventing Python from freeing the backing memory early), and an optional `host_downloader` callback (telling `.numpy()` how to read bytes back to CPU):

    ```python title="wrap_pointer.py"
    import numpy as np
    from spatialhub.core import DeviceTensor

    # CPU pointer demo (on GPU, pass a CUDA device memory address)
    backing = np.arange(6, dtype=np.float32).reshape(2, 3)
    raw_address = int(backing.ctypes.data)

    ext_tensor = DeviceTensor.from_pointer(
        raw_address,
        shape=(2, 3),
        dtype=np.float32,
        device="cpu",
        memory_format="generic",
        owner=backing,
        host_downloader=lambda dt: backing,
    )
    ```

---

## Zero-Copy Views

To understand why slicing along the batch axis is free, imagine four images sitting side by side in memory:

```
Memory:  [  Image 0  ][  Image 1  ][  Image 2  ][  Image 3  ]
         ^             ^
      base_ptr      base_ptr + byte_offset (for tensor[1:3])
```

Because every item along the **first axis (axis 0)** is stored as one unbroken block of bytes:

- Adding a batch dimension (`unsqueeze_batch()`), dropping a size-1 batch dimension (`squeeze_batch()`), or changing shape (`view()`) changes only the metadata—**0 bytes move**.
- Indexing `tensor[0]` or slicing `tensor[1:3]` just adds a `byte_offset` onto `base_ptr`. The new slice also holds an internal reference (`owner`) to the original tensor so Python keeps the backing GPU memory alive until all slices are gone.

```python title="zero_copy_views.py"
import numpy as np
from spatialhub.core import DeviceTensor

# 1. Add and remove a batch dimension (HWC <-> NHWC) without copying
frame = np.zeros((480, 640, 3), dtype=np.uint8)
img_dt = DeviceTensor.from_numpy(frame, memory_format="hwc")

batched = img_dt.unsqueeze_batch()   # (1, 480, 640, 3), format: "nhwc"
single = batched.squeeze_batch()     # (480, 640, 3),    format: "hwc"

# 2. Slice a batch on axis 0 without copying
batch_data = np.zeros((4, 3, 224, 224), dtype=np.float32)
batch = DeviceTensor.from_numpy(batch_data, memory_format="nchw")
first_item = batch[0]    # (3, 224, 224), format: "chw"
first_two = batch[0:2]   # (2, 3, 224, 224), format: "nchw"

print("Same base address:", first_two.data_ptr() == batch.data_ptr())
# Same base address: True
```

### Host Indexing

What if you write `tensor[::2]` (skipping every second item), `tensor[:, 10:20]` (cropping width inside each image), or `tensor[mask]` (filtering by booleans)? Those elements are no longer one contiguous block in memory—there are gaps between them.

Because `DeviceTensor` tracks a single `(data_ptr, shape)` pair without per-dimension strides, non-contiguous indexing on a GPU `DeviceTensor` automatically downloads the data via `.numpy()`, applies the slice in NumPy on CPU, and returns a CPU `DeviceTensor`.

---

## Host Readback

In many GPU libraries, passing a GPU object into a helper accidentally triggers a slow GPU-to-CPU copy behind your back. `DeviceTensor` avoids surprises by making every download explicit:

- **No silent `np.asarray()` copies**: Under NumPy 2.0 rules, `np.asarray(gpu_tensor, copy=False)` raises `ValueError` instead of quietly copying VRAM over PCIe.
- **Call `.numpy()` when you want a NumPy array**: On CPU tensors this returns the backing array immediately; on GPU tensors it copies to CPU and returns a fresh `np.ndarray` without caching stale frames.
- **Wrap in `spatialhub.structures` + `.cpu()`**: All dataclasses in `spatialhub.structures` (`DepthMap`, `InstanceSegmentation`, `FeatureEmbedding`, etc.) accept `DeviceTensor` directly for zero-copy validation/slicing on GPU and expose `.cpu()` to materialize NumPy arrays before calling `spatialhub.utils`.
- **Calling `.release()` vs. Python Garbage Collection**: You do **not** have to call `.release()` to prevent memory leaks—Python frees the `DeviceTensor` and its underlying `OrtValue` automatically when variables go out of scope. Call `.release()` when you want to free a large GPU buffer immediately inside a tight loop rather than waiting for Python's garbage collector.

```python title="download_and_release.py"
import numpy as np
from spatialhub.core import DeviceTensor, as_numpy

tensor = DeviceTensor.from_numpy(np.ones((2, 4), dtype=np.float32))
host_array = tensor.numpy()
# Safe helper: handles DeviceTensor, np.ndarray, OrtValue, or None
same_array = as_numpy(tensor)

tensor.release()  # Frees references immediately instead of waiting for GC
```

```python title="structures_gpu_to_cpu.py"
import numpy as np
from spatialhub.core import DeviceTensor
from spatialhub.structures import FeatureEmbedding

# Wrap a GPU ONNX output directly without post-processing or copying
gpu_out = DeviceTensor.from_numpy(np.ones((4, 384), dtype=np.float32))
emb_gpu = FeatureEmbedding(features=gpu_out, embedding_type="global")

subset_gpu = emb_gpu[:2]      # Zero-copy leading-batch slice
subset_cpu = subset_gpu.cpu() # Materializes np.ndarray for spatialhub.utils
```

!!! tip "What is cheap to download vs. what should stay on GPU"
    Downloading small arrays—like `(50, 4)` bounding boxes or `(50,)` class scores—with `.numpy()` takes microseconds and lets you use plain Python/NumPy logic. Keep large arrays (`1080p` images, dense feature maps, depth maps, point clouds) on the GPU.

---

## Next

Now that you have a unified handle (`DeviceTensor`) for CPU and GPU memory, the next chapter shows how **[Model Runner](iobinding_runner.md)** executes ONNX models directly on those tensors.

# Device Tensors

In NumPy pipelines, every image or coordinate table sits in CPU RAM as a NumPy `ndarray`. Once inference moves onto a GPU, ONNX Runtime holds tensors inside `ort.OrtValue` handles, which do not support Python slicing (`tensor[a:b]`) or reshaping directly.

`DeviceTensor` provides one descriptor over both storage types—tracking `shape`, `dtype`, `device`, `device_id`, `ort_value`, and `data_ptr()`—with explicit rules for when operations share memory and when they copy.

![DeviceTensor Storage Modes and Zero-Copy Slicing](../assets/core_memory_lifecycle.svg)

---

## Semantics

`DeviceTensor` is a memory handle and view container, not a numerical array library:

- **What it handles**: Wrapping `np.ndarray` or dense `ort.OrtValue` buffers, passing them between ONNX stages, taking zero-copy views (`view()`, `unsqueeze_batch()`, `squeeze_batch()`, axis-0 slices `dt[i]` and `dt[a:b]`), and converting back to host NumPy via `.numpy()`.
- **What sits outside its scope**: Elementwise arithmetic, reductions, gradients, and vendor-specific OpenGL interop handles (NVIDIA CUDA-OpenGL mapped pointers use `CudaGLTensor` inside `spatialhub.core.cuda_gl`).

---

## Initialization

`DeviceTensor` never allocates device buffers by itself. It wraps an existing `np.ndarray` or dense tensor `ort.OrtValue` through one constructor:

```python title="device_tensor_init.py"
import numpy as np
import onnxruntime as ort
from spatialhub.core import DeviceTensor, as_device_tensor

# Wrap a host NumPy array without copying bytes
rgb_frame = np.zeros((480, 640, 3), dtype=np.uint8)
host_tensor = DeviceTensor(rgb_frame)

# Wrap a dense ONNX Runtime OrtValue (CPU or device memory)
has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
target_dev = "cuda" if has_cuda else "cpu"
ort_tensor = ort.OrtValue.ortvalue_from_shape_and_type(
    [2, 3, 224, 224],
    np.float32,
    target_dev,
    0,
)
ort_wrapped = DeviceTensor(ort_tensor, device_id=0)

# Accept DeviceTensor, np.ndarray, or OrtValue uniformly
uniform_tensor = as_device_tensor(rgb_frame)
```

!!! note "Zero-copy mutation semantics"
    Wrapping a NumPy array shares its existing memory. Mutating `rgb_frame` in place modifies what `host_tensor` sees; pass `DeviceTensor(rgb_frame.copy())` when an independent host snapshot is required.

---

## Device Backends

`DeviceTensor` reads its `.device` attribute directly from the underlying storage rather than assuming a single GPU vendor:

| Storage Source | `device` | `device_id` | `is_cpu` / `is_gpu` |
| :--- | :--- | :--- | :--- |
| `np.ndarray` | `"cpu"` | `0` | `True` / `False` |
| `ort.OrtValue` on CPU | `"cpu"` | `0` | `True` / `False` |
| `ort.OrtValue` on device | `ort_value.device_name().lower()` | Caller `device_id` | `False` / `True` |

How multi-stage residency behaves across hardware backends in ONNX Runtime:

- **CUDA (`"cuda"`)**: Persistent `OrtValue` allocations reside in GPU VRAM, and linear `data_ptr() + offset` views keep axis-0 slices (`dt[a:b]`, `dt.view(...)`) on device across chained stages.
- **DirectML / CPU / Host-bound EPs**: When storage is a whole `ort.OrtValue` (`dt.ort_value` is not `None`), `IOBindingRunner` binds the `OrtValue` directly without copying to NumPy. Sub-buffer byte-offset pointer views (`data_ptr() + offset`) assume linear virtual addresses (such as CUDA) and should not be passed as raw pointers to handle-based drivers such as DirectX 12.

---

## Copy Behavior

Every operation on `DeviceTensor` follows deterministic copy vs. zero-copy rules:

| Operation | CPU Backing (`_host`) | Device Backing (`OrtValue`) | Resulting Device |
| :--- | :--- | :--- | :--- |
| `DeviceTensor(np_array)` | Zero-copy view of `np_array` | — | `"cpu"` |
| `DeviceTensor(ort_value)` | Zero-copy via `ort_value.numpy()` | Zero-copy handle | `ort_value.device_name()` |
| `dt.view(new_shape)` | Zero-copy if C-contiguous; raises `ValueError` if strided | Zero-copy view sharing root `OrtValue` | Unchanged |
| `dt.unsqueeze_batch()` | Calls `view((1, *shape))` (zero-copy if C-contiguous) | Zero-copy view | Unchanged |
| `dt.squeeze_batch()` | Calls `view(shape[1:])` if `ndim > 1` and `shape[0] == 1` | Zero-copy view | Unchanged |
| `dt[i]` (axis-0 int) | Zero-copy NumPy slice (`np.asarray(...)`) | Zero-copy byte-offset view | Unchanged |
| `dt[a:b]` (unit-step slice) | Zero-copy NumPy slice (`step is None` or `1`) | Zero-copy byte-offset view | Unchanged |
| `dt[::2]`, `dt[:, w0:w1]`, `dt[mask]` | Zero-copy NumPy view (or NumPy copy for fancy indexing) | Downloads via `.numpy()` and indexes on CPU | `"cpu"` |
| `dt.data_ptr()` | Zero-copy if C-contiguous; copies once via `np.ascontiguousarray` if strided | Base pointer + internal offset (zero-copy) | — |
| `dt.numpy()` | Returns backing `_host` (zero-copy) | Fresh host download (not cached) | `"cpu"` (`np.ndarray`) |
| `np.asarray(dt, copy=False)` | Zero-copy if dtype matches; raises `ValueError` on dtype mismatch | Raises `ValueError` (GPU download cannot avoid copy) | — |
| `as_numpy(value)` | Returns array unchanged or calls `.numpy()` | Downloads via `.numpy()` | `"cpu"` (`np.ndarray`) |

!!! important "When `dt.ort_value` becomes `None`"
    An unshifted `DeviceTensor(ort_tensor)` exposes `dt.ort_value`. After an axis-0 slice (`dt[1:3]`) or `.view(...)` that changes `shape` or internal byte offset, `dt.ort_value` returns `None` because the original `ort.OrtValue` still carries the unshifted base pointer and root shape.

---

## Zero-Copy Views

Leading-axis integer indexing (`dt[idx]`) and unit-step slicing (`dt[start:stop]`) cover one contiguous memory span, so `DeviceTensor` computes a byte offset (`base_ptr + start * element_stride * itemsize`) and retains a reference to the root tensor so backing storage stays alive until all child views are released.

```python title="device_tensor_views.py"
import numpy as np
from spatialhub.core import DeviceTensor

# 1. Promote and drop a singleton batch dimension without copying
rgb_frame = np.zeros((480, 640, 3), dtype=np.uint8)
frame_tensor = DeviceTensor(rgb_frame)
batched_frame = frame_tensor.unsqueeze_batch()  # (1, 480, 640, 3)
single_frame = batched_frame.squeeze_batch()    # (480, 640, 3)

# 2. Slice contiguous batches on axis 0 without copying
feature_vecs = np.zeros((4, 256), dtype=np.float32)
batch_tensor = DeviceTensor(feature_vecs)
first_row = batch_tensor[0]                     # (256,)
first_two = batch_tensor[0:2]                   # (2, 256)

same_addr = first_two.data_ptr() == batch_tensor.data_ptr()
print("Same base pointer:", same_addr)
```

Non-contiguous host arrays (such as `np.transpose(frame, (2, 0, 1))`) raise `ValueError` on `.view()` instead of copying silently:

```python title="strided_view_guard.py"
import numpy as np
from spatialhub.core import DeviceTensor

depth_grid = np.arange(12, dtype=np.float32).reshape(3, 4).T
strided_tensor = DeviceTensor(depth_grid)

try:
    strided_tensor.view((2, 6))
except ValueError as err:
    print("Blocked strided reshape:", err)
```

---

## Host Readback

- **Explicit download**: Call `dt.numpy()` (or `as_numpy(value)` when inputs may be `DeviceTensor`, `np.ndarray`, `ort.OrtValue`, or `None`). Device tensors never cache downloaded host arrays so subsequent runs never read stale frames.
- **NumPy 2.0 guard**: Passing `copy=False` (such as `np.array(gpu_tensor, copy=False)`) raises `ValueError` instead of triggering an unintended device-to-host transfer.
- **Manual cleanup**: Python garbage collection frees `DeviceTensor` and its backing storage automatically when all views leave scope. Call `dt.release()` inside tight loops to release large buffers immediately; subsequent calls to `.numpy()`, `.data_ptr()`, or `.view()` raise `RuntimeError`.

```python title="readback_and_release.py"
import numpy as np
from spatialhub.core import DeviceTensor, as_numpy

depth_map = np.ones((2, 4), dtype=np.float32)
depth_tensor = DeviceTensor(depth_map)

host_depth = depth_tensor.numpy()
same_depth = as_numpy(depth_tensor)

depth_tensor.release()
```

---

## Properties Reference

| Member | Kind | Description |
| :--- | :--- | :--- |
| `shape` | Property | Dimensions tuple `tuple[int, ...]` |
| `dtype` | Property | NumPy element `np.dtype` |
| `ndim` | Property | Rank `len(shape)` |
| `size` | Property | Total element count (`1` for 0-D scalars) |
| `nbytes` | Property | View size in bytes (`size * dtype.itemsize`) |
| `device` | Property | Storage device string (`"cpu"`, `"cuda"`, `"dml"`, ...) |
| `device_id` | Property | Accelerator ordinal (`0` for CPU) |
| `is_cpu` | Property | `True` when `device == "cpu"` |
| `is_gpu` | Property | `True` when `device != "cpu"` |
| `ort_value` | Property | Underlying `ort.OrtValue` when unshifted and full-shape, else `None` |
| `view(new_shape)` | Method | Zero-copy reshape over C-contiguous storage |
| `unsqueeze_batch()` | Method | Zero-copy `(1, *shape)` reshape |
| `squeeze_batch()` | Method | Zero-copy drop of leading size-1 axis when `ndim > 1` |
| `data_ptr()` | Method | Raw base address plus internal view offset |
| `numpy()` | Method | Host `np.ndarray` reference (CPU) or fresh download (GPU) |
| `release()` | Method | Clear storage and root parent references |

---

## Next

With `DeviceTensor` handling CPU and device storage uniformly, the next page covers **[Model Runner](iobinding_runner.md)** for executing ONNX sessions on those tensors.

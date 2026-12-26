# Session Execution

ONNX Runtime actually gives you two built-in ways to execute a model:

- **`session.run()`**: Takes NumPy arrays in CPU RAM and returns NumPy arrays in CPU RAM.
- **`session.io_binding()` / `OrtValue`**: Built directly into `onnxruntime-gpu`, letting you bind inputs and outputs directly in GPU VRAM so outputs pass from Model 1 to Model 2 without touching CPU memory.

You do not need `spatialhub.core` just to keep ONNX Runtime inference on the GPU—raw `io_binding()` already supports that. However, writing raw `IOBinding` code across multiple stages requires repetitive bookkeeping: tracking CUDA device ordinals, pinning Python objects so memory is not freed mid-inference, wrapping bare pointers, and deciding when output descriptors need re-binding. **`Session`** wraps a standard `ort.InferenceSession` (or loads a model directly) to turn that boilerplate into clean `DeviceTensor` calls.

=== "Standard session.run()"

    ```python title="standard_ort.py"
    # Simplest baseline: copies NumPy arrays CPU -> GPU -> CPU on every call
    out1 = session1.run(None, {"images": cpu_frame})[0]
    out2 = session2.run(None, {"features": out1})[0]
    ```

=== "Raw ORT io_binding()"

    ```python title="raw_ort_iobinding.py"
    # Keeps tensors on GPU natively, but requires manual descriptor management
    binding1 = session1.io_binding()
    binding1.bind_ortvalue_input("images", gpu_ort_frame)
    binding1.bind_output("embeddings", "cuda", 0)
    session1.run_with_iobinding(binding1)
    gpu_emb = binding1.get_outputs()[0]
    ```

=== "With Session"

    ```python title="session_chain.py"
    # Wraps the same ORT IOBinding with DeviceTensor views and lifecycle checks
    out1 = sess1.run({"images": gpu_frame}, sync=False)
    out2 = sess2.run({"features": out1["embeddings"]}, sync=True)
    scores = out2["logits"].numpy()
    ```

---

## Initialization

Pass a local `.onnx` path (or call `resolve_model_path()` first to fetch Hub models along with any companion external-weight files), serialized `bytes`, or an existing `ort.InferenceSession` directly to `Session(...)`.

Once loaded, `sess.inputs`, `sess.outputs`, `sess.providers`, `sess.input_names`, and `sess.output_names` tell you the exact input names, expected shapes, and data types (`float32` vs. `float16`) that the graph requires:

```python title="load_and_inspect.py"
from spatialhub.core import Session

with Session("weights/detector.onnx", providers="cuda") as sess:
    print("Running on:", sess.device, "| GPU index:", sess.device_id)
    print("Providers:", sess.providers)
    print("Inputs:", sess.inputs)
    print("Outputs:", sess.outputs)
```

If you already built an `ort.InferenceSession` elsewhere in your app, pass it directly to `Session(ort_session)`.

---

## Execution Providers

ONNX Runtime delegates graph operations to an **Execution Provider (EP)** such as CPU, NVIDIA CUDA, DirectML, AMD ROCm, Apple CoreML, Intel OpenVINO, or NVIDIA TensorRT. Pass a shorthand string instead of assembling provider dictionaries by hand:

| `providers` Argument | Hardware Order Tried | What Happens If Backend Is Missing |
| :--- | :--- | :--- |
| `None` | `CUDA -> ROCm -> DirectML -> CoreML -> OpenVINO -> TensorRT -> MIGraphX -> CPU` | Falls back quietly to CPU |
| `"cuda"` | `CUDA -> CPU` | Raises `RuntimeError` |
| `"dml"` or `"directml"` | `DirectML -> CPU` | Raises `RuntimeError` |
| `"rocm"` | `ROCm -> CPU` | Raises `RuntimeError` |
| `"coreml"` | `CoreML -> CPU` | Raises `RuntimeError` |
| `"openvino"` | `OpenVINO -> CPU` | Raises `RuntimeError` |
| `"tensorrt"` or `"trt"` | `TensorRT -> CUDA -> CPU` | Raises `RuntimeError` |
| `"gpu"` | Available GPU backends -> `CPU` | Raises `RuntimeError` if no GPU backend exists |
| `"cpu"` | `CPU` | Forces CPU execution |

You can also pass explicit ONNX Runtime provider names or `("ProviderName", options_dict)` tuples directly to `Session(...)`.

!!! tip "Choosing between `"cuda"`, `"tensorrt"`, and `None`"
    Use `"tensorrt"` (configured via `resolve_execution_providers()`) for heavy neural networks that gain significant speedups from TensorRT layer fusion. Leaving `providers=None` already prefers `"CUDAExecutionProvider"` ahead of `"TensorrtExecutionProvider"` so small helper subgraphs (such as preprocessing or depth unprojection) do not trigger slow TensorRT compilation checks on startup.

---

## Engine Caching

NVIDIA TensorRT optimizes ONNX graphs specifically for your exact GPU architecture by compiling a `.engine` binary. **Without saving it to disk, TensorRT recompiles from scratch every single time your process starts**, often taking 30 seconds to several minutes.

Configure TensorRT engine caching once with `resolve_execution_providers()` and pass the resulting provider list into `Session(...)`:

```python title="tensorrt_caching.py"
from pathlib import Path
import numpy as np
from spatialhub.core import (
    DeviceTensor,
    Session,
    resolve_execution_providers,
)

sample_input = DeviceTensor(np.zeros((1, 3, 640, 640), dtype=np.float32))
trt_providers = resolve_execution_providers(
    "tensorrt",
    trt_cache_dir=Path(".cache/trt"),
    trt_fp16=True,
)

with Session("weights/depth.onnx", providers=trt_providers) as sess:
    # Compiles and caches in .cache/trt on first launch; reloads quickly later
    outputs = sess.run({"images": sample_input}, sync=True)
    depth_map = outputs["depth"].numpy()
```

### Half Precision

When `trt_cache_dir` is set, `trt_fp16=True` is enabled by default. Running layers in 16-bit floating point (`FP16`) uses NVIDIA Tensor Cores, typically cutting latency and VRAM usage with negligible accuracy change for detection or classification backbones. Set `trt_fp16=False` if a precision-sensitive regression model shows degraded accuracy under `FP16`.

---

## Chaining

Calling `sess.run(feed_dict)` accepts a `DeviceTensor`, a NumPy array, or an `OrtValue`, and returns a dictionary mapping each output name to a `DeviceTensor` allocated on `sess.device`:

```python title="chain_two_models.py"
import numpy as np
from spatialhub.core import DeviceTensor, Session

frame = DeviceTensor(np.zeros((1, 3, 640, 640), dtype=np.float32))

with (
    Session("weights/backbone.onnx", providers="cuda") as stage1,
    Session("weights/head.onnx", providers="cuda") as stage2,
):
    # Stage 1 runs on GPU; output stays in GPU VRAM
    stage1_out = stage1.run({"images": frame}, sync=False)

    # Stage 2 reads Stage 1's GPU output directly without a CPU copy
    stage2_out = stage2.run(
        {"features": stage1_out["embeddings"]},
        sync=True,
    )

    # Download only the compact final prediction scores
    scores = stage2_out["logits"].numpy()
```

---

## Synchronization

When Python launches CUDA kernels, Python does **not** pause by default until the GPU finishes computing. Instead, Python places tasks onto a GPU queue ("stream"): it submits Model 1 and immediately moves on to submit Model 2 in the queue behind it.

| Choice | What Python Does | Best Used When |
| :--- | :--- | :--- |
| `sync=False` *(default)* | Queues GPU work and returns immediately | Chaining one `Session` into another, or overlapping Python CPU work with GPU execution |
| `sync=True` | Calls `synchronize_outputs()` before returning | Measuring accurate stage timings (`time.perf_counter()`), or passing GPU memory to external non-ORT code |

!!! note "Calling `.numpy()` always waits safely"
    You do not need `sync=True` immediately before `.numpy()`—downloading to CPU already waits for GPU execution to complete before copying bytes.

---

## Bound Outputs

In a video loop, tearing down bindings or allocating fresh output tensors every frame adds overhead. `Session` supports two patterns:

1. **Automatic binding reuse (`reuse_output_bindings=True`, default)**: When consecutive `run()` calls share matching input shapes, dtypes, and devices, `Session` keeps the existing output binding descriptors intact.
2. **Writing into pre-allocated buffers (`run(..., out={...})`)**: If output dimensions are fixed ahead of time, allocate a `DeviceTensor` once and pass it in `out` so ORT writes straight into your existing buffer without re-binding when the same buffer object is reused:

```python title="preallocated_output.py"
import numpy as np
import onnxruntime as ort
from spatialhub.core import DeviceTensor, Session

has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
dev = "cuda" if has_cuda else "cpu"
preallocated = ort.OrtValue.ortvalue_from_shape_and_type(
    [1, 256],
    np.float32,
    dev,
    0,
)
output_buffer = DeviceTensor(preallocated, device_id=0)

sample_input = np.zeros((1, 3, 224, 224), dtype=np.float32)

with Session(
    "weights/embedder.onnx",
    providers="cuda" if has_cuda else "cpu",
) as sess:
    # Writes straight into output_buffer without allocating a new tensor
    sess.run({"images": sample_input}, out={"embeddings": output_buffer}, sync=True)
    result = output_buffer.numpy()
```

Passing a different buffer in `out`, or omitting `out` on a subsequent `run()`, updates the output bindings automatically for that call. To ask ORT to copy outputs back to host RAM at the end of `run()`, pass `output_device="cpu"`. On host-bound backends (`CPU`, `CoreML`, `OpenVINO`), calling `run()` without `out` or a non-CPU `output_device` uses `session.run()` directly without `IOBinding` setup overhead.

---

## Custom Operators

`Session` works well when calling a model directly with named inputs (`{"images": frame}`). When you build a small, single-purpose GPU operation—such as scaling values, normalizing vectors, or reshaping coordinates—asking every caller to remember raw input and output keys (`"x"` and `"y"`) adds unnecessary noise.

Instead, you can subclass **`Session`** to wrap that small ONNX graph behind a domain-named `__call__` method so callers simply write `op(tensor)`:

- **Initialization**: pass serialized ONNX graph bytes (`bytes`) and `providers` to `super().__init__(...)`, and execute via `self.run(...)`.
- **Inspection**: callers can read `.device`, `.providers`, `.inputs`, `.outputs`, `.input()`, and `.output()` directly on your operator.
- **Cleanup**: `.close()` and `with` blocks work the same way as `Session`.

```python title="custom_session_op.py"
from pathlib import Path
import numpy as np
from spatialhub.core import DeviceTensor, Session, as_device_tensor


class ScaleOp(Session):
    """Wrap an ONNX scaling graph behind a callable interface."""

    def __init__(self, graph_bytes: bytes, *, providers: str = "cuda") -> None:
        super().__init__(graph_bytes, providers=providers)

    def __call__(
        self,
        values: DeviceTensor | np.ndarray,
        *,
        sync: bool = False,
    ) -> DeviceTensor:
        tensor = as_device_tensor(values)
        if tensor.dtype != np.dtype(np.float32):
            raise TypeError(f"Expected float32 input, got {tensor.dtype}")
        return self.run({"x": tensor}, sync=sync)["y"]


graph_bytes = Path("ops/scale.onnx").read_bytes()
sample = np.ones((2, 4), dtype=np.float32)

with ScaleOp(graph_bytes, providers="cuda") as op:
    print("Device:", op.device, "| Inputs:", op.inputs)
    scaled = op(sample, sync=True)
```

If an operator creates extra internal `Session` instances on demand for special input shapes, override `close()` to call `super().close()` and release those extra sessions too.

---

## Next

Now that models can read and write GPU memory cleanly, the next chapter covers turning raw `uint8` camera frames into normalized GPU tensors and cropping detected objects on GPU in **[GPU Image Prep & Object Crops](preprocessing_and_rois.md)**.

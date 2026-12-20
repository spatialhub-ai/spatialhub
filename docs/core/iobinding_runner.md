# Model Runner

ONNX Runtime actually gives you two built-in ways to execute a model:

- **`session.run()`**: Takes NumPy arrays in CPU RAM and returns NumPy arrays in CPU RAM.
- **`session.io_binding()` / `OrtValue`**: Built directly into `onnxruntime-gpu`, letting you bind inputs and outputs directly in GPU VRAM so outputs pass from Model 1 to Model 2 without touching CPU memory.

You do not need `spatialhub.core` just to keep ONNX Runtime inference on the GPU—raw `io_binding()` already supports that. However, writing raw `IOBinding` code across multiple stages requires repetitive bookkeeping: tracking CUDA device ordinals, pinning Python objects so memory is not freed mid-inference, wrapping bare pointers, and deciding when output descriptors need re-binding. **`IOBindingRunner`** wraps a standard `ort.InferenceSession` to turn that boilerplate into clean `DeviceTensor` calls.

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

=== "With IOBindingRunner"

    ```python title="iobinding_runner_chain.py"
    # Wraps the same ORT IOBinding with DeviceTensor views and lifecycle checks
    out1 = runner1.run({"images": gpu_frame}, sync=False)
    out2 = runner2.run({"features": out1["embeddings"]}, sync=True)
    scores = out2["logits"].numpy()
    ```

---

## Initialization

Use `IOBindingRunner.from_model()` to open a local `.onnx` file—or download one automatically from Hugging Face Hub (including companion external-weight files when a large model is split across multiple files).

Once loaded, `runner.inputs`, `runner.outputs`, `runner.providers`, `runner.input_names`, and `runner.output_names` tell you the exact input names, expected shapes, and data types (`float32` vs. `float16`) that the graph requires:

```python title="load_and_inspect.py"
from spatialhub.core import IOBindingRunner

with IOBindingRunner.from_model(
    "weights/detector.onnx",
    providers="cuda",
) as runner:
    print("Running on:", runner.device, "| GPU index:", runner.device_id)
    print("Providers:", runner.providers)
    print("Inputs:", runner.inputs)
    print("Outputs:", runner.outputs)
```

If you already built an `ort.InferenceSession` yourself elsewhere in your app, wrap it directly with `IOBindingRunner(session)`.

---

## Execution Providers

ONNX Runtime delegates graph operations to an **Execution Provider (EP)** such as CPU, NVIDIA CUDA, or NVIDIA TensorRT. Pass a shorthand string instead of assembling provider dictionaries by hand:

| `providers` Argument | Hardware Order Tried | What Happens If GPU Backend Is Missing |
| :--- | :--- | :--- |
| `None`, `"auto"`, or `"default"` | `CUDA -> TensorRT -> CPU` | Falls back quietly to CPU |
| `"cuda"` | `CUDA -> CPU` | Raises `RuntimeError` |
| `"tensorrt"` or `"trt"` | `TensorRT -> CUDA -> CPU` | Raises `RuntimeError` |
| `"gpu"` | Available GPU backends -> `CPU` | Raises `RuntimeError` if no GPU backend exists |
| `"cpu"` | `CPU` | Forces CPU execution |

You can also pass explicit ONNX Runtime provider names or `("ProviderName", options_dict)` tuples directly to `from_model()`.

!!! tip "Choosing between `"cuda"`, `"tensorrt"`, and `"auto"`"
    Use `"tensorrt"` (with `trt_cache_dir`) for heavy neural networks that gain significant speedups from TensorRT layer fusion. For pure CUDA execution or small helper subgraphs (such as preprocessing or depth unprojection), pass `"cuda"` directly so ONNX Runtime does not run TensorRT engine checks on `uint8` inputs at startup.

---

## Engine Caching

NVIDIA TensorRT optimizes ONNX graphs specifically for your exact GPU architecture by compiling a `.engine` binary. **Without saving it to disk, TensorRT recompiles from scratch every single time your process starts**, often taking 30 seconds to several minutes.

Passing `trt_cache_dir` creates the cache folder automatically and saves compiled engines for fast reloads on subsequent launches:

```python title="tensorrt_caching.py"
from pathlib import Path
import numpy as np
from spatialhub.core import DeviceTensor, IOBindingRunner

sample_input = DeviceTensor.from_numpy(
    np.zeros((1, 3, 640, 640), dtype=np.float32),
    memory_format="nchw",
)

with IOBindingRunner.from_model(
    "weights/depth.onnx",
    providers="tensorrt",
    trt_cache_dir=Path(".cache/trt"),
    trt_fp16=True,
) as runner:
    # First launch compiles and caches in .cache/trt; later launches reload quickly
    outputs = runner.run({"images": sample_input}, sync=True)
    depth_map = outputs["depth"].numpy()
```

### Half Precision

When `trt_cache_dir` is set, `trt_fp16=True` is turned on by default. Running layers in 16-bit floating point (`FP16`) uses NVIDIA Tensor Cores, typically cutting latency and VRAM usage with negligible accuracy change for detection or classification backbones. Set `trt_fp16=False` if a precision-sensitive regression model shows degraded accuracy under `FP16`.

---

## Chaining

Calling `runner.run(feed_dict)` accepts a `DeviceTensor`, a NumPy array, or an `OrtValue`, and returns a dictionary mapping each output name to a `DeviceTensor` allocated on `runner.device`:

```python title="chain_two_models.py"
import numpy as np
from spatialhub.core import DeviceTensor, IOBindingRunner

frame = DeviceTensor.from_numpy(
    np.zeros((1, 3, 640, 640), dtype=np.float32),
    memory_format="nchw",
)

with (
    IOBindingRunner.from_model("weights/backbone.onnx", providers="cuda") as stage1,
    IOBindingRunner.from_model("weights/head.onnx", providers="cuda") as stage2,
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
| `sync=False` *(default)* | Queues GPU work and returns immediately | Chaining one `IOBindingRunner` into another, or overlapping Python CPU work with GPU execution |
| `sync=True` | Calls `synchronize_outputs()` before returning | Measuring accurate stage timings (`time.perf_counter()`), or passing GPU memory to external non-ORT code |

!!! note "Calling `.numpy()` always waits safely"
    You do not need `sync=True` immediately before `.numpy()`—downloading to CPU already waits for GPU execution to complete before copying bytes.

---

## Bound Outputs

In a video loop, tearing down bindings or allocating fresh output tensors every frame adds overhead. `IOBindingRunner` supports two patterns:

1. **Automatic binding reuse (`reuse_output_bindings=True`, default)**: When consecutive `run()` calls share matching input shapes, dtypes, and devices, `IOBindingRunner` keeps the existing output binding descriptors intact.
2. **Writing into a fixed pre-allocated buffer (`bind_output(..., buffer=...)`)**: If output dimensions are fixed ahead of time, allocate one `DeviceTensor` once and bind it before the loop so ORT writes straight into your existing buffer:

```python title="preallocated_output.py"
import numpy as np
import onnxruntime as ort
from spatialhub.core import DeviceTensor, IOBindingRunner

has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
dev = "cuda" if has_cuda else "cpu"
preallocated = ort.OrtValue.ortvalue_from_shape_and_type(
    [1, 256],
    np.float32,
    dev,
    0,
)
output_buffer = DeviceTensor.from_ortvalue(preallocated, device_id=0)

sample_input = np.zeros((1, 3, 224, 224), dtype=np.float32)

with IOBindingRunner.from_model(
    "weights/embedder.onnx",
    providers="cuda",
) as runner:
    runner.bind_output("embeddings", buffer=output_buffer)
    # Writes straight into output_buffer without allocating a new tensor
    runner.run({"images": sample_input}, sync=True)
    result = output_buffer.numpy()
    runner.clear_binding()
```

User-bound buffers stay pinned across future `run()` calls until you call `runner.clear_binding()`. To ask ORT to copy a specific output back to CPU at the end of `run()`, pass `output_device="cpu"` to `run()` or `device="cpu"` to `bind_output()`.

---

## Custom Operators

`IOBindingRunner` works well when calling a model directly with named inputs (`{"images": frame}`). When you build a small, single-purpose GPU operation—such as scaling values, normalizing vectors, or reshaping coordinates—asking every caller to remember raw input and output keys (`"x"` and `"y"`) adds unnecessary noise.

Instead, you can wrap that small ONNX graph inside a Python class so callers simply write `op.run(tensor)`. **`GraphOp`** gives your class that shared foundation:

- **Initialization**: pass serialized ONNX graph bytes (`bytes`) and `providers` to `super().__init__(...)`, and `GraphOp` creates the internal runner (`self._runner`).
- **Inspection**: callers can read `.device`, `.providers`, `.inputs`, and `.outputs` directly on your operator.
- **Cleanup**: `.close()` and `with` blocks work the same way as `IOBindingRunner`.

```python title="custom_graph_op.py"
from pathlib import Path
import numpy as np
from spatialhub.core import DeviceTensor, GraphOp, as_device_tensor


class ScaleOp(GraphOp):
    """Wrap an ONNX scaling graph behind a simple run() method."""

    def __init__(self, graph_bytes: bytes, *, providers: str = "cuda") -> None:
        super().__init__(graph_bytes, providers=providers)

    def run(
        self,
        values: DeviceTensor | np.ndarray,
        *,
        sync: bool = False,
    ) -> DeviceTensor:
        tensor = as_device_tensor(values)
        if tensor.dtype != np.dtype(np.float32):
            raise TypeError(f"Expected float32 input, got {tensor.dtype}")
        return self._runner.run({"x": tensor}, sync=sync)["y"]


graph_bytes = Path("ops/scale.onnx").read_bytes()
sample = np.ones((2, 4), dtype=np.float32)

with ScaleOp(graph_bytes, providers="cuda") as op:
    print("Device:", op.device, "| Inputs:", op.inputs)
    scaled = op.run(sample, sync=True)
```

If an operator creates extra internal runners on demand for special input shapes, override `close()` to call `super().close()` and release those extra runners too.

---

## Next

Now that models can read and write GPU memory cleanly, the next chapter covers turning raw `uint8` camera frames into normalized GPU tensors and cropping detected objects on GPU in **[GPU Image Prep & Object Crops](preprocessing_and_rois.md)**.

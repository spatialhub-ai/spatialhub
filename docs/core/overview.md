# Overview

`spatialhub.core` is a **small set of GPU memory and geometry helpers** built on top of ONNX Runtime. Its purpose is narrow and practical: reduce the repetitive Python boilerplate needed when keeping images on the GPU between models, cropping variable numbers of detections, keeping 2D coordinates aligned after resizes, converting depth grids to 3D points, and optionally sharing memory with OpenGL.

!!! important "Scope: What `spatialhub.core` Does — and Does Not — Provide"
    `spatialhub.core` is **not** a complete 3D vision framework on its own. A full real-time perception pipeline still relies on camera capture/decoding, trained `.onnx` weights, non-maximum suppression (NMS) and filtering, multi-frame object tracking, 3D geometry solvers (PnP, ICP, SLAM, fusion), and rendering shaders.

    These helpers only solve **one specific subset** of that problem: GPU tensor plumbing, a few common ONNX image/depth subgraphs, 2D coordinate bookkeeping, and optional CUDA-OpenGL resource sharing.

---

## Execution Model

When running one ONNX model on one saved photo, the simplest ONNX Runtime pattern is `session.run()`:

```python title="basic_session_run.py"
import onnxruntime as ort

session = ort.InferenceSession(
    "weights/detector.onnx",
    providers=["CUDAExecutionProvider"],
)
outputs = session.run(None, {"images": image_nchw_float32})
boxes = outputs[0]
```

By default, passing NumPy arrays to `session.run()` copies inputs from **Host RAM (CPU)** up to **Device VRAM (GPU)** over the PCIe bus (`H2D`) and copies outputs back down to CPU (`D2H`).

**Important detail**: ONNX Runtime **already supports keeping tensors on the GPU natively** without `spatialhub.core`! By calling `session.io_binding()` (or `session.run_with_ort_values(...)`), raw `onnxruntime-gpu` can leave tensors in GPU VRAM and pass one model's GPU output directly into the next model's input.

### Integration Overhead

In a single-model script, keeping data on GPU with raw `io_binding()` is completely manageable. Once a live `30–60 FPS` pipeline chains multiple stages, however, extra plumbing work builds up around inference:

1. **4x larger image uploads**: Cameras deliver `uint8` frames (`1 byte` per channel). Converting a `1920x1080` RGB image (`~6.2 MB`) into `float32` on CPU expands it to `~24.9 MB` before upload, and transposing `(H, W, C)` to `(N, C, H, W)` creates another CPU copy.
2. **Verbose raw pointer bookkeeping**: Using raw `IOBinding` directly means wrapping pointers manually, tracking CUDA device IDs, keeping Python objects pinned so memory is not freed mid-kernel, and lacking Python slice syntax (`tensor[0:K]`) on `OrtValue`.
3. **Slow CPU crop loops**: If Model 1 detects $K$ objects, running `cv2.resize()` in a Python loop $K$ times on the CPU and uploading a `(K, 3, 224, 224)` batch scales linearly with $K$.
4. **Memory churn from changing detection counts**: When $K$ fluctuates every frame (`2`, `14`, `0`, `7`), re-allocating GPU buffers and switching TensorRT batch shapes causes frame-time jitter.
5. **Coordinate drift and graphics stalls**: Resizing, letterboxing, and cropping shift pixel boxes and camera focal centers, while transferring depth clouds or rendered textures to OpenGL via CPU pauses rendering.

![CPU Round-Trips vs. GPU-Resident Flow](../assets/core_cpu_vs_gpu_flow.svg)

---

## Runtime Stack

Two external libraries appear across these pages—and one of them is strictly optional:

- **ONNX Runtime (`onnxruntime-gpu`)**: Executes `.onnx` models exported from PyTorch, TensorFlow, or JAX across CPU, NVIDIA CUDA, or NVIDIA TensorRT (`Execution Providers`) without requiring a training library at runtime.
- **ModernGL (`moderngl`) — Strictly Optional**: A Python OpenGL wrapper used only when drawing live 3D graphics or running GLSL shaders. Headless robotics, analytics, and file-export apps never import `moderngl` or any `CudaGL*` helper.

---

## Comparison

Choosing between plain ONNX Runtime, raw ORT `IOBinding`, PyTorch, and `spatialhub.core` comes down to trade-offs in dependency size, ergonomics, and how much custom math your app writes in Python:

| Capability / Concern | Standard ORT (`session.run`) | Raw ORT (`IOBinding` + `OrtValue`) | PyTorch Runtime | `spatialhub.core` |
| :--- | :--- | :--- | :--- | :--- |
| **Keeps intermediates in GPU VRAM** | No (NumPy inputs/outputs copy CPU <-> GPU) | **Yes** (native ORT GPU chaining) | **Yes** (`torch.Tensor` on CUDA) | **Yes** (wraps ORT `IOBinding`) |
| **Deployment footprint** | Small (`onnxruntime-gpu` + NumPy) | Small (`onnxruntime-gpu` + NumPy) | Large (multi-GB `torch` + CUDA wheels) | Small (`onnxruntime-gpu` + NumPy) |
| **Zero-copy slicing (`tensor[:K]`)** | N/A (CPU NumPy only) | No (`OrtValue` lacks Python slice syntax) | **Yes** (native views & strides) | **Yes** (axis-0 `DeviceTensor` views) |
| **GPU `uint8` prep & ROI crops** | Usually CPU OpenCV/NumPy | Write & export custom ONNX nodes | **Yes** (`torchvision`, `grid_sample`) | Built-in ONNX GPU subgraphs |
| **Variable-batch buffer reuse** | Re-allocates per shape change | Manual pre-allocation & rebinding | Built-in CUDA caching allocator | Fixed-capacity `TensorPool` & buckets |
| **2D resize, crop & $K$ tracking** | Manual math | Manual math | Manual math | Built-in (`Transform2D`) |
| **GPU depth unprojection** | Manual CPU or custom ONNX | Write & export custom ONNX nodes | Easy in PyTorch (`meshgrid * Z`) | Built-in ONNX subgraph (`DepthUnprojector`) |
| **OpenGL Buffer/Texture sharing** | Manual `ctypes` or CPU write | Manual `ctypes` or CPU write | Manual `ctypes` or CPU write | Built-in `ctypes` interop (`write_gl_buffer` falls back to CPU; textures require CUDA interop) |
| **Training, autograd & Python math (`a + b`)** | No | No | **Yes** (full dynamic tensor math) | No |

### Custom Operators

`spatialhub.core` provides memory handles and a few common subgraphs—it does not implement general math operators (`+`, matrix multiply, sorting, or NMS). When your application needs math beyond this subset without shipping PyTorch:

1. **Export it into `.onnx`**: Bake dense ops (mask decoding, top-k, NMS, custom transforms) inside your model's `.onnx` graph or as a small standalone `.onnx` subgraph run with `IOBindingRunner`.
2. **Use `moderngl` shaders**: In rendering apps, write custom per-pixel or per-vertex GPU math as GLSL shaders.
3. **Use NumPy/OpenCV on compact outputs**: Small control tensors—like `(50, 4)` bounding boxes or `(50,)` scores—copy to CPU via `.numpy()` in microseconds, letting you use standard Python, NumPy, SciPy, or OpenCV for tracking, PnP, and filtering.

---

## Scope

Treat `spatialhub.core` as independent helpers rather than an all-or-nothing architecture:

| Bottleneck You Hit | Helper That Addresses It | Where It Stops |
| :--- | :--- | :--- |
| Reducing raw `IOBinding` + pointer boilerplate | `DeviceTensor`, `IOBindingRunner` | Inference binding & TensorRT cache only; you supply math/tracking |
| `4x` CPU float upload & `K`-box crop loops | `ImagePreprocessor`, `RoiBatcher` | Standard resize/normalize/RoiAlign only (letterboxing is host-padded) |
| Latency spikes when object counts vary (`K`) | `TensorPool` | Leading-axis batch pre-allocation & TensorRT buckets |
| Pixel & camera $K$ drift across resizes/crops | `Transform2D` | Axis-aligned 2D scale/offset only (no lens distortion or 3D poses) |
| Slow CPU `meshgrid` depth-to-XYZ conversion | `DepthUnprojector` | Pinhole camera-frame unprojection (no smoothing, ICP, or fusion) |
| Slow CPU read/write to `moderngl` viewer | `CudaGLBuffer`, `CudaGLTexture` | Optional NVIDIA CUDA-GL sharing with automatic CPU fallback |

---

## Reading Order

Each chapter focuses on one concrete problem and introduces only concepts explained earlier:

1. **[Keeping Data on the GPU](device_tensor.md)** — Wrapping NumPy arrays, `OrtValue`s, and CUDA pointers behind one handle (`DeviceTensor`).
2. **[Running Models Without CPU Copies](iobinding_runner.md)** — Simplifying ORT `IOBinding`, TensorRT caching, chaining, and GPU sync (`IOBindingRunner`).
3. **[GPU Image Prep & Object Crops](preprocessing_and_rois.md)** — Uploading `uint8` frames once and cropping detected boxes on GPU (`ImagePreprocessor`, `RoiBatcher`).
4. **[Handling Changing Object Counts](tensor_pool.md)** — Pre-allocating reusable GPU batch slots and TensorRT buckets (`TensorPool`).
5. **[Tracking Coordinates & Calibration](spatial_transform.md)** — Mapping boxes, points, and camera intrinsics ($K$) across resizes and crops (`Transform2D`).
6. **[Converting Depth to 3D Points](depth_unprojection.md)** — Pinhole unprojection on GPU (`DepthUnprojector`).
7. **[OpenGL Interop](cuda_gl_interop.md)** — Sharing buffers and textures directly with `moderngl` (`CudaGLBuffer`, `CudaGLTexture`).
8. **[Putting It All Together](end_to_end_pipeline.md)** — One example composition showing how these pieces sit alongside the rest of a 3D vision app.

# Point-Cloud Stream

A monocular depth network only predicts a 2D grid of distances from a single image. Turning that prediction into a real-time 3D point cloud requires connecting four steps cleanly: adjusting camera lens parameters for network resizing, normalizing raw camera pixels, lifting 2D depth pixels into 3D coordinates, and handing vertices to a renderer.

This pipeline shows how `core` removes the CPU memory copies, manual coordinate math, and model-specific boilerplate between those stages—so frames move from raw `uint8` pixels to 3D OpenGL geometry on the GPU without PyTorch.

![Monocular Point-Cloud Stream Output](../assets/monocular_pointcloud_stream_preview.png)

---

## Overview

ONNX Runtime (`onnxruntime-gpu`) already provides `session.io_binding()` so a single model can read and write GPU memory natively. However, inference is only the middle link—most boilerplate and wasted bandwidth happen **around** the model:

=== "With Core (1x Upload, GPU Geometry)"

    ```python title="gpu_resident_loop.py"
    # Upload compact uint8 once; keep tensor on GPU
    depth_in = depth_preproc.run(frame_rgb, sync=False)
    depth_out = depth_runner.run({"image": depth_in}, sync=False)

    # Back-project in VRAM & copy directly to OpenGL VBO
    points_3d = unprojector.run(depth_out["depth"], sync=True)
    write_gl_buffer(vbo, points_3d, interop=vertex_interop)
    color_tex.write(frame_rgb.tobytes())
    ```

=== "Without Core (CPU-Bounce Loop)"

    ```python title="cpu_bounce_loop.py"
    # CPU resize + float cast inflates transfer size 4x before upload
    resized = cv2.resize(frame_rgb, depth_hw)
    depth_in = ((resized / 255.0 - mean) / std).astype(np.float32)
    depth = sess.run(None, {"image": depth_in})[0]  # D2H download

    # Rebuild meshgrid + unproject on CPU -> upload vertices again
    points_3d = unproject_numpy(depth, intrinsics_depth)
    vbo.write(points_3d.tobytes())                  # 2nd H2D upload
    color_vbo.write(cv2.resize(frame_rgb, depth_hw).tobytes())
    ```

At `1080p` (`1920x1080`), converting a `6.2 MB` `uint8` camera frame into `float32` on CPU expands it to `24.9 MB` before PCIe upload and costs `~11.0 ms` in OpenCV. Downloading a `504x504` depth map back to CPU to run NumPy `meshgrid` math costs another `~5.7 ms`, followed by uploading `~3.0 MB` of `float32` XYZ vertices back to OpenGL (`~90 MB/s` at 30 FPS).

| Stage Between Models | Plain ORT + OpenCV / NumPy | Using `core` | Practical Gain (`504x504` Depth) |
| :--- | :--- | :--- | :--- |
| **Pixel Upload & Prep** | CPU resize + normalize (`~11.0 ms` at `1080p`) | `ImagePreprocessor` (`uint8` H2D once) | `~1.9 ms` (`fp16`), 4x smaller upload |
| **Calibration Rescaling** | Recompute `fx, fy, cx, cy` manually per model | `Transform2D.from_resize(...)` | Zero manual math across sizes |
| **Graph Binding** | Hardcode tensor names, rank, and `fp16`/`fp32` casts | `IOBindingRunner` + `DeviceTensor.view` | One pipeline runs any `.onnx` depth graph |
| **3D Unprojection** | Depth D2H + NumPy `meshgrid` (`~5.69 ms`) | `DepthUnprojector` cached GPU ray grid | `~0.43 ms` in VRAM, zero D2H copy |
| **Display Handoff** | Stage 3 MB XYZ + resized RGB through CPU | `CudaGLBuffer` + static UV texture | Direct VRAM copy when GPU shared |

![Monocular Point-Cloud Stream Architecture](../assets/monocular_pointcloud_stream_workflow.svg)

---

## Stages

The pipeline separates one-time setup from the frame loop. Any work that depends only on camera resolution, calibration, or model shape runs once at startup; each live frame then executes four fast GPU calls in sequence. The four blocks below connect sequentially into one runnable flow.

### Intrinsics Scaling

A pinhole camera intrinsics matrix $K$ maps 3D rays to pixel coordinates $(u, v)$:

$$K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$$

Focal lengths $(f_x, f_y)$ and optical center $(c_x, c_y)$ are measured in **pixels at the sensor resolution** (`source_hw`). When a depth model expects a different input shape `depth_hw` (such as resizing `1024x1024` or `480x640` into `504x504`), leaving $K$ unchanged shifts the optical center and distorts horizontal vs. vertical angles in 3D.

Instead of hardcoding one model's resolution or `fp16`/`fp32` dtype, load your `.onnx` model first through `IOBindingRunner`, read its graph signature, and let `Transform2D` derive the scaled calibration $K_{\text{depth}}$.

!!! note "Adapting to Your Depth `.onnx` Model"
    This walkthrough loads `da3_small.onnx` as a concrete example. Because `da3_small.onnx` expects a 5D view tensor and optional `extrinsics_in`/`intrinsics_in` camera feeds, the snippet below prepares those feeds once at startup. Standard 4D depth models (`(1, 3, H, W)` image only) need none of the extra camera feeds—adjust the input/output lookup to match whichever `.onnx` graph you supply.

```python title="calibration_setup.py"
import numpy as np
from spatialhub.core import DeviceTensor, IOBindingRunner, Transform2D
from spatialhub.utils import load_image

frame_rgb = load_image("examples/assets/room_image.jpg")
source_hw = frame_rgb.shape[:2]
intrinsics_src = np.load("examples/assets/room_intrinsics.npy")

# Inspect any depth model once so downstream stages match its signature
depth_runner = IOBindingRunner.from_model(
    "onnx_weight/static_fp16/da3_small.onnx",
    providers="cuda",
)
inputs_meta = depth_runner.session.get_inputs()
outputs_meta = depth_runner.session.get_outputs()
image_meta = next(
    (m for m in inputs_meta if len(m.shape) in (4, 5)),
    inputs_meta[0],
)
depth_out_meta = next(
    (m for m in outputs_meta if "depth" in m.name.lower()),
    outputs_meta[0],
)

model_dtype = np.float16 if image_meta.type == "tensor(float16)" else np.float32
depth_hw = (int(image_meta.shape[-2]), int(image_meta.shape[-1]))

# Rescale fx, fy, cx, cy from source_hw to depth_hw
tf_depth = Transform2D.from_resize(source_hw, depth_hw)
intrinsics_depth = tf_depth.transform_intrinsics(intrinsics_src)

# Model-specific optional feeds (only bound if declared by this ONNX graph)
input_names = {m.name for m in inputs_meta}
static_feeds = {}
if "extrinsics_in" in input_names:
    static_feeds["extrinsics_in"] = DeviceTensor.from_numpy(
        np.eye(4, dtype=model_dtype).reshape(1, 1, 4, 4)
    )
if "intrinsics_in" in input_names:
    static_feeds["intrinsics_in"] = DeviceTensor.from_numpy(
        intrinsics_depth.astype(model_dtype).reshape(1, 1, 3, 3)
    )
```

With `depth_hw`, `model_dtype`, and `intrinsics_depth` resolved from the model itself, we can prebuild both GPU utility stages before any frames stream in.

### Subgraph Setup

Two operations repeat on every frame—turning `uint8` RGB images into normalized `NCHW` tensors, and converting predicted depth values $Z(u, v)$ into 3D points:

$$X = \frac{u - c_x}{f_x} \cdot Z, \qquad Y = \frac{v - c_y}{f_y} \cdot Z$$

Notice that $\frac{u - c_x}{f_x}$ and $\frac{v - c_y}{f_y}$ depend only on `depth_hw` and `intrinsics_depth`—they never change between video frames. `DepthUnprojector` precomputes that entire normalized ray grid once in GPU VRAM at initialization, so per-frame back-projection reduces to an elementwise multiply on GPU (`~0.43 ms` vs. `~5.69 ms` rebuilding NumPy meshgrids on CPU).

Meanwhile, `ImagePreprocessor` packs resizing, `HWC -> NCHW` transposition, dtype casting, and `(pixel * scale - mean) / std` normalization into a GPU subgraph so only compact `uint8` bytes cross PCIe:

```python title="gpu_subgraphs.py"
from spatialhub.core import DepthUnprojector, ImagePreprocessor

depth_preproc = ImagePreprocessor(
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    pixel_scale=1.0 / 255.0,
    resize_hw=depth_hw,
    output_dtype=model_dtype,
    providers="cuda",
)
# Cache ray grid once; zero Z outside [z_min, z_max] to keep buffer size fixed
unprojector = DepthUnprojector(
    height=depth_hw[0],
    width=depth_hw[1],
    intrinsics=intrinsics_depth,
    z_min=0.1,
    z_max=20.0,
    flatten=True,
    input_dtype=model_dtype,
    providers="cuda",
)
```

Setting `flatten=True` outputs `(1, H_d * W_d, 3)` `float32` points directly matching OpenGL `vec3` vertex buffers, and zeroing invalid depths (`Z < z_min` or `Z > z_max`) keeps the vertex count constant so buffers never need dynamic reallocation. Now we are ready to run a frame through all three GPU stages.

### Frame Execution

Inside the frame loop, every stage passes `DeviceTensor` handles on the GPU:

- Passing `sync=False` between `depth_preproc` -> `depth_runner` -> `unprojector` queues work asynchronously on the GPU without stalling Python between stages.
- `DeviceTensor.view(...)` adapts shape (`4D <-> 5D`) with zero VRAM copy when required by the model.
- Calling `sync=True` on `unprojector.run(...)` ensures the 3D vertex coordinates have finished computing before downstream code or OpenGL reads them.

```python title="inference_unprojection.py"
# 1. Upload uint8 once -> normalized (1, 3, H_d, W_d) tensor in VRAM
normalized_rgb = depth_preproc.run(frame_rgb, sync=False)

# 2. Match 4D or 5D input rank via zero-copy view and run inference
model_in = (
    normalized_rgb.view((1, 1, 3, *depth_hw))
    if len(image_meta.shape) == 5
    else normalized_rgb
)
depth_out = depth_runner.run(
    {image_meta.name: model_in, **static_feeds},
    sync=False,
)

# 3. Lift (1, 1, H_d, W_d) depth to (1, H_d*W_d, 3) float32 points in VRAM
depth_grid = depth_out[depth_out_meta.name].view((1, 1, *depth_hw))
points_3d = unprojector.run(depth_grid, sync=True)
```

If your application is **headless** (obstacle detection, robotics collision checks, or saving point clouds), you stop right here—`points_3d` stays in GPU memory or exports via `.numpy()`. Interactive visualization adds one final bridge to put `points_3d` onto the screen.

### Rendering

Sending 3D points to OpenGL cleanly solves three graphics pitfalls at once:

1. **Direct VRAM transfer (`CudaGLBuffer` + `write_gl_buffer`):** `CudaGLBuffer.is_supported(gl_ctx, device_id=0)` checks at startup if CUDA and OpenGL share the same NVIDIA GPU. When supported, `write_gl_buffer` copies `points_3d` straight into the OpenGL vertex buffer inside VRAM; on hybrid laptops where Windows runs OpenGL on the integrated GPU, it falls back automatically to host staging without changing pipeline code.
2. **Hardware texture coloring (no CPU `cv2.resize`):** Instead of resizing `frame_rgb` on CPU every frame to build a matching color buffer, one static normalized `(u, v)` coordinate grid (`uv_vbo`) pairs with uploading the raw `frame_rgb` directly into `color_tex`, letting the fragment shader sample point colors in hardware.
3. **Axis alignment and camera pivot:** Unprojected points use OpenCV coordinates (`+X` right, `+Y` down, `+Z` forward), whereas OpenGL uses `+Y` up and `-Z` forward. The renderer flips Y/Z and orbits around a point in front of the camera (`pivot_z = 2.5 m`) so 3D depth relief is immediately visible instead of collapsing onto the camera origin.

```python title="opengl_interop.py"
import moderngl
from spatialhub.core import CudaGLBuffer, write_gl_buffer

gl_ctx = moderngl.create_standalone_context()
vbo = gl_ctx.buffer(reserve=depth_hw[0] * depth_hw[1] * 3 * 4)
interop = (
    CudaGLBuffer(vbo, access="write_discard")
    if CudaGLBuffer.is_supported(gl_ctx, device_id=0)
    else None
)
color_tex = gl_ctx.texture((source_hw[1], source_hw[0]), 3)

# Copy GPU points directly & let the fragment shader sample raw RGB
write_gl_buffer(vbo, points_3d, interop=interop)
color_tex.write(np.ascontiguousarray(frame_rgb, dtype=np.uint8).tobytes())

# Release CUDA-GL interop before destroying the OpenGL context
if interop is not None:
    interop.release()
vbo.release()
color_tex.release()
gl_ctx.release()
```

!!! note "Practical Hardware Notes"
    - **Optimus Laptops (`cuda_gl_interop=False`):** Windows routes desktop `glfw` windows to the integrated Intel GPU by default. Assign the underlying `python.exe` binary (`uv\python\...\python.exe`, not `.venv\Scripts\python.exe`) to **High-performance NVIDIA processor** and set **OpenGL rendering GPU** in NVIDIA Control Panel to enable zero-copy interop.
    - **Capture & Providers:** `pipelines/monocular_pointcloud_stream.py` reads camera frames on a background thread (`cv2.CAP_DSHOW` on Windows integer indices) so camera waits never stall GPU compute, and renders directly to `gl_context.screen` (zero `fbo.read()`). Use `--providers cuda` with static FP16 models; `--providers tensorrt` on ONNX Runtime `1.19.2` may hang compiling Vision Transformer depth graphs.

---

## Model Assumptions

Because depth networks vary by training recipe, adjust these four defaults if your `.onnx` model expects different preprocessing or depth conventions:

| Assumption | Default Behavior | How to Adapt Another Model |
| :--- | :--- | :--- |
| **Pixel Normalization** | ImageNet RGB (`pixel_scale=1/255`) | Adjust `mean`, `std`, and `pixel_scale` in `ImagePreprocessor(...)`. |
| **Resize Aspect** | Direct resize (`Transform2D.from_resize`) | Use `Transform2D.from_letterbox` + padded inputs if stretching degrades accuracy. |
| **Forward Depth Values** | Output represents positive meters in `[z_min, z_max]` | Invert/scale disparity outputs before unprojection or adjust `z_min`/`z_max`. |
| **Constant Input Size** | Allocates `Transform2D` & `color_tex` once at `source_hw` | Re-initialize `MonocularPointCloudStream` if camera dimensions change mid-stream. |

---

## Execution

Requires the `render` extra (`uv sync --extra gpu --extra render` or `pip install "spatialhub[gpu,render]"`).

=== "Sample Image"

    ```bash
    uv run python pipelines/monocular_pointcloud_stream.py
    ```

=== "Webcam"

    ```bash
    # 0 = built-in camera, 1 = external USB camera
    uv run python pipelines/monocular_pointcloud_stream.py --source 1
    ```

=== "Video / Custom ONNX"

    ```bash
    uv run python pipelines/monocular_pointcloud_stream.py \
        --source path/to/video.mp4 \
        --model path/to/depth_model.onnx \
        --intrinsics path/to/intrinsics.npy
    ```

??? info "CLI Parameters & Controls"
    | Parameter | Type | Default | Description |
    | :--- | :--- | :--- | :--- |
    | `--source` | `str` | `examples/assets/room_image.jpg` | Camera index (`"0"`, `"1"`), video path, or image path. |
    | `--intrinsics` | `Path` | `examples/assets/room_intrinsics.npy` | `(3, 3)` camera intrinsics matrix $K$ at source resolution. |
    | `--model` | `Path` | `onnx_weight/static_fp16/da3_small.onnx` | Path to a depth `.onnx` model (falls back to HF Hub FP32 `da3_small.onnx` if missing). |
    | `--providers` | `str` | `"cuda"` | Execution provider shorthand (`cuda`, `tensorrt`, or `cpu`). |

    **Window controls:** Left-drag to orbit, scroll wheel to zoom, `q` or `Esc` to close.

---

## Related

`MonocularPointCloudStream` covers single-frame GPU depth visualization. For multi-view camera pose estimation and metric point-cloud merging, see [Monocular Fusion](monocular_fusion.md) or [RGB-D Fusion](rgbd_fusion.md).

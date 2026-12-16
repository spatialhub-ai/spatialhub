# End-to-End Pipeline

This walkthrough connects the `spatialhub.core` helpers into one example real-time loop: taking a `1920x1080` camera image, resizing to `640x640`, running detection, cropping ROIs into a pre-allocated pool, estimating depth, unprojecting depth into 3D points on GPU, and optionally updating an OpenGL buffer.

!!! important "What this walkthrough covers—and what a full 3D app still adds"
    These classes only provide the **GPU memory and coordinate plumbing layer**. A production 3D perception application still supplies its own trained `.onnx` weights, NMS/confidence filtering, multi-frame object tracking, 3D pose or registration solvers (PnP, ICP, TSDF fusion), camera capture loop, and rendering shaders.

![Example Multi-Stage Pipeline Architecture](../assets/core_pipeline_architecture.svg)

---

## Pipeline Branches

You do not need every branch shown in the diagram above:

- **Headless 2D detection + ROI classification**: Keep Steps 1–3 and drop depth and OpenGL completely.
- **Headless 3D depth -> point cloud**: Keep Step 1 (`ImagePreprocessor`), Step 2 (`Transform2D`), and Step 4 (`depth_net` + `DepthUnprojector`).
- **Live 3D rendering**: Add the optional OpenGL setup and upload shown below.

---

## Initialization

Do all slow setup work **once** before frames arrive: check OpenGL compatibility (if rendering), reserve vertex buffers, rescale camera calibration $K$ from `1080p` to `640x640`, create the GPU helpers, allocate the `TensorPool`, and load the ONNX/TensorRT models.

=== "1. Optional OpenGL Context & Vertex Buffer"

    ```python title="setup_opengl.py"
    import moderngl
    from spatialhub.core import CudaGLBuffer

    gl_context = moderngl.create_standalone_context()
    use_cuda_gl = CudaGLBuffer.is_supported(gl_context, device_id=0)

    # Reserve space for 640 * 640 3D points (3 float32 values = 12 bytes per vertex)
    gl_vertex_buffer = gl_context.buffer(reserve=640 * 640 * 3 * 4)
    vertex_interop = (
        CudaGLBuffer(gl_vertex_buffer, access="write_discard")
        if use_cuda_gl
        else None
    )
    ```

=== "2. Calibration, GPU Helpers, Pool & Models"

    ```python title="setup_pipeline.py"
    from pathlib import Path
    import numpy as np
    from spatialhub.core import (
        DepthUnprojector,
        ImagePreprocessor,
        RoiBatcher,
        IOBindingRunner,
        Transform2D,
        TensorPool,
    )

    # Scale 1080p camera intrinsics to match the 640x640 model resolution
    intrinsics_1080p = np.array(
        [[1200.0, 0.0, 960.0], [0.0, 1200.0, 540.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    tf_stage1 = Transform2D.from_resize(
        source_hw=(1080, 1920),
        target_hw=(640, 640),
    )
    intrinsics_640 = tf_stage1.transform_intrinsics(intrinsics_1080p)

    # One-time GPU helpers and fixed-capacity batch pool
    preprocessor = ImagePreprocessor(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        resize_hw=(640, 640),
        providers="cuda",
    )
    roi_batcher = RoiBatcher(output_hw=(224, 224), providers="cuda")
    embedding_pool = TensorPool(
        max_batch=32,
        sample_shape=(256,),
        dtype=np.float32,
        device="cuda",
    )
    unprojector = DepthUnprojector(
        height=640,
        width=640,
        intrinsics=intrinsics_640,
        flatten=True,
        providers="cuda",
    )

    # Load ONNX models (cache TensorRT engine once under .cache/trt)
    detector = IOBindingRunner.from_model(
        "weights/detector.onnx",
        providers="tensorrt",
        trt_cache_dir=Path(".cache/trt"),
    )
    embedder = IOBindingRunner.from_model("weights/embedder.onnx", providers="cuda")
    depth_net = IOBindingRunner.from_model("weights/depth.onnx", providers="cuda")
    ```

---

## Frame Loop

On every incoming frame, notice how dense images stay in GPU VRAM from the moment `preprocessor.run()` finishes—only tiny `(K, 4)` bounding boxes are copied back to Python:

```python title="per_frame_loop.py"
import cv2
from spatialhub.core import write_gl_buffer

frame_bgr = cv2.imread("frame.png")
frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

# 1. Upload compact uint8 HWC once -> normalized (1, 3, 640, 640) in CUDA VRAM
gpu_image = preprocessor.run(frame_rgb, sync=False)

# 2. Detect objects and convert tiny (K, 4) boxes back to 1080p camera coordinates
det_out = detector.run({"images": gpu_image}, sync=True)
boxes_640 = det_out["boxes"].numpy()[: embedding_pool.max_batch]
boxes_1080p = tf_stage1.to_source_boxes(boxes_640, clip=True)

# 3. Crop K ROIs directly from gpu_image into pre-allocated pool memory
roi_batch = roi_batcher.run(gpu_image, boxes_640, sync=False)
if roi_batch is not None:
    emb_view = embedding_pool.acquire(len(boxes_640))
    embedder.bind_output("embeddings", buffer=emb_view)
    embedder.run({"pixel_values": roi_batch}, sync=False)

# 4. Reuse gpu_image for depth -> GPU unprojection -> OpenGL VBO (or fallback)
depth_out = depth_net.run({"image": gpu_image}, sync=False)
points_3d = unprojector.run(depth_out["depth"], sync=True)
write_gl_buffer(
    gl_vertex_buffer,
    points_3d,
    interop=vertex_interop,
)
```

Notice why `sync=True` appears on `unprojector.run(...)` right before `write_gl_buffer()`: `write_gl_buffer()` copies memory on CUDA's default stream without checking ONNX Runtime's stream directly, so passing `sync=True` ensures the GPU finishes calculating every 3D point before the copy begins.

---

## Resource Teardown

When your application exits, always free CUDA-OpenGL wrappers **before** destroying OpenGL buffers and `gl_context`, then close pools and model runners:

```python title="teardown.py"
if vertex_interop is not None:
    vertex_interop.release()
gl_vertex_buffer.release()
gl_context.release()

embedding_pool.release()
components = (preprocessor, roi_batcher, unprojector, detector, embedder, depth_net)
for component in components:
    component.close()
```

---

## Lifecycle Rules

Keep this quick checklist handy when building your own `spatialhub.core` pipelines:

1. **Leave `sync=False` between GPU stages**: Only use `sync=True` when timing benchmarks, or right before passing a `DeviceTensor` to non-ORT code such as `write_gl_buffer()`. Calling `.numpy()` also waits for completion automatically.
2. **Use `with ... as ...:` (or `.close()` / `.release()`)**: And always release `CudaGLBuffer` / `CudaGLTexture` **before** calling `gl_context.release()`.
3. **Only keep heavy tensors on the GPU**: Downloading small control arrays like `(50, 4)` bounding boxes via `.numpy()` takes microseconds and keeps Python logic simple. Reserve GPU residency for images, feature maps, depth grids, and 3D point clouds.

---

## Related

- Browse every class signature and parameter docstring in the **[Core API Reference](api_reference.md)**.
- See ready-made perception models built on SpatialHub in **[Model Adapters Overview](../models/overview.md)**.

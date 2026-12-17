# SpatialHub

SpatialHub is a spatial perception library for building your own 3D systems. It lets you run multiple models without extra memory copies, pass common spatial data types between stages, and compute 3D geometry with minimal dependencies.

---

## Architecture

![SpatialHub Architecture](assets/arch_concept4_dataflow.svg)

### Core GPU Runtime

[`spatialhub.core`](core/overview.md) keeps multi-stage ONNX Runtime workflows (`CUDAExecutionProvider`, `TensorrtExecutionProvider`, `CPUExecutionProvider`) in GPU VRAM:

- **Device Memory & Binding**: `DeviceTensor`, `IOBindingRunner`, and `TensorPool` chain ONNX outputs directly on device, pre-allocate fixed-capacity batch buffers, and support zero-copy axis-0 slicing.
- **GPU Subgraphs**: `ImagePreprocessor`, `RoiBatcher`, and `DepthUnprojector` upload `uint8` frames once, crop masked ROIs, and back-project depth maps into 3D coordinates on GPU.
- **2D Coordinate Tracking**: `Transform2D` tracks resize, letterbox, and ROI crop provenance alongside camera intrinsics $K$.

### Spatial Data Structures

Dataclasses in [`spatialhub.structures`](structures/poses_and_cameras.md) standardize array shapes, dtypes, and coordinate frames across pipeline stages:

- **CPU or GPU Backing**: Array fields accept both `np.ndarray` and `DeviceTensor`, validating metadata without triggering GPU-to-CPU copies.
- **Leading Batch Axis**: Enforces $(N, \dots)$ shapes with synchronized multi-field slicing across boxes, masks, scores, embeddings, and poses.
- **Explicit `.cpu()` Readback**: Calling `.cpu()` on any container materializes its fields into pure NumPy arrays ready for `spatialhub.utils`.
- **OpenCV Camera Frame**: Standardizes 3D coordinates and $\mathrm{SE}(3)$ transforms ($+X$ right, $+Y$ down, $+Z$ forward).

### Geometry & Visualization Utilities

[`spatialhub.utils`](utilities/camera.md) provides stateless CPU NumPy and OpenCV functions operating directly on raw arrays:

- **Projection & Solvers**: Depth unprojection, camera intrinsics/projection transforms, $\mathrm{SE}(3)$ kinematics, PnP RANSAC, and Essential matrix pose recovery.
- **Meshes & Visuals**: Mesh loading, metric unit scaling, oriented bounding boxes, mask overlays, keypoint canvases, and 2D/3D annotations.

### OpenGL Rendering & Interop

[`spatialhub.utils.moderngl`](rendering/headless.md) and [`CudaGLBuffer` / `CudaGLTexture`](core/cuda_gl_interop.md) handle offscreen GPU rasterization, GLSL shader passes, and live display:

- **Headless Contexts**: Portable ModernGL context creation across EGL, OSMesa, and WGL backends.
- **Batched & Shader Passes**: Instanced multi-view `AtlasRenderer` and ping-pong `FullscreenRenderer`.
- **CUDA-GL Interop**: Zero-copy CUDA-to-OpenGL buffer and texture sharing with automatic CPU fallback on buffers when interop is unavailable.

### Blueprints & Reference Models

- **[Pipeline Blueprints](pipelines/monocular_pointcloud_stream.md)**: End-to-end scripts in `pipelines/` demonstrating how applications assemble `core`, `structures`, `utils`, and `moderngl` for point-cloud streaming, RGB-D/monocular fusion, and 6D pose tracking.
- **[Reference Models](models/overview.md)**: Pre-wired ONNX wrappers in `spatialhub.models` and isolated PyTorch-to-ONNX export scripts in `tools/export/` maintained on demand as reference examples.

---

## Next Steps

- **[Installation](getting_started/installation.md)**: Execution providers (`cpu`, `gpu`) and OpenGL rendering dependencies (`render`).
- **[Core Runtime](core/overview.md)**: Learn `DeviceTensor`, `IOBindingRunner`, GPU preprocessing, `Transform2D`, and CUDA-GL interop.
- **[Quickstart](getting_started/quickstart.md)**: Connect an ONNX model through `core`, `structures`, and `utils`, then explore the sample script.
- **[Structures](structures/poses_and_cameras.md)**: Inspect the standardized GPU/CPU containers and `.cpu()` bridge.
- **[Point-Cloud Stream](pipelines/monocular_pointcloud_stream.md)**: Study a complete `core` + ModernGL + `glfw` blueprint.

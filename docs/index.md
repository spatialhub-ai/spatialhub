# SpatialHub

SpatialHub is a zero-PyTorch Python library for composing ONNX vision models, geometric algorithms, and GPU rendering into 3D perception pipelines.

Building spatial perception systems typically means combining separate models—depth estimation, segmentation, feature extraction, keypoint matching, and 6D object pose—with geometric solvers and OpenGL display. Connecting them manually introduces CPU-to-GPU memory copies, conflicting coordinate frames, and model-specific glue code.

SpatialHub solves this across two complementary layers: standardized NumPy data contracts (`structures`) and model adapters for clean Python composition, plus GPU-resident `core` primitives for zero-copy ONNX chaining without PyTorch.

---

## Architecture

![SpatialHub Architecture](assets/arch_concept4_dataflow.svg)

### Input Data

Pipelines accept standard vision inputs as raw NumPy arrays, filepaths, or 3D mesh files:

- RGB images and video streams (`uint8` arrays in RGB channel order).
- Camera intrinsic matrices ($K \in \mathbb{R}^{3 \times 3}$) and depth maps.
- 3D CAD meshes (`.ply`, `.obj`, `.stl`) for template rendering and model-based tracking.

### Model Inference

Models run through isolated ONNX Runtime sessions without requiring PyTorch at runtime:

- **Hardware Acceleration**: Executes across `CUDAExecutionProvider`, `TensorrtExecutionProvider`, or `CPUExecutionProvider`.
- **Weight Resolution**: Resolves local `.onnx` paths or caches pretrained weights from Hugging Face Hub on first run.
- **Vision Tasks**: Covers monocular and multi-view depth estimation, proposal segmentation, visual embeddings, semi-dense matching, and 6D object pose.

### Core Runtime

`spatialhub.core` keeps multi-stage ONNX pipelines GPU-resident with minimal boilerplate:

- **Device Memory & Binding**: `DeviceTensor`, `IOBindingRunner`, and `TensorPool` chain ONNX outputs directly in VRAM and pre-allocate fixed-capacity batch buffers.
- **GPU Subgraphs**: `ImagePreprocessor`, `RoiBatcher`, and `DepthUnprojector` upload `uint8` frames once, crop masked ROIs, and back-project depth into 3D points on GPU.
- **2D Calibration**: `Transform2D` tracks resize, crop, and letterbox geometry alongside camera intrinsics $K$.

### Data Structures

Dataclasses in `spatialhub.structures` provide standardized contracts for both high-level model adapters and GPU-resident `core` outputs:

- **CPU or GPU Backing**: Array fields accept both `np.ndarray` and `DeviceTensor`, validating shapes and dtypes without triggering GPU-to-CPU downloads.
- **Leading Batch Axis**: Enforces $(N, \dots)$ shapes with synchronized multi-field slicing across boxes, masks, scores, and poses.
- **Explicit `.cpu()` Readback**: Calling `.cpu()` on any structure materializes all fields into pure NumPy arrays ready for `spatialhub.utils`.
- **OpenCV Camera Frame**: Standardizes 3D coordinates and $\mathrm{SE}(3)$ transforms ($+X$ right, $+Y$ down, $+Z$ forward).

### Geometry & Rendering

- **Spatial Utilities** (`spatialhub.utils`): Stateless CPU NumPy/OpenCV functions for projection, unprojection, $\mathrm{SE}(3)$ rigid transforms, metric depth mapping, and 2D/3D overlays (call `.cpu()` or `.numpy()` before passing GPU outputs).
- **OpenGL Rendering & Interop**: Offscreen ModernGL contexts (EGL, OSMesa, WGL) for batched CAD template rasterization and fullscreen shaders, plus interactive `glfw` visualization and optional `CudaGLBuffer` / `CudaGLTexture` sharing.

### Applications

- **Point-Cloud Streaming**: Real-time monocular depth unprojection directly into an interactive OpenGL viewer.
- **6D Pose Tracking**: CAD mesh registration and iterative pose refinement over video frames.
- **Zero-Shot CAD Detection**: Multi-view template rendering paired with masked ROI embeddings.
- **Dense 3D Fusion**: Metric point-cloud merging across RGB-D and monocular viewpoints.

---

## Next Steps

- **[Installation](getting_started/installation.md)**: Execution providers (`cpu`, `gpu`) and rendering dependencies (`render`).
- **[Quickstart](getting_started/quickstart.md)**: Depth estimation, segmentation, and 3D point-cloud unprojection walkthrough.
- **[Core Runtime](core/overview.md)**: GPU-resident tensors, `IOBindingRunner`, subgraphs, and OpenGL interop.
- **[Model Overview](models/overview.md)**: Supported ONNX model adapters and output contracts.
- **[Point-Cloud Stream](pipelines/monocular_pointcloud_stream.md)**: Real-time depth-to-OpenGL reference pipeline using `core`.

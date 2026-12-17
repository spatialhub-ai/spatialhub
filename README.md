<div align="center">
  <img src="https://raw.githubusercontent.com/spatialhub-ai/spatialhub/main/docs/assets/logo.svg" alt="SpatialHub Logo" width="340" />
  <p><strong>A spatial perception library for building your own 3D systems—running models without extra memory copies, sharing common spatial data types, and computing 3D geometry with minimal dependencies.</strong></p>

  [![PyPI version](https://badge.fury.io/py/spatialhub.svg)](https://badge.fury.io/py/spatialhub)
  [![Documentation](https://img.shields.io/badge/docs-spatialhub--ai.github.io-blue)](https://spatialhub-ai.github.io/spatialhub/)
  [![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
  [![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
</div>

---

## Overview

Building 3D perception systems usually means writing custom glue between model sessions, image preprocessing, coordinate conventions, and 3D geometry solvers. SpatialHub separates these responsibilities into standalone modules so multi-stage models can share memory without extra copies, exchange consistent batch-first data types, and hand off cleanly to CPU geometry or OpenGL rendering when needed.

| Layer | Module | Role | Documentation |
| :--- | :--- | :--- | :--- |
| **Core GPU Runtime** | `spatialhub.core` | Keep ONNX inference, `uint8` preprocessing, ROI cropping, buffer pooling, 2D intrinsics/coordinate tracking, depth unprojection, and GL uploads in GPU VRAM | [Core Docs](https://spatialhub-ai.github.io/spatialhub/core/overview/) |
| **Spatial Data Structures** | `spatialhub.structures` | Validate $(N, \dots)$ perception outputs across NumPy and GPU `DeviceTensor` arrays with batch slicing, OpenCV camera coordinates, and `.cpu()` readback | [Structures Docs](https://spatialhub-ai.github.io/spatialhub/structures/poses_and_cameras/) |
| **Geometry & Vision Utils** | `spatialhub.utils` | Provide stateless NumPy/OpenCV functions for projection, $\mathrm{SE}(3)$ transforms, PnP/epipolar solvers, CAD mesh prep, and 2D/3D visualization | [Utilities Docs](https://spatialhub-ai.github.io/spatialhub/utilities/camera/) |
| **OpenGL Rendering** | `spatialhub.utils.moderngl` | Run offscreen EGL/OSMesa/WGL contexts, instanced multi-view CAD atlas rasterization, and ping-pong GLSL shader passes | [Rendering Docs](https://spatialhub-ai.github.io/spatialhub/rendering/headless/) |

![SpatialHub Architecture](https://raw.githubusercontent.com/spatialhub-ai/spatialhub/main/docs/assets/arch_concept4_dataflow.svg)

---

## Installation

Requires **Python 3.10+**. Runtime dependencies are limited to `onnxruntime` / `onnxruntime-gpu`, `numpy`, `huggingface-hub`, and `opencv-python-headless`—no training frameworks (`torch`) are required.

### Standard Installation

```bash
# CPU execution
pip install "spatialhub[cpu]"

# NVIDIA GPU acceleration (CUDA / TensorRT)
pip install "spatialhub[gpu]"
```

### 3D CAD & OpenGL Rendering Support

For workflows requiring CAD mesh rasterization, OpenGL shaders, `glfw` display windows, or CUDA-OpenGL interop:

```bash
pip install "spatialhub[gpu,render]"
# or with CPU ONNX Runtime:
pip install "spatialhub[cpu,render]"
```

### Source Development (Using `uv`)

```bash
git clone https://github.com/spatialhub-ai/spatialhub.git
cd spatialhub
uv sync --extra gpu --extra render
```

---

## Quickstart

Load depth and camera intrinsics from `examples/assets/` into `DepthMap`, unproject to 3D points, and save a depth visualization:

```python
import numpy as np
from spatialhub.structures import DepthMap
from spatialhub.utils import (
    load_image,
    save_image,
    scale_depth,
    unproject_depth_map,
    visualize_depth,
)

# Load room depth (16-bit mm -> meters) and camera intrinsics K
raw_depth = load_image("examples/assets/room_depth_gt.png", color_mode=None)
intrinsics = np.load("examples/assets/room_intrinsics.npy")
scene = DepthMap(
    depth=scale_depth(raw_depth, depth_unit="mm"),
    intrinsics=intrinsics,
)

# Unproject depth to camera-space 3D points (H, W, 3) and save colormap
points_3d = unproject_depth_map(scene.depth[0], K=scene.intrinsics.matrix[0])
save_image(visualize_depth(scene.depth[0], colormap="inferno"), "depth_vis.png")
```

For running your own ONNX models in GPU memory step by step, start with the [Core Runtime guide](https://spatialhub-ai.github.io/spatialhub/core/overview/) or run `uv run python examples/quickstart.py`.

---

## Pipeline Blueprints (`pipelines/`)

The scripts in `pipelines/` show how applications combine `core`, `structures`, `utils`, and `moderngl`. Note that `pipelines/`, `spatialhub.models`, and `tools/` are reference implementations updated on demand rather than after every library change.

| Blueprint | Demonstrated Pattern | Documentation |
| :--- | :--- | :--- |
| **Monocular Point Cloud Stream** | Live `ImagePreprocessor` -> `IOBindingRunner` -> `DepthUnprojector` -> `CudaGLBuffer` + `glfw` viewer | [Guide](https://spatialhub-ai.github.io/spatialhub/pipelines/monocular_pointcloud_stream/) • [Script](pipelines/monocular_pointcloud_stream.py) |
| **RGB-D Scene Fusion** | Two-view pose via 3D-to-2D PnP RANSAC and dense metric point-cloud merging | [Guide](https://spatialhub-ai.github.io/spatialhub/pipelines/rgbd_fusion/) • [Script](pipelines/rgbd_fusion.py) |
| **Monocular Scene Fusion** | Two-view 5-point Essential RANSAC, depth estimation, and metric scale alignment | [Guide](https://spatialhub-ai.github.io/spatialhub/pipelines/monocular_fusion/) • [Script](pipelines/monocular_fusion.py) |
| **CAD Object Pose Tracking** | Model-based 6D rigid pose registration, filtering, and frame-to-frame tracking | [Guide](https://spatialhub-ai.github.io/spatialhub/pipelines/cad_pose_tracking/) • [Script](pipelines/cad_pose_tracking.py) |

```bash
# Live monocular depth-to-OpenGL point cloud stream
uv run python pipelines/monocular_pointcloud_stream.py

# Two-view RGB-D camera pose estimation and dense 3D scene reconstruction
uv run python pipelines/rgbd_fusion.py

# Two-view monocular pose, metric scale recovery, and 3D reconstruction
uv run python pipelines/monocular_fusion.py

# Model-based 6D CAD object pose tracking across video frames
uv run python pipelines/cad_pose_tracking.py
```

---

## Reference Models, Examples & ONNX Export

For common vision architectures, `spatialhub.models` provides pre-configured ONNX wrappers, `examples/` contains standalone scripts, and `tools/export/` provides isolated PEP 723 PyTorch-to-ONNX export scripts.

<details>
<summary>Model wrappers, standalone examples, and ONNX export scripts</summary>

| Model | Vision Task | Output Structure | Documentation |
| :--- | :--- | :--- | :--- |
| **Depth Anything 3** | Monocular & Multi-View Depth | `DepthMap` | [Docs](https://spatialhub-ai.github.io/spatialhub/models/depthanything3/) • [README](src/spatialhub/models/depth_anything_3/README.md) |
| **FastSAM** | Real-Time Proposal Segmentation | `InstanceSegmentation` | [Docs](https://spatialhub-ai.github.io/spatialhub/models/fastsam/) • [README](src/spatialhub/models/fastsam/README.md) |
| **SAM** | Automatic Mask Generation (AMG) | `InstanceSegmentation` | [Docs](https://spatialhub-ai.github.io/spatialhub/models/sam/) • [README](src/spatialhub/models/sam/README.md) |
| **DINOv2** | Visual Feature Extraction | `FeatureEmbedding` | [Docs](https://spatialhub-ai.github.io/spatialhub/models/dinov2/) • [README](src/spatialhub/models/dinov2/README.md) |
| **EfficientLoFTR** | Semi-Dense Feature Matching | `KeypointMatches` | [Docs](https://spatialhub-ai.github.io/spatialhub/models/eloftr/) • [README](src/spatialhub/models/efficient_loftr/README.md) |
| **CNOS** | CAD-Based Zero-Shot Object Detection | `InstanceSegmentation` | [Docs](https://spatialhub-ai.github.io/spatialhub/models/cnos/) • [README](src/spatialhub/models/cnos/README.md) |
| **FoundationPose** | 6D Object Pose Estimation & Tracking | `ObjectPose6D` | [Docs](https://spatialhub-ai.github.io/spatialhub/models/foundationpose/) • [README](src/spatialhub/models/foundationpose/README.md) |

```bash
# Standalone examples
uv run python examples/quickstart.py
uv run python examples/render_cad_atlas.py
uv run python examples/fullscreen_filter.py

# Isolated PEP 723 ONNX export scripts (no PyTorch installed in primary env)
uv run tools/export/export_depth_anything_3.py --variant small --static --fp16
uv run tools/export/export_dinov2.py --variant vits14 --static --fp16
uv run tools/export/export_fastsam.py --variant s --static --fp16
```

</details>

---

## Author & Contact

Developed and maintained by **Pankaj Kaushik** ([@pankajkaushik12](https://github.com/pankajkaushik12)).

* **Email**: pankajkaushik12r@gmail.com
* **GitHub Issues**: [spatialhub-ai/spatialhub/issues](https://github.com/spatialhub-ai/spatialhub/issues)
* **Documentation**: [spatialhub-ai.github.io/spatialhub](https://spatialhub-ai.github.io/spatialhub/)

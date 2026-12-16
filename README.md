<div align="center">
  <img src="https://raw.githubusercontent.com/spatialhub-ai/spatialhub/main/docs/assets/logo.svg" alt="SpatialHub Logo" width="340" />
  <p><strong>Zero-PyTorch Python library for composing deep vision models and geometric algorithms into spatial perception pipelines.</strong></p>

  [![PyPI version](https://badge.fury.io/py/spatialhub.svg)](https://badge.fury.io/py/spatialhub)
  [![Documentation](https://img.shields.io/badge/docs-spatialhub--ai.github.io-blue)](https://spatialhub-ai.github.io/spatialhub/)
  [![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
  [![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
</div>

---

## Architecture

SpatialHub pairs GPU-resident `core` ONNX runtime primitives with standardized NumPy spatial contracts and hardware OpenGL rendering:

![SpatialHub Architecture](https://raw.githubusercontent.com/spatialhub-ai/spatialhub/main/docs/assets/arch_concept4_dataflow.svg)

* **Input Ingestion**: Ingests raw RGB images, sequential video frames, pinhole camera intrinsics ($K \in \mathbb{R}^{3 \times 3}$), depth maps, and 3D CAD meshes (`.ply`, `.obj`, `.stl`).
* **Zero-PyTorch Inference**: Self-contained ONNX Runtime execution (`CUDAExecutionProvider`, `TensorrtExecutionProvider`, `CPUExecutionProvider`). Pretrained ONNX graphs are resolved locally or cached from Hugging Face Hub on first run.
* **Core GPU Runtime**: `DeviceTensor`, `IOBindingRunner`, `TensorPool`, `ImagePreprocessor`, `RoiBatcher`, `Transform2D`, and `DepthUnprojector` keep multi-stage ONNX pipelines in GPU VRAM without PyTorch.
* **Standardized Data Contracts**: Validated dataclasses in `spatialhub.structures` accept both NumPy arrays and GPU `DeviceTensor`s (with `.cpu()` materialization), automatic leading batch promotion $(N, \dots)$, synchronized slicing, and the OpenCV camera coordinate standard ($+X$ right, $+Y$ down, $+Z$ forward).
* **Geometry, Rendering & Interop**: Offscreen ModernGL rasterization and shaders alongside interactive `glfw` visualization, optional `CudaGLBuffer` / `CudaGLTexture` interop, $\mathrm{SE}(3)$ transformation algebra, and 3D overlays.
* **Downstream Pipelines**: Compose custom multi-stage pipelines for real-time point-cloud streaming, 6D object pose tracking, zero-shot CAD detection, and dense 3D reconstruction.

> **Maintenance Tier:** `spatialhub.core`, `spatialhub.structures`, `spatialhub.utils`, `spatialhub.utils.moderngl`, and `core`-based pipelines (`monocular_pointcloud_stream.py`) are actively maintained and kept in sync. Model adapters (`spatialhub.models`), `tools/export/`, and `tools/benchmark/` are reference implementations updated on demand and may lag recent `core` changes.

---

## Supported Models

| Model Architecture | Vision Task | Returned Dataclass | Documentation |
| :--- | :--- | :--- | :--- |
| **FoundationPose** | 6D Object Pose Estimation & Tracking | [`ObjectPose6D`](https://spatialhub-ai.github.io/spatialhub/structures/poses_and_cameras/#objectpose6d) | [Docs](https://spatialhub-ai.github.io/spatialhub/models/foundationpose/) • [README](src/spatialhub/models/foundationpose/README.md) |
| **EfficientLoFTR** | Semi-Dense Feature Matching | [`KeypointMatches`](https://spatialhub-ai.github.io/spatialhub/structures/perception_primitives/#keypointmatches) | [Docs](https://spatialhub-ai.github.io/spatialhub/models/eloftr/) • [README](src/spatialhub/models/efficient_loftr/README.md) |
| **Depth Anything 3** | Monocular & Multi-View Depth | [`DepthMap`](https://spatialhub-ai.github.io/spatialhub/structures/scene_and_bounds/#depthmap) | [Docs](https://spatialhub-ai.github.io/spatialhub/models/depthanything3/) • [README](src/spatialhub/models/depth_anything_3/README.md) |
| **DINOv2** | Visual Feature Extraction | [`FeatureEmbedding`](https://spatialhub-ai.github.io/spatialhub/structures/perception_primitives/#featureembedding) | [Docs](https://spatialhub-ai.github.io/spatialhub/models/dinov2/) • [README](src/spatialhub/models/dinov2/README.md) |
| **FastSAM** | Real-Time Proposal Segmentation | [`InstanceSegmentation`](https://spatialhub-ai.github.io/spatialhub/structures/perception_primitives/#instancesegmentation) | [Docs](https://spatialhub-ai.github.io/spatialhub/models/fastsam/) • [README](src/spatialhub/models/fastsam/README.md) |
| **SAM** | Automatic Mask Generation (AMG) | [`InstanceSegmentation`](https://spatialhub-ai.github.io/spatialhub/structures/perception_primitives/#instancesegmentation) | [Docs](https://spatialhub-ai.github.io/spatialhub/models/sam/) • [README](src/spatialhub/models/sam/README.md) |
| **CNOS** | CAD-Based Zero-Shot Object Detection | [`InstanceSegmentation`](https://spatialhub-ai.github.io/spatialhub/structures/perception_primitives/#instancesegmentation) | [Docs](https://spatialhub-ai.github.io/spatialhub/models/cnos/) • [README](src/spatialhub/models/cnos/README.md) |

---

## Installation

Requires **Python 3.10+**.

### Standard Installation

```bash
# CPU execution
pip install "spatialhub[cpu]"

# NVIDIA GPU acceleration (CUDA / TensorRT)
pip install "spatialhub[gpu]"
```

### 3D CAD & Offscreen Rendering Support

For pipelines requiring CAD mesh rasterization and OpenGL contexts (e.g., FoundationPose, CNOS, atlas rendering):

```bash
# CPU with rendering
pip install "spatialhub[cpu,render]"

# GPU with rendering
pip install "spatialhub[gpu,render]"
```

> [!NOTE]
> Do not install both `onnxruntime` and `onnxruntime-gpu` in the same Python environment, as their binary namespaces conflict.

### Development Setup via `uv`

```bash
git clone https://github.com/spatialhub-ai/spatialhub.git
cd spatialhub
uv sync --extra gpu --extra render
```

---

## Quickstart

### Composing Depth Estimation & 3D Point Cloud Unprojection

```python
import numpy as np
from spatialhub import DepthAnything3
from spatialhub.utils import (
    load_image,
    save_image,
    unproject_depth_map,
    visualize_depth,
)

# Load RGB image and pinhole camera intrinsics matrix (3x3)
image = load_image("examples/assets/room_image.jpg")
intrinsics = np.load("examples/assets/room_intrinsics.npy")

# Estimate metric depth map
with DepthAnything3(model_name="da3metric_large") as estimator:
    depth_result = estimator.estimate_depth(images=[image])
    pred_depth = depth_result.depth[0]

# Unproject metric depth map to 3D camera-space point cloud (N, 3)
point_cloud = unproject_depth_map(depth=pred_depth, K=intrinsics)
print(f"Reconstructed point cloud vertices: {point_cloud.shape}")

# Save depth visualization
colored_depth = visualize_depth(pred_depth, colormap="inferno")
save_image(colored_depth, "depth_visualization.png")
```

<p align="center">
  <img src="https://raw.githubusercontent.com/spatialhub-ai/spatialhub/main/docs/assets/da3_depth.png" alt="Depth Anything 3 Metric Depth Estimation" width="100%" />
</p>

<p align="center">
  <em>For an interactive 3D point cloud reconstruction with orbit controls, see <a href="https://spatialhub-ai.github.io/spatialhub/getting_started/quickstart/#reproject-to-3d">Reproject to 3D in the Quickstart Guide &rarr;</a></em>
</p>

### Real-Time Instance Segmentation (FastSAM)

```python
from spatialhub import FastSAM
from spatialhub.utils import blend_masks, load_image, save_image

image = load_image("examples/assets/room_image.jpg")

with FastSAM(model_variant="s") as segmentor:
    results = segmentor.generate_masks(image=image, conf_threshold=0.25, max_det=50)

overlay = blend_masks(image=image, masks=results.masks, alpha=0.45)
save_image(overlay, "segmented_instances.png")
```

<p align="center">
  <img src="https://raw.githubusercontent.com/spatialhub-ai/spatialhub/main/docs/assets/fastsam_masks.png" alt="FastSAM Real-Time Instance Segmentation" width="100%" />
</p>

### Semi-Dense Feature Matching (EfficientLoFTR)

```python
from spatialhub import EfficientLoFTR
from spatialhub.utils import load_image, save_image, visualize_matched_keypoints

image_a = load_image("examples/assets/scene_a.jpg")
image_b = load_image("examples/assets/scene_b.jpg")

with EfficientLoFTR(model_type="opt") as matcher:
    matches = matcher.match(image_a=image_a, image_b=image_b, max_dim=1024)

vis = visualize_matched_keypoints(
    image_a=image_a,
    image_b=image_b,
    keypoints_a=matches.keypoints_a,
    keypoints_b=matches.keypoints_b,
    confidence=matches.confidence,
    top_k=50,
)
save_image(vis, "keypoint_correspondences.png")
```

<p align="center">
  <img src="https://raw.githubusercontent.com/spatialhub-ai/spatialhub/main/docs/assets/eloftr_matches.png" alt="EfficientLoFTR Semi-Dense Feature Correspondences" width="100%" />
</p>

### Zero-Shot CAD Detection (CNOS)

```python
from spatialhub import CNOS, DINOv2, FastSAM
from spatialhub.utils import blend_masks, load_image, save_image

image = load_image("examples/assets/bba_sauce_rgb.png")
descriptor = DINOv2(model_variant="vitb14")
segmentor = FastSAM(model_variant="x")

with CNOS.from_cad_model(
    model="examples/assets/hope_000002.ply",
    model_unit="mm",
    descriptor=descriptor,
    segmentor=segmentor,
    object_name="bbq_sauce",
    num_viewpoints=42,
) as detector:
    results = detector.generate_masks(image=image, conf_threshold=0.60)

overlay = blend_masks(image=image, masks=results.masks)
save_image(overlay, "cad_detection.png")
```

<p align="center">
  <img src="https://raw.githubusercontent.com/spatialhub-ai/spatialhub/main/docs/assets/cnos_detection.png" alt="CNOS Zero-Shot CAD Object Detection" width="100%" />
</p>

### Model-Based 6D Pose Tracking (FoundationPose)

> [!NOTE]
> The `mustard0` RGB-D benchmark sequence and CAD model can be automatically downloaded by running `uv run python examples/foundationpose.py`.

```python
import glob
import numpy as np
from spatialhub import FoundationPose

# Load pinhole camera intrinsics matrix (3x3)
intrinsics = np.loadtxt("examples/assets/mustard0/cam_K.txt")

rgb_files = sorted(glob.glob("examples/assets/mustard0/rgb/*.png"))
depth_files = sorted(glob.glob("examples/assets/mustard0/depth/*.png"))
mask_files = sorted(glob.glob("examples/assets/mustard0/masks/*.png"))

with FoundationPose(
    intrinsics=intrinsics,
    model="examples/assets/mustard0/mesh/textured_simple.obj",
    model_unit="m",
    model_name="mustard",
) as tracker:
    # Register initial 6D pose from first RGB-D frame and 2D segmentation mask
    init_pose = tracker.register(
        rgb=rgb_files[0],
        depth=depth_files[0],
        mask=mask_files[0],
        depth_unit="mm",
    )
    print(f"Registered pose translation: {init_pose.pose[0, :3, 3]}")

    # Track 6D pose sequentially in subsequent RGB-D frames
    next_pose = tracker.track(
        rgb=rgb_files[1],
        depth=depth_files[1],
        depth_unit="mm",
    )
    print(f"Tracked pose translation: {next_pose.pose[0, :3, 3]}")
```

<p align="center">
  <img src="https://raw.githubusercontent.com/spatialhub-ai/spatialhub/main/docs/assets/foundationpose_tracking.gif" alt="FoundationPose 6D Object Pose Tracking" width="100%" />
</p>

<p align="center">
  <em>For sequential tracking execution, see <a href="https://spatialhub-ai.github.io/spatialhub/pipelines/cad_pose_tracking/">CAD Object Pose Tracking Guide &rarr;</a></em>
</p>

---

## Reference Pipelines

Multi-stage perception workflows composing model adapters, standardized structures, and geometric solvers into end-to-end tasks:

| Pipeline | Description | Documentation |
| :--- | :--- | :--- |
| **CAD Object Pose Tracking** | Category-agnostic 6D rigid object pose registration and continuous video tracking. | [Guide](https://spatialhub-ai.github.io/spatialhub/pipelines/cad_pose_tracking/) • [Script](pipelines/cad_pose_tracking.py) |
| **RGB-D Scene Fusion** | Two-view camera pose estimation via 3D-to-2D PnP RANSAC and dense point cloud fusion. | [Guide](https://spatialhub-ai.github.io/spatialhub/pipelines/rgbd_fusion/) • [Script](pipelines/rgbd_fusion.py) |
| **Monocular Scene Fusion** | Two-view pose estimation via 5-point Essential RANSAC, metric depth estimation, and scale alignment. | [Guide](https://spatialhub-ai.github.io/spatialhub/pipelines/monocular_fusion/) • [Script](pipelines/monocular_fusion.py) |
| **Monocular Point Cloud Stream** | Live depth-to-point-cloud streaming using `spatialhub.core`, GPU unprojection, and CUDA-OpenGL interop. | [Guide](https://spatialhub-ai.github.io/spatialhub/pipelines/monocular_pointcloud_stream/) • [Script](pipelines/monocular_pointcloud_stream.py) |

```bash
# Model-based 6D CAD object pose tracking across continuous video streams
uv run python pipelines/cad_pose_tracking.py

# Two-view RGB-D camera pose estimation and dense 3D scene reconstruction
uv run python pipelines/rgbd_fusion.py

# Two-view monocular pose, metric scale recovery, and 3D reconstruction
uv run python pipelines/monocular_fusion.py

# Live monocular depth-to-OpenGL point cloud stream
uv run python pipelines/monocular_pointcloud_stream.py
```

---

## Runnable Demonstration Scripts

Full standalone demonstration scripts with CLI parsing and visual canvas generation are located under `examples/`:

```bash
# Instance proposal segmentation
uv run python examples/fastsam.py

# Monocular metric depth estimation
uv run python examples/depth_anything_3.py

# Semi-dense local feature matching
uv run python examples/efficient_loftr.py

# Global image embedding & cosine similarity
uv run python examples/dinov2.py

# CAD-based zero-shot detection
uv run python examples/cnos.py

# Model-based 6D pose tracking
uv run python examples/foundationpose.py --max-frames 30

# Multi-view CAD atlas rasterization
uv run python examples/render_cad_atlas.py
```

---

## ONNX Model Export

Standalone ONNX export scripts in `tools/export/` convert upstream PyTorch checkpoints into standardized, validated ONNX graphs. Each script uses [PEP 723 inline script metadata](https://peps.python.org/pep-0723/) so `uv run` executes them in isolated ephemeral environments without installing PyTorch into the primary runtime:

| Model Architecture | Supported Variants | Target Task |
| :--- | :--- | :--- |
| [**Depth Anything 3**](tools/export/export_depth_anything_3.py) | `small`, `base`, `large`, `giant`, `mono_large`, `metric_large` | Monocular & Multi-View Depth |
| [**FoundationPose**](tools/export/export_foundationpose.py) | `refiner`, `scorer` | 6D Object Pose Refinement & Scoring |
| [**EfficientLoFTR**](tools/export/export_efficient_loftr.py) | `full`, `opt` | Semi-Dense Keypoint Matching |
| [**DINOv2**](tools/export/export_dinov2.py) | `vits14`, `vitb14`, `vitl14`, `vitg14` | Image Patch & Token Embeddings |
| [**FastSAM**](tools/export/export_fastsam.py) | `s`, `x` | Real-Time Proposal Segmentation |
| [**SAM**](tools/export/export_sam.py) | `vit_b`, `vit_l`, `vit_h` | Promptable Mask Generation |

```bash
# Export individual model variants
uv run tools/export/export_depth_anything_3.py --variant base
uv run tools/export/export_foundationpose.py --variant refiner
uv run tools/export/export_efficient_loftr.py --variant opt
uv run tools/export/export_dinov2.py --variant vitb14
uv run tools/export/export_fastsam.py --variant s
uv run tools/export/export_sam.py --variant vit_b
```

---

## Author & Contact

Developed and maintained by **Pankaj Kaushik** ([@pankajkaushik12](https://github.com/pankajkaushik12)).

* **Email**: pankajkaushik12r@gmail.com
* **GitHub Issues**: [spatialhub-ai/spatialhub/issues](https://github.com/spatialhub-ai/spatialhub/issues)
* **Documentation**: [spatialhub-ai.github.io/spatialhub](https://spatialhub-ai.github.io/spatialhub/)

---

## License

SpatialHub is released under the [Apache 2.0 License](LICENSE). Pretrained ONNX model weights fetched from Hugging Face Hub maintain their respective upstream licenses.

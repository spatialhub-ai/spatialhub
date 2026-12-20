# Place Recognition

Visual Place Recognition (VPR) answers a concrete localization question: given a new camera image, which previously visited frame shows the same place, and what is the 3D camera motion between them? Solving that end-to-end connects two distinct neural networks—a global descriptor encoder and a local keypoint matcher—with GPU preprocessing, vector search, 3D pose verification, and point-cloud fusion.

This reference pipeline pairs **DINOv2** (for `CLS`-token global feature embeddings) with **EfficientLoFTR** (for semi-dense local keypoint matching). Because preprocessing and output handling depend on those two model architectures, the configuration shown here is tailored to DINOv2 and EfficientLoFTR rather than a fixed universal sequence. Reading through how `spatialhub.core`, `spatialhub.structures`, and `spatialhub.utils` link these stages in [pipelines/visual_place_recognition.py](https://github.com/spatialhub-ai/spatialhub/blob/main/pipelines/visual_place_recognition.py) shows where to adjust things if you swap in different models or datasets.

![SpatialHub GPU Retrieval and 6-DoF Verification](../assets/vpr_topk_retrieval.png)

---

## Overview

VPR splits into two complementary passes because global image descriptors and geometric verification solve different halves of the problem:

1. **Coarse retrieval (DINOv2)**: Compresses each image into a single feature vector (`CLS` token) so the query can be compared against the whole database in one matrix multiply. Global descriptors are fast, but visually similar places (like two corners of the same office) can score close together.
2. **Fine geometric verification (EfficientLoFTR + PnP)**: Takes only the top few retrieved candidates, finds dense 2D pixel correspondences between the query and each candidate, and checks whether a single rigid 3D camera pose explains them.

ONNX Runtime already provides `session.io_binding()` to keep one model's tensors on the GPU. SpatialHub handles the **between-model** work: preparing image tensors for each network's input format, accumulating normalized descriptors into one GPU bank without bouncing to CPU, scoring and selecting top candidates in VRAM, tracking coordinate mappings back to camera pixels, and running metric 3D geometry.

=== "With SpatialHub (GPU Bank & Typed Contracts)"

    ```python title="vpr_with_spatialhub.py"
    # Write each batch's L2-normalized descriptors straight into a GPU bank slice
    normalizer.run(descriptors, out=bank_buffer[start:end], sync=False)

    # Score all database vectors in VRAM and copy only top-K indices to CPU
    scores = similarity.run(normalized_query, bank, sync=False)
    top_scores, top_indices = topk.run(scores, k=3, sync=True)

    # Match keypoints and check whether a single 3D pose explains the pair
    matches = match_pair(matcher_model, matcher_preproc, db_img, query_img)
    transform, inlier_mask = verify_pair_pnp(matches, db_depth, k_rgb)
    ```

=== "Without SpatialHub (CPU Round-Trips & Manual Glue)"

    ```python title="vpr_without_spatialhub.py"
    # Resize and normalize on CPU, then download every descriptor batch to NumPy
    desc_list.append(desc_sess.run(None, {"image": cpu_batch})[0])
    bank_np = np.concatenate(desc_list, axis=0)
    bank_np /= np.linalg.norm(bank_np, axis=-1, keepdims=True) + 1e-6

    # Score and sort the full database on CPU
    scores = query_vec @ bank_np.T
    top_idx = np.argsort(-scores, axis=-1)[:, :3]
    ```

Each SpatialHub component covers one clear piece of plumbing while keeping model choices and geometry thresholds explicit in your script:

| Stage | SpatialHub Component | Role in This Pipeline | What You Can Customize |
| :--- | :--- | :--- | :--- |
| **Model Wiring** | `IOBindingRunner`, `TensorSpec` | Reads input/output names, shapes, and dtypes from each model | Load different descriptor or matcher weights |
| **Frame Prep** | `ImagePreprocessor`, `to_color` | Uploads compact `uint8` frames; resizes, pads, and normalizes on GPU | Change `channels`, `mean`/`std`, `resize_hw`, `pad_to_multiple` |
| **Bank Storage** | `TensorPool`, `DeviceTensor`, `FeatureEmbedding` | Allocates one contiguous GPU buffer for all database vectors | Slice views for temporal windows or subsets |
| **Vector Search** | `L2Normalizer`, `CosineSimilarity`, `TopK` | Normalizes vectors and ranks top-`K` matches on GPU | Change `k` dynamically at query time |
| **Matching** | `KeypointMatches`, `Transform2D` | Wraps pixel pairs + scores and un-maps resized/padded coordinates | Support resized or cropped matcher inputs |
| **6-DoF Check** | `DepthMap`, `unproject_points`, `solve_pnp_ransac`, `RigidTransform3D` | Estimates relative 3D camera pose and filters outlier pairs | Adjust consensus thresholds for your scene |
| **3D Fusion** | `DepthUnprojector`, `transform_points` | Lifts verified pair depth maps on GPU and aligns both point clouds | Stream to a live viewer instead of saving `.ply` |

![Place Recognition Pipeline Architecture](../assets/vpr_workflow.svg)

---

## Stages

Dense image tensors, global descriptors, similarity scores, and full-frame depth unprojection stay on the GPU. Data crosses to CPU only for compact outputs—like the top-`K` candidate indices and `(M, 2)` matched keypoints passed to OpenCV PnP RANSAC.

### Model Inspection

DINOv2 and EfficientLoFTR expect completely different inputs, and even within DINOv2, exported graphs vary in resolution (`224x224` or larger multiples of `14`), batch mode (dynamic batch size vs. fixed static batch), embedding dimension (`384`, `768`, `1024`), and numeric precision (`float32` vs. `float16`).

Instead of hardcoding those properties in multiple places, load each model with `IOBindingRunner` and read its graph signature via `.input()` and `.output()`. Each returns a `TensorSpec` holding `.name`, `.shape`, and `.dtype`:

```python title="inspect_and_prepare.py"
import numpy as np
from spatialhub.core import IOBindingRunner, ImagePreprocessor
from spatialhub.utils.constants import IMAGENET_MEAN, IMAGENET_STD

descriptor_model = IOBindingRunner.from_model(
    args.descriptor_model,
    providers=args.providers,
)
descriptor_input = descriptor_model.input()
hw = descriptor_input.shape[-2:]

# Configure DINOv2 preprocessing from the loaded graph's shape and dtype:
# letterbox keeps aspect ratio square, and ImageNet mean/std centers RGB pixels
descriptor_preprocessor = ImagePreprocessor(
    channels=3,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
    resize_hw=hw if all(isinstance(d, int) for d in hw) else (224, 224),
    resize_mode="letterbox",
    output_dtype=descriptor_input.dtype,
    providers=args.providers,
)
```

Notice how `all(isinstance(d, int) for d in hw)` handles both static-shape graphs (where `hw` is `(224, 224)`) and dynamic-shape exports (where `shape` contains symbolic strings like `"height"` and falls back to `(224, 224)`).

EfficientLoFTR uses a separate `ImagePreprocessor` because its architecture expects grayscale images in `[0, 1]` whose height and width are divisible by `32` (so its multi-scale feature pyramid downsamples evenly). Converting RGB frames to single-channel grayscale on CPU via `to_color(img, "GRAY")` cuts the PCIe upload by 3x before GPU padding:

```python title="matcher_prep_setup.py"
matcher_model = IOBindingRunner.from_model(
    args.matcher_model,
    providers=args.providers,
)
matcher_preprocessor = ImagePreprocessor(
    channels=1,
    pixel_scale=1.0 / 255.0,
    pad_to_multiple=32,
    output_dtype=np.float32,
    providers=args.providers,
)
```

### Database Encoding

Before any query arrives, `encode_database()` encodes every sampled frame from the training split into one L2-normalized `(N, D)` feature matrix in GPU VRAM.

A naive loop copies every batch of DINOv2 outputs back to CPU (`descriptors.numpy()`), concatenates them with NumPy, and uploads the finished `(N, D)` array back to GPU for search. To avoid that GPU-CPU-GPU round-trip:

1. **`TensorPool`** pre-allocates one contiguous `(capacity, D)` GPU buffer (`bank_buffer`) sized for the whole database.
2. **`L2Normalizer.run(..., out=bank_buffer[start:end])`** normalizes each batch and writes the unit vectors directly into that slice of `bank_buffer` inside VRAM.
3. **`FeatureEmbedding`** wraps the valid slice `bank_buffer[:total_frames]` with explicit metadata (`embedding_type="global"`, `l2_normalized=True`).

```python title="encode_database_bank.py"
from spatialhub.core import L2Normalizer, TensorPool
from spatialhub.structures import FeatureEmbedding
from spatialhub.utils import load_image

normalizer = L2Normalizer(
    ndim=2,
    input_dtype=descriptor_input.dtype,
    providers=args.providers,
)

input_spec = descriptor_model.input()
output_spec = descriptor_model.output()
static_batch = input_spec.shape[0] if isinstance(input_spec.shape[0], int) else None
step = static_batch if static_batch is not None else 16
embed_dim = int(output_spec.shape[-1])
capacity = (
    ((total_frames + step - 1) // step) * step if static_batch else total_frames
)

with TensorPool(
    max_batch=capacity,
    sample_shape=(embed_dim,),
    dtype=np.float32,
    device=descriptor_model.device,
    device_id=descriptor_model.device_id,
    memory_format="generic",
) as bank_pool:
    bank_buffer = bank_pool.acquire(capacity)
    for start in range(0, total_frames, step):
        batch = records[start : start + step]
        imgs = [load_image(r.rgb_path, color_mode="RGB") for r in batch]
        if static_batch is not None and len(imgs) < static_batch:
            imgs.extend([imgs[-1]] * (static_batch - len(imgs)))
        batch_tensor = descriptor_preprocessor.run(
            np.stack(imgs, axis=0),
            sync=False,
        )
        descriptors = descriptor_model.run(
            {input_spec.name: batch_tensor},
            sync=False,
        )[output_spec.name]
        normalizer.run(
            descriptors,
            out=bank_buffer[start : start + len(imgs)],
            sync=False,
        )

    # Zero-copy slice retains its GPU allocation even after TensorPool exits
    db_embeddings = FeatureEmbedding(
        features=bank_buffer[:total_frames],
        embedding_type="global",
        l2_normalized=True,
    )
```

Three design details make this work across different model exports:

- **Float16 safety**: `L2Normalizer` casts `float16` features up to `float32` before squaring and summing, preventing numeric overflow while emitting `float32` unit vectors for dot-product search.
- **Static vs. dynamic batching**: If an export locks `batch_size` (e.g., `16`), `encode_database()` rounds `capacity` up to a multiple of `step`, repeats the last image on the tail batch so every inference call sees a full batch, and trims back to `[:total_frames]`.
- **Lifetime & temporal slicing**: `bank_buffer[:total_frames]` is a `DeviceTensor` view that holds its own reference to the underlying GPU memory after `TensorPool` closes. In single-camera SLAM, you can also slice `db_embeddings.features[:t - min_gap]` to exclude recent frames without copying or building a mask tensor.

### Candidate Retrieval

Because every row in `db_embeddings.features` already has unit L2 length, normalizing the query descriptor once lets **`CosineSimilarity`** score the entire database with a single matrix multiply (`query @ database.T`), and **`TopK`** selects the highest-scoring indices on GPU.

Passing `sync=False` queues preprocessing, DINOv2 inference, normalization, and cosine scoring back-to-back on the GPU stream without pausing Python; passing `sync=True` on `topk.run(...)` waits once at the end so Python can read the compact `(1, K)` indices and scores:

```python title="query_retrieval.py"
from spatialhub.core import CosineSimilarity, TopK

similarity = CosineSimilarity(providers=args.providers)
topk = TopK(ndim=2, largest=True, sorted=True, providers=args.providers)

query_tensor = descriptor_preprocessor.run(query_image, sync=False)
query_desc = descriptor_model.run(
    {descriptor_input.name: query_tensor},
    sync=False,
)[descriptor_model.output().name]
normalized_query = normalizer.run(query_desc, sync=False)

# Compare (1, D) query against (N, D) database bank and select top-K on GPU
similarity_scores = similarity.run(
    normalized_query,
    db_embeddings.features,
    sync=False,
)
top_scores, top_indices = topk.run(similarity_scores, k=args.top_k, sync=True)
```

`L2Normalizer`, `CosineSimilarity`, and `TopK` are compiled with symbolic ONNX axes, so changing `--top-k` at runtime, adding more database frames, or switching to a larger embedding dimension requires no changes here.

### Pair Matching

High cosine similarity is only an appearance clue—for instance, two separate desks in the same office can both score above `0.87`. Next, `match_pair()` checks each top-`K` candidate using EfficientLoFTR, which takes two grayscale images `(image0, image1)` and returns semi-dense `(M, 2)` matched keypoint coordinates `(mkpts0_f, mkpts1_f)` plus per-match confidence scores (`mconf`):

```python title="pair_matching.py"
from spatialhub.structures import KeypointMatches
from spatialhub.utils import to_color

db_gray = to_color(database_image, "GRAY")[..., None]
q_gray = to_color(query_image, "GRAY")[..., None]
height, width = db_gray.shape[:2]

# Stack both frames into one batch so slices do not alias the reused output buffer
pair_input = np.stack([db_gray, q_gray], axis=0)
pair_batch = matcher_preprocessor.run(pair_input, sync=False)
db_tensor, q_tensor = pair_batch[0:1], pair_batch[1:2]

in0, in1 = matcher_model.input_names[:2]
outputs = matcher_model.run(
    {in0: db_tensor, in1: q_tensor},
    output_device="cpu",
    sync=True,
)
keypoints_a = outputs["mkpts0_f"].numpy().astype(np.float32)
keypoints_b = outputs["mkpts1_f"].numpy().astype(np.float32)
confidence = outputs["mconf"].numpy().astype(np.float32)

# Un-map coordinates back to source image pixels before checking bounds
frame_transform = matcher_preprocessor.transform_for((height, width))
keypoints_a = frame_transform.to_source_points(keypoints_a)
keypoints_b = frame_transform.to_source_points(keypoints_b)
```

Two details prevent subtle bugs when adapting this stage:

1. **Batch both grayscale frames together**: `IOBindingRunner` reuses its auto-bound output buffer across consecutive `run()` calls. Calling `matcher_preprocessor.run(db_gray)` followed by `matcher_preprocessor.run(q_gray)` would overwrite `db_tensor` in place with `q_gray` before EfficientLoFTR executes. Stacking them into a `(2, H, W, 1)` batch gives distinct zero-copy slices (`pair_batch[0:1]` and `pair_batch[1:2]`).
2. **Coordinate un-mapping with `transform_for()`**: If you configure `matcher_preprocessor` to resize or letterbox large images (assuming query and database share dimensions), EfficientLoFTR outputs keypoints in the *preprocessed* pixel grid. `matcher_preprocessor.transform_for((height, width))` returns the exact `Transform2D` so `to_source_points()` maps keypoints back to original sensor coordinates before bounds filtering drops any points that landed in padding bars.

### Pose Verification

Once `match_pair()` wraps the filtered correspondences in `KeypointMatches`, `verify_pair_pnp()` checks whether a single rigid 3D camera motion (`SE(3)`) explains them:

1. Sample the RGB-aligned database `DepthMap` at each database keypoint `matches.keypoints_a` and keep points within valid sensor range (`[0.2, 5.0]` m).
2. Lift those 2D pixels and metric depths into 3D camera coordinates using `unproject_points()`.
3. Run 3D-to-2D **PnP RANSAC** (`solve_pnp_ransac()`) against query pixels `matches.keypoints_b`, testing which pose projects the 3D points within `4.0 px` of their matched query pixels, followed by Levenberg-Marquardt refinement (`refine_lm=True`).
4. Accept the candidate only if consensus clears all three geometric gates: at least `30` inliers (`MIN_INLIERS`), `>= 35%` inlier ratio (`MIN_INLIER_RATIO`), and `>= 25 px` spatial spread (`MIN_SPREAD_PX`, ensuring matches are distributed across the frame rather than clustered on one object).

```python title="verify_pnp.py"
from spatialhub.structures import RigidTransform3D
from spatialhub.utils import solve_pnp_ransac, unproject_points

points_3d = unproject_points(
    matches.keypoints_a[valid_depth],
    sampled_depth[valid_depth],
    camera_matrix,
)
relative_mat, valid_inliers = solve_pnp_ransac(
    points_3d=points_3d,
    points_2d=matches.keypoints_b[valid_depth],
    intrinsics=camera_matrix,
    reprojection_error_px=4.0,
    refine_lm=True,
)
transform = RigidTransform3D(relative_mat) if accepted else None
```

Returning `RigidTransform3D | None` alongside the boolean `inlier_mask` cleanly separates verified matches (`transform is not None`) from false positives while letting visualization slice `matches[inlier_mask]` natively to draw green inliers vs. red outliers:

![Rejected vs Verified Loop Correspondences](../assets/vpr_verification_matches.png)

### Point-Cloud Fusion

During verification, `unproject_points()` only lifts ~1,800 sparse keypoints on CPU. When fusing the full RGB-D views for the winning verified candidate (highest inlier count among accepted matches), however, each `640x480` depth map contains `307,200` pixels.

**`DepthUnprojector`** precomputes the camera's normalized ray grid on GPU once and lifts both full `DepthMap` frames into `(N, H * W, 3)` 3D coordinates directly in VRAM (`flatten=True`). The database cloud is then transformed into the query camera's coordinate frame via `transform_points(..., winner.transform.matrix[0])`, lightly tinted green to make structural alignment easy to inspect, merged with the query cloud, and written to `.ply` with `trimesh`.

```python title="fuse_verified_pair.py"
from spatialhub.core import DepthUnprojector
from spatialhub.utils import transform_points

with DepthUnprojector(
    height=height,
    width=width,
    intrinsics=calibration.rgb_intrinsics.matrix[0],
    z_min=0.2,
    z_max=5.0,
    flatten=True,
    providers=args.providers,
) as unprojector:
    db_pts = unprojector.run(winner_depth.depth[0], sync=True).numpy()[0]
    q_pts = unprojector.run(query_depth.depth[0], sync=True).numpy()[0]

valid_db = db_pts[:, 2] > 0.0
aligned_db_pts = transform_points(db_pts[valid_db], winner.transform.matrix[0])
```

---

## 3D Viewer

Interactive 3D view of the fused verified pair (`seq-04/frame-000550` green-tinted and aligned into `seq-06/frame-000000` using the PnP-estimated `RigidTransform3D`):

<iframe src="../../assets/fusion_point_cloud_viewer.html?mode=vpr" width="100%" height="540px" style="border: 1px solid var(--md-default-fg-color--lightest); border-radius: 8px; margin: 1rem 0;" title="Interactive 3D Verified Loop Point Cloud Viewer"></iframe>

---

## Model Assumptions

If you substitute another descriptor architecture, local matcher, or RGB-D sensor, these five defaults in the script control model-specific and dataset-specific behavior:

| Assumption | Default (DINOv2 + EfficientLoFTR + 7-Scenes) | How to Adapt |
| :--- | :--- | :--- |
| **Descriptor Input & Normalization** | ImageNet RGB (`mean`, `std`), `"letterbox"` to `descriptor_input.shape[-2:]` | Adjust `channels`, `mean`, `std`, or `resize_mode` in `descriptor_preprocessor`. |
| **Descriptor Output Tensor** | Single `CLS` token output (`descriptor_model.output().name`) | Specify a node name (`descriptor_model.output("cls_token")`) for multi-output models. |
| **Matcher Input & Stride** | Grayscale `1/255.0`, `pad_to_multiple=32` | Pass `resize_hw` if your matcher requires fixed dimensions; `match_pair()` maps points back automatically when query and database share resolution. |
| **Matcher Output Keys** | `mkpts0_f`, `mkpts1_f`, `mconf` | Update the dictionary keys read inside `match_pair()` to match your matcher graph. |
| **Depth Registration & Gates** | Raw 16-bit depth warped from `K_depth` to `K_rgb` (`[0.2, 5.0]` m); `30` inliers / `35%` / `25 px` | Skip `load_aligned_depth()` if your sensor already outputs RGB-aligned depth, and tune thresholds for indoor vs. outdoor scale. |

---

## Execution

### Dataset

The reference script uses [7-Scenes `office`](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) under `data/7scenes/office`:

- `calibration.txt` supplies `K_rgb`, `K_depth`, `T_depth_to_rgb`, and `T_rgb_to_depth`. Each raw 16-bit depth map is warped from `K_depth` into the `K_rgb` pixel grid via farthest-to-nearest Z-buffering, and `*.pose.txt` (`T_world_depth`) is converted via `T_world_rgb = T_world_depth @ T_rgb_to_depth` for ground-truth pose error evaluation.
- `TrainSplit.txt` (`seq-01`, `seq-03`, `seq-04`, `seq-05`, `seq-08`, `seq-10`) builds the database (`120` frames at `--stride 50`).
- The default query frame is `data/7scenes/office/seq-06/frame-000000.color.png` (from `TestSplit.txt`).

### Command

```bash
uv run python pipelines/visual_place_recognition.py
```

### Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--dataset-dir` | `Path` | `data/7scenes/office` | Root directory containing `calibration.txt`, `TrainSplit.txt`, and `seq-*`. |
| `--query-image` | `Path` | `data/7scenes/office/seq-06/frame-000000.color.png` | Single RGB query frame (expects matching `.depth.png` and optional `.pose.txt`). |
| `--descriptor-model` | `Path` | `onnx_weight/dinov2_vits14.onnx` | Global image descriptor model path. |
| `--matcher-model` | `Path` | `onnx_weight/eloftr_outdoor_opt.onnx` | Dual-image local keypoint matcher model path. |
| `--providers` | `str` | `cuda` | Execution provider (`cuda`, `cpu`, or `tensorrt`). |
| `--stride` | `int` | `50` | Frame subsampling stride for encoding `TrainSplit.txt`. |
| `--top-k` | `int` | `3` | Number of top cosine-similarity candidates verified. |
| `--output-dir` | `Path` | `examples/output/vpr_7scenes_office` | Output directory for PNGs and `fused_verified_loop.ply`. |

---

## Output

Verified run on `data/7scenes/office` (`120` database frames vs. `seq-06/frame-000000.color.png`, calibrated via `calibration.txt`):

| Rank | Status | Database Frame | Cosine Sim | PnP Inliers | GT Pose Error |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `#1` | `VERIFIED` | `seq-04/frame-000500.color.png` | `0.931` | `1094 / 1838` (`60%`) | `2.36°`, `3.32 cm` |
| `#2` | `SELECTED` | `seq-04/frame-000550.color.png` | `0.897` | `1285 / 1838` (`70%`) | `1.21°`, `2.11 cm` |
| `#3` | `REJECTED` | `seq-04/frame-000850.color.png` | `0.873` | `332 / 1838` (`18%`) | — |

The winning pair exports `445,552` fused vertices to `examples/output/vpr_7scenes_office/fused_verified_loop.ply`.

---

## Scope & Boundaries

- `spatialhub.core`, `spatialhub.structures`, and `spatialhub.utils` connect preprocessing, tensor lifetimes, vector retrieval, two-view PnP, and GPU unprojection inside one script.
- Multi-frame pose-graph optimization, bundle adjustment, hierarchical approximate nearest-neighbor indexes (IVF/HNSW), and persistent map serialization sit outside SpatialHub's scope.

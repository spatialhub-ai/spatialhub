# 2D Transforms

In real applications, a single camera frame often passes through multiple resolutions:

1. **Camera sensor**: `1920x1080` widescreen (`16:9`).
2. **Object detector**: `640x640` square—either stretched directly, or **letterboxed** (scaled uniformly to fit with padding bars on top and bottom so objects keep their shape).
3. **ROI classifier / pose model**: `224x224` cropped patch around one object.
4. **Depth estimator**: `480x640` depth grid.

Now imagine your `224x224` model predicts a corner point at `(112, 112)` inside its tiny crop. Where is that point in the raw `1920x1080` camera image? And if you turn the `480x640` depth map into 3D coordinates, how do you adjust your camera calibration?

Manually juggling `scale_x`, `scale_y`, `pad_x`, `pad_y`, and crop offsets across three models is one of the easiest ways to introduce silent 1-pixel drift or skewed 3D geometry. **`Transform2D`** tracks every resize, letterbox, and crop automatically so points, boxes, and camera intrinsics stay exact across any chain of stages.

---

## Coordinate Systems

Across SpatialHub, 2D pixel coordinates follow the standard image convention:

- `(0, 0)` is the **top-left corner** of the image.
- `+x` moves **right** across columns (`width`); `+y` moves **down** across rows (`height`).
- Bounding boxes use `[x1, y1, x2, y2]` pixel corners.

Every resize, letterbox pad, or crop maps a pixel `(x_source, y_source)` into `(x_target, y_target)` by scaling and shifting:

$$
x_{\text{target}} = s_x \, x_{\text{source}} + t_x, \qquad
y_{\text{target}} = s_y \, y_{\text{source}} + t_y
$$

`Transform2D` stores `source_hw`, `target_hw`, `scale_xy = (sx, sy)`, and `offset_xy = (tx, ty)` for a stage. Pick the constructor that matches how you prepared the image:

| Constructor | What It Represents | Scale `(sx, sy)` & Offset `(tx, ty)` |
| :--- | :--- | :--- |
| `from_resize(source_hw, target_hw)` | Direct resize (`ImagePreprocessor(resize_hw=...)`) | Stretches width (`dst_w / src_w`) and height (`dst_h / src_h`), zero offset |
| `from_letterbox(source_hw, target_hw, center=True)` | Aspect-preserving resize + padding bars | Uniform scale `min(dst_w / src_w, dst_h / src_h)`, equal padding `(pad_x, pad_y)` |
| `from_roi(source_hw, bbox_xyxy, target_hw)` | Cropping box `[x1, y1, x2, y2]` into a fixed patch | Scales box width/height to `target_hw`, shifting `(x1, y1)` to `(0, 0)` |

---

## Box Mapping

Once your `640x640` detector outputs bounding boxes, `to_source_boxes(..., clip=True)` maps them right back into original `1920x1080` coordinates and clamps edges inside image bounds:

```python title="map_boxes_to_camera.py"
import numpy as np
from spatialhub.core import Transform2D

# Record how the 1920x1080 frame was letterboxed into 640x640
tf_stage1 = Transform2D.from_letterbox(
    source_hw=(1080, 1920),
    target_hw=(640, 640),
)

boxes_640 = np.array([[100.0, 180.0, 300.0, 420.0]], dtype=np.float32)

# Un-pad and un-scale boxes back to raw 1920x1080 camera pixels
boxes_1080p = tf_stage1.to_source_boxes(boxes_640, clip=True)
print("Boxes in 1080p:", boxes_1080p)
# Boxes in 1080p: [[300. 120. 900. 840.]]

# Forward mapping uses to_target_boxes() / to_target_points()
```

---

## Composition

Suppose Stage 2 crops object `boxes_640[0]` from the `640x640` image into a `224x224` patch and finds a keypoint at `(112.0, 112.0)` (right in the center of the crop). Instead of manually undoing Stage 2 and then undoing Stage 1, chain both transforms once with `compose()`:

![Multi-Stage Coordinate Transform Chain](../assets/core_transform_chain.svg)

Read `tf_roi.compose(tf_stage1)` from **right to left** (just like math notation $g(f(x))$): apply `tf_stage1` first, then `tf_roi`. As a safety check, `compose()` verifies `tf_stage1.target_hw == tf_roi.source_hw` and raises `ValueError` immediately if you pass them in the wrong order:

```python title="compose_multi_stage.py"
import numpy as np
from spatialhub.core import Transform2D

tf_stage1 = Transform2D.from_letterbox(
    source_hw=(1080, 1920),
    target_hw=(640, 640),
)
boxes_640 = np.array([[100.0, 180.0, 300.0, 420.0]], dtype=np.float32)

tf_roi = Transform2D.from_roi(
    source_hw=(640, 640),
    bbox_xyxy=boxes_640[0],
    target_hw=(224, 224),
)

# Apply tf_stage1 first (1080p -> 640x640), then tf_roi (640x640 -> 224x224)
tf_full = tf_roi.compose(tf_stage1)

keypoints_224 = np.array([[112.0, 112.0]], dtype=np.float32)
keypoints_1080p = tf_full.to_source_points(keypoints_224)
print("Keypoint in 1080p camera:", keypoints_1080p)
```

---

## Camera Intrinsics

To convert a 2D pixel + depth value into a 3D point in meters, you need the camera's **intrinsic matrix** $K \in \mathbb{R}^{3 \times 3}$:

$$
K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}
$$

In simple terms:

- **Focal lengths `(fx, fy)`** measure zoom/field of view in **pixels**.
- **Optical center `(cx, cy)`** marks where the center of the lens hits the image in **pixels** (usually near `(width / 2, height / 2)`).

Because all four numbers are measured in pixels of the original `1920x1080` image, if your depth model runs at `480x640`, you **must** scale and shift $K$ to match `480x640`—otherwise every 3D point comes out stretched or shifted off-center. `transform_intrinsics(K)` updates $K$ cleanly for any resize, letterbox, or crop:

```python title="scale_camera_intrinsics.py"
import numpy as np
from spatialhub.core import Transform2D

intrinsics_1080p = np.array(
    [
        [1200.0, 0.0, 960.0],
        [0.0, 1200.0, 540.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)

tf_depth = Transform2D.from_resize(
    source_hw=(1080, 1920),
    target_hw=(480, 640),
)
intrinsics_depth = tf_depth.transform_intrinsics(intrinsics_1080p)
print("Scaled intrinsics for 480x640:\n", intrinsics_depth)
```

Notice that `Transform2D` specifically covers **axis-aligned 2D scaling and translation** (resize, letterbox, crop, and intrinsics $K$). Lens distortion/undistortion, perspective warps, and 3D $\mathrm{SE}(3)$ rigid transforms live outside `spatialhub.core` (such as `spatialhub.utils` or OpenCV).

---

## Next

With coordinates and scaled camera calibration aligned, you are ready to turn flat 2D depth maps into 3D point clouds directly on GPU in **[Converting Depth to 3D Points](depth_unprojection.md)**.

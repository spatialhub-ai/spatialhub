# Depth Unprojection

A depth model outputs a single distance value $Z$ (in meters) at every pixel `(u, v)`. For tasks like robot obstacle avoidance, object sizing, 3D grasping, `.ply` export, or 3D visualization, you need full 3D coordinates `(X, Y, Z)` in meters rather than a flat depth grid.

Doing that math on the CPU with NumPy `meshgrid` means copying millions of depth floats back over PCIe every frame. **`DepthUnprojector`** keeps the depth map on the GPU and converts it into 3D points directly in VRAM using `IOBindingRunner`. *(No OpenGL or rendering libraries are needed here.)*

---

## Pinhole Model

Every pixel `(u, v)` in an image corresponds to a straight viewing ray shooting out of the camera lens:

- `u` is the horizontal pixel column, `v` is the vertical pixel row.
- The camera intrinsic matrix $K$ from the previous chapter holds focal length `(fx, fy)` and optical center `(cx, cy)`.
- Using SpatialHub's OpenCV camera frame (`+X` right, `+Y` down, `+Z` forward along the lens):

$$
X = \frac{u - c_x}{f_x} \cdot Z, \qquad
Y = \frac{v - c_y}{f_y} \cdot Z, \qquad
Z = \text{depth}[v, u]
$$

Notice something important: for a fixed image size `(H, W)` and camera calibration $K$, the ray slopes $\frac{u - c_x}{f_x}$ and $\frac{v - c_y}{f_y}$ **never change from frame to frame**.

`DepthUnprojector` uses `normalized_ray_grid()` to precompute that `(1, 3, H, W)` table of rays **once at startup**. On every frame during your loop, the GPU only masks out invalid depths outside `[z_min, z_max]` (setting them to `(0, 0, 0)`) and multiplies valid depths by the ray table.

![GPU Depth Unprojection Flow](../assets/core_pinhole_unprojection.svg)

Note what `DepthUnprojector` stops at: it outputs raw camera-frame 3D coordinates `(X, Y, Z)` for a single depth map. Tasks such as metric scale alignment, temporal smoothing, ICP/pose registration, or multi-view surface fusion sit downstream in your application or `spatialhub.utils`.

---

## Output Shapes

Pick `flatten=False` or `flatten=True` based on what reads the 3D points next:

=== "Organized Grid (`flatten=False`)"

    Keeps the `(N, H, W, 3)` image grid intact so pixel `(v, u)` maps straight to its `(X, Y, Z)` point—ideal when indexing 3D points inside bounding boxes or masks:

    ```python title="unproject_grid.py"
    import numpy as np
    import onnxruntime as ort
    from spatialhub.core import DepthUnprojector

    has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    provider = "cuda" if has_cuda else "cpu"
    intrinsics = np.array(
        [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    depth_map = np.full((1, 1, 480, 640), 1.5, dtype=np.float32)  # meters

    with DepthUnprojector(
        height=480,
        width=640,
        intrinsics=intrinsics,
        z_min=0.1,
        z_max=10.0,
        flatten=False,
        providers=provider,
    ) as unprojector:
        point_map = unprojector.run(depth_map, sync=True)
        print("Organized 3D grid:", point_map.shape, point_map.dtype)
        # Organized 3D grid: (1, 480, 640, 3) float32
    ```

=== "Flat Vertex List (`flatten=True`)"

    Reshapes the output on GPU to `(N, H * W, 3)`—ideal for saving point clouds or uploading straight to an OpenGL vertex buffer:

    ```python title="unproject_flat.py"
    import numpy as np
    import onnxruntime as ort
    from spatialhub.core import DepthUnprojector

    has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    provider = "cuda" if has_cuda else "cpu"
    intrinsics = np.array(
        [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    depth_map = np.full((480, 640), 2.0, dtype=np.float32)  # (H, W) also accepted

    with DepthUnprojector(
        height=480,
        width=640,
        intrinsics=intrinsics,
        z_min=0.1,
        z_max=10.0,
        flatten=True,
        providers=provider,
    ) as unprojector:
        points_flat = unprojector.run(depth_map, sync=True)
        print("Flat 3D vertices:", points_flat.shape, points_flat.dtype)
        # Flat 3D vertices: (1, 307200, 3) float32
    ```

---

## Resolution Scaling

Suppose your camera is calibrated at `1920x1080`, but your depth network predicts at `480x640`. Remember from **[Tracking Coordinates & Calibration](spatial_transform.md)** to scale $K$ first so 3D rays match the smaller depth grid:

```python title="unproject_scaled_camera.py"
import numpy as np
import onnxruntime as ort
from spatialhub.core import DepthUnprojector, Transform2D

has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
provider = "cuda" if has_cuda else "cpu"

intrinsics_1080p = np.array(
    [[1200.0, 0.0, 960.0], [0.0, 1200.0, 540.0], [0.0, 0.0, 1.0]],
    dtype=np.float32,
)
tf_depth = Transform2D.from_resize(
    source_hw=(1080, 1920),
    target_hw=(480, 640),
)
intrinsics_depth = tf_depth.transform_intrinsics(intrinsics_1080p)

with DepthUnprojector(
    height=480,
    width=640,
    intrinsics=intrinsics_depth,
    providers=provider,
) as unprojector:
    points = unprojector.run(np.full((480, 640), 1.5, dtype=np.float32), sync=True)
```

---

## Parameters

| Option / Helper | What It Does |
| :--- | :--- |
| **Accepted input shapes** | Automatically handles `(H, W)`, `(N, H, W)`, and `(N, 1, H, W)` arrays or GPU `DeviceTensor`s |
| **`input_dtype=np.float16`** | Set if your depth network outputs `float16`; casts to `float32` on GPU before computing 3D `float32` points |
| **`z_min` / `z_max`** | Depths below `z_min` or above `z_max` (for instance `0.0` sky/invalid sensor returns) become `(0.0, 0.0, 0.0)` |
| **`normalized_ray_grid(h, w, K)`** | Builds the `(1, 3, H, W)` float32 ray grid directly if you want to embed it inside your own `.onnx` graph |

---

## Next

- If your application uses 3D points headlessly (robot control, measurements, saving files), continue straight to **[Putting It All Together](end_to_end_pipeline.md)**.
- If you also draw live 3D graphics or run OpenGL shaders with `moderngl`, read **[OpenGL Interop](cuda_gl_interop.md)** next.

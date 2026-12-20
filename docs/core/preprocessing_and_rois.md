# Preprocessing

OpenCV (`cv2`) and camera drivers give you raw images in CPU memory as `uint8` numbers (`0..255`) arranged as `(Height, Width, 3)` (`"hwc"`). Vision neural networks, however, expect resized floating-point numbers (`float16` or `float32`) arranged as `(Batch, 3, Height, Width)` (`"nchw"`), scaled and centered around per-channel `mean` and `std` values.

If you do that conversion on the CPU before uploading—and then crop detected objects on the CPU afterward—two bottlenecks slow your frame rate down:

1. **Uploading 4x more bytes than necessary**: Casting a `1920x1080` RGB `uint8` image (`~6.2 MB`) to `float32` on the CPU expands it to `~24.9 MB` before crossing PCIe, and reordering channels from `HWC` to `NCHW` copies the entire image again.
2. **Slow crop-and-resize loops**: When your first model finds $K$ objects, running `cv2.resize()` $K$ times in a Python loop on the CPU and uploading a `(K, 3, 224, 224)` batch scales linearly with how many objects appear in the scene.

`ImagePreprocessor` and `RoiBatcher` move both steps onto the GPU by running tiny ONNX subgraphs through `IOBindingRunner`.

---

## Normalization

`ImagePreprocessor` takes a `uint8` image (`HWC` or `NHWC`), sends the small `uint8` bytes across PCIe **just once**, and runs `Transpose -> Cast -> Resize -> Multiply -> Subtract` inside GPU memory.

Instead of multiplying, subtracting, and dividing in three separate passes, it combines `pixel_scale`, `mean`, and `std` into a single multiply and subtract pair:

$$
\text{output} = \text{pixel} \times \frac{\text{pixel_scale}}{\text{std}} - \frac{\text{mean}}{\text{std}}
$$

This produces the exact same numbers as `((pixel * pixel_scale) - mean) / std`, while doing less work per pixel on the GPU.

```python title="gpu_image_prep.py"
import numpy as np
import onnxruntime as ort
from spatialhub.core import ImagePreprocessor

has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
provider = "cuda" if has_cuda else "cpu"

# Note: cv2.imread() returns BGR; convert to RGB with cv2.COLOR_BGR2RGB first
frame_rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)

with ImagePreprocessor(
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    pixel_scale=1.0 / 255.0,
    resize_hw=(640, 640),
    output_dtype=np.float16,
    providers=provider,
) as preprocessor:
    gpu_image = preprocessor.run(frame_rgb, sync=False)
    print("Ready on GPU:", gpu_image.shape, gpu_image.dtype, gpu_image.device)
    # Ready on GPU: (1, 3, 640, 640) float16 cuda
```

Because `gpu_image` stays in GPU VRAM, your detector, a depth network, and the ROI cropper below can all read the exact same `gpu_image` without ever uploading the camera frame twice.

!!! tip "Use `providers="cuda"` for small utility graphs"
    Pass `"cuda"` (rather than `"auto"`) to `ImagePreprocessor` on NVIDIA machines so ONNX Runtime executes directly on CUDA without invoking TensorRT compilation checks on `uint8` input nodes.

!!! note "Direct Resize vs. Letterbox Padding"
    Setting `resize_hw=(640, 640)` with the default `resize_mode="resize"` stretches width and height directly. Pass `resize_mode="letterbox"` to preserve aspect ratio with symmetric padding on GPU, `pad_to_multiple=32` to align spatial dimensions to a model's stride, and `preprocessor.transform_for(source_hw)` (backed by `Transform2D`, covered two chapters ahead) to map predicted boxes or keypoints back to the original image.

---

## ROI Extraction

After your first model runs, you often get $K$ bounding boxes `[x1, y1, x2, y2]` marking detected objects—each box is called a **Region of Interest (ROI)**. Now suppose a second model needs each detected object cropped and resized to `224x224`.

Instead of pulling the full frame back to CPU and running a Python `for box in boxes: cv2.resize(...)` loop, `RoiBatcher` crops and resamples all $K$ regions directly from `gpu_image` in a single GPU pass. On the default single-frame path (`batch_indices=None`, `N=1`, `sampling_ratio=1`), it uses ONNX `GridSample` (`mode="bilinear"`, casting FP16 inputs to FP32 internally); when `batch_indices` is given, `N > 1`, or `sampling_ratio != 1`, it uses ONNX `RoiAlign` (`mode="avg"`, `coordinate_transformation_mode="half_pixel"`).

When Stage 1 also produces segmentation masks (for example, from SAM or FastSAM), pass `masks=` so `RoiBatcher` crops each mask at the same box location, thresholds it against `mask_threshold` (default `0.5`), and **zeros out background pixels** before Stage 2 runs—even if the masks are at a lower resolution than `gpu_image` (such as `160x160` masks on a `640x640` image):

=== "Box Crops Only"

    ```python title="gpu_roi_cropping.py"
    import numpy as np
    import onnxruntime as ort
    from spatialhub.core import ImagePreprocessor, RoiBatcher

    has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    provider = "cuda" if has_cuda else "cpu"
    frame_rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # Two detected boxes in 640x640 pixel coordinates
    boxes_640 = np.array(
        [
            [80.0, 60.0, 240.0, 260.0],
            [310.0, 140.0, 500.0, 420.0],
        ],
        dtype=np.float32,
    )

    with (
        ImagePreprocessor(
            resize_hw=(640, 640),
            output_dtype=np.float16,
            providers=provider,
        ) as preproc,
        RoiBatcher(
            output_hw=(224, 224),
            dtype=np.float16,
            spatial_scale=1.0,
            providers=provider,
        ) as roi_batcher,
    ):
        gpu_image = preproc.run(frame_rgb, sync=False)
        roi_batch = roi_batcher.run(gpu_image, boxes_640, sync=True)

        if roi_batch is not None:
            print("Cropped ROI batch:", roi_batch.shape, roi_batch.dtype)
            # Cropped ROI batch: (2, 3, 224, 224) float16
    ```

=== "Box + Segmentation Mask"

    ```python title="gpu_masked_roi_cropping.py"
    import numpy as np
    import onnxruntime as ort
    from spatialhub.core import ImagePreprocessor, RoiBatcher

    has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    provider = "cuda" if has_cuda else "cpu"
    frame_rgb = np.full((480, 640, 3), 255, dtype=np.uint8)
    boxes = np.array([[100.0, 80.0, 300.0, 280.0]], dtype=np.float32)

    # Example mask at half resolution (240x320); scaled automatically to 480x640
    masks = np.zeros((1, 240, 320), dtype=np.float32)
    masks[0, 60:120, 75:125] = 1.0

    with (
        ImagePreprocessor(output_dtype=np.float16, providers=provider) as preproc,
        RoiBatcher(
            output_hw=(224, 224),
            dtype=np.float16,
            mask_threshold=0.5,
            providers=provider,
        ) as roi_batcher,
    ):
        gpu_image = preproc.run(frame_rgb, sync=False)
        masked_rois = roi_batcher.run(
            gpu_image,
            boxes,
            masks=masks,
            sync=True,
        )
        if masked_rois is not None:
            print("Masked ROI batch:", masked_rois.shape, masked_rois.dtype)
            # Masked ROI batch: (1, 3, 224, 224) float16
    ```

---

## Guidelines

| Scenario | What Happens | What to Do |
| :--- | :--- | :--- |
| **No objects detected (`K == 0`)** | `roi_batcher.run(...)` returns `None` immediately | Wrap Stage 2 in `if roi_batch is not None:` so empty frames skip inference cleanly |
| **Zeroing background (`masks=...`)** | Accepts `(K, Hm, Wm)` or `(K, 1, Hm, Wm)` masks and zeros pixels `<= mask_threshold` | Automatically rescales `rois` if `(Hm, Wm)` differs from `gpu_image`. Pass `mask_threshold=0.0` if your model outputs raw mask logits instead of `[0, 1]` probabilities |
| **Boxes use different pixel coordinates** | `spatial_scale` multiplies all `boxes_xyxy` by one float before sampling | Keep `spatial_scale=1.0` when boxes already match `gpu_image` pixels. Use a factor like `0.5` only if width and height shrank equally (`sx == sy`). If aspect ratio changed (`1920x1080 -> 640x640`), map boxes using `Transform2D` first |
| **Boxes or masks on CPU vs. GPU** | `(K, 4)` boxes are tiny; masks may already live on GPU | CPU NumPy arrays auto-cast to `dtype`; CUDA `DeviceTensor`s must already match `RoiBatcher(dtype=...)` |
| **Multiple images batched (`N > 1`)** | Need to tell each box which image it came from | Pass `batch_indices` (an `int64` array of shape `(K,)` with values in `0..N-1`). Defaults to zeros for single frames |
| **Stage 2 uses different `mean`/`std`** | `RoiBatcher` subtracts `mean` and divides by `std` *after* masking | If Stage 1 and Stage 2 use different normalizations, keep `ImagePreprocessor` at default `mean=(0,0,0), std=(1,1,1)` (`[0, 1]` range) or pass only the relative adjustment |

---

## Next

You can now upload frames once and crop $K$ objects on GPU. Notice one lingering issue, though: $K$ changes on every video frame (`2`, `11`, `0`, `7`). Next, see how **[Handling Changing Object Counts](tensor_pool.md)** keeps GPU memory steady with zero per-frame allocations.

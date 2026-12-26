# OpenGL Interop

!!! info "Skip this page if your application does not render with OpenGL"
    You only need this page when your app renders live 3D graphics or runs GLSL shaders with **`moderngl`**. Headless robotics, analytics, and file-export pipelines do not import `moderngl`, `CudaGLBuffer`, or `CudaGLTexture`.

---

## Architecture

Even when OpenGL (`moderngl`) and ONNX Runtime (`CUDA`) run on the exact same NVIDIA GPU, they live inside separate driver worlds:

- Pushing a GPU point cloud into OpenGL the naive way means calling `.numpy()` (copying VRAM -> CPU RAM) and `gl_buffer.write(...)` (copying CPU RAM -> OpenGL VRAM).
- Reading a rendered OpenGL image into an AI model the naive way means calling `glReadPixels()` (stalling the renderer to copy to CPU) and uploading it right back to CUDA.

**CUDA-OpenGL interop** lets CUDA temporarily lock an OpenGL buffer or texture, read or write it **inside GPU memory**, and unlock it so OpenGL can draw immediately.

### Staging Fallback

Zero-copy OpenGL sharing works **only when OpenGL and CUDA execute on the same NVIDIA GPU**. On hybrid laptops—where integrated Intel or AMD graphics runs the display while a discrete NVIDIA GPU runs CUDA—or on CPU-only hosts, direct sharing is blocked by the graphics driver.

You handle both hardware setups cleanly with two lines: check support once at startup using `CudaGLBuffer.is_supported(gl_context)`, and upload via `write_gl_buffer()` so your loop automatically falls back to host transfer when needed:

```python title="probe_opengl_interop.py"
import moderngl
from spatialhub.core import CudaGLBuffer

gl_context = moderngl.create_standalone_context()
use_cuda_gl = CudaGLBuffer.is_supported(gl_context, device_id=0)
print("Same-GPU CUDA-GL interop available:", use_cuda_gl)
gl_context.release()
```

---

## Vertex Buffers

An OpenGL `moderngl.Buffer` (Vertex Buffer, SSBO, or PBO) stores flat 1D bytes in VRAM, so CUDA can point straight at it without staging copies.

### Buffer Write

When CUDA replaces every vertex on every frame, open `CudaGLBuffer` with `access="write_discard"` so the driver skips preserving old OpenGL bytes, and call `write_gl_buffer()`:

```python title="upload_points_to_gl.py"
import moderngl
import numpy as np
from spatialhub.core import (
    CudaGLBuffer,
    DeviceTensor,
    write_gl_buffer,
)

gl_context = moderngl.create_standalone_context()
use_cuda_gl = CudaGLBuffer.is_supported(gl_context, device_id=0)

num_points = 480 * 640
gl_vertex_buffer = gl_context.buffer(reserve=num_points * 3 * 4)
vertex_interop = (
    CudaGLBuffer(gl_vertex_buffer, access="write_discard")
    if use_cuda_gl
    else None
)

# In a real GPU loop, `points_3d` comes from UnprojectDepth(..., sync=True)
points_3d = DeviceTensor.from_numpy(np.zeros((1, num_points, 3), dtype=np.float32))
write_gl_buffer(
    gl_vertex_buffer,
    points_3d,
    interop=vertex_interop,
)

# Release interop BEFORE releasing the OpenGL buffer and context
if vertex_interop is not None:
    vertex_interop.release()
gl_vertex_buffer.release()
gl_context.release()
```

### Zero-Copy Mapping

OpenGL and CUDA must never touch the same resource at the same moment. Wrapping access inside `with interop.mapped_tensor(...) as input_dt:` locks the buffer for CUDA on entry, hands you a usable `DeviceTensor`, and releases `input_dt` and unlocks OpenGL on exit:

```python title="read_gl_buffer_in_cuda.py"
import moderngl
import numpy as np
from spatialhub.core import CudaGLBuffer

gl_context = moderngl.create_standalone_context()
if CudaGLBuffer.is_supported(gl_context, device_id=0):
    raw_bytes = np.zeros((1, 3, 224, 224), dtype=np.float32).tobytes()
    gl_input_buffer = gl_context.buffer(raw_bytes)

    with CudaGLBuffer(gl_input_buffer, access="read_only") as input_interop:
        with input_interop.mapped_tensor(
            (1, 3, 224, 224),
            np.float32,
            memory_format="nchw",
        ) as input_dt:
            # Pass `input_dt` into `runner.run({"images": input_dt}, sync=True)`
            print("Mapped CUDA pointer:", input_dt.data_ptr(), input_dt.shape)

    gl_input_buffer.release()
gl_context.release()
```

---

## 2D Textures

Unlike 1D vertex buffers, a 2D `moderngl.Texture` is stored inside the GPU in a **tiled 2D layout** optimized for graphics caching, whereas ONNX Runtime requires **row-by-row linear** GPU pointers.

`CudaGLTexture` bridges that layout automatically by allocating a reusable linear GPU staging buffer and copying between tiled and linear VRAM (`cudaMemcpy2DFromArray` / `cudaMemcpy2DToArray`). Calling `mapped_tensor()` on `CudaGLTexture` automatically sets `(height, width, components)` and dtype from the OpenGL texture:

```python title="read_gl_texture_in_cuda.py"
import moderngl
from spatialhub.core import CudaGLTexture
from spatialhub.ops import PreprocessImage

gl_context = moderngl.create_standalone_context()
if CudaGLTexture.is_supported(gl_context, device_id=0):
    # ModernGL takes (width, height); DeviceTensor uses (height, width, channels)
    gl_texture = gl_context.texture((640, 480), components=3, dtype="f1")

    with (
        CudaGLTexture(gl_texture, access="read_only") as tex_interop,
        PreprocessImage(
            resize_hw=(224, 224),
            providers="cuda",
        ) as preprocess,
    ):
        with tex_interop.mapped_tensor() as frame_dt:
            # frame_dt defaults to (480, 640, 3) uint8, memory_format="hwc"
            gpu_image = preprocess(frame_dt, sync=True)
            print("Preprocessed shape:", gpu_image.shape, gpu_image.device)

    gl_texture.release()
gl_context.release()
```

---

## Lifecycle

| Class | OpenGL Resource | How CUDA Accesses It | Best For |
| :--- | :--- | :--- | :--- |
| `CudaGLBuffer` | `moderngl.Buffer` | Direct linear pointer | 3D vertex buffers, point clouds, packed `NCHW` tensors |
| `CudaGLTexture` | `moderngl.Texture` | Tiled `cudaArray` + linear GPU staging buffer | Rendered camera/color/depth textures |

| `access` Mode | On `map()` | On `unmap()` / `copy_from()` |
| :--- | :--- | :--- |
| `"read_only"` | Syncs OpenGL -> CUDA | Skips write-back (`copy_from()` raises `ValueError`) |
| `"write_discard"` | Skips reading old OpenGL data | Copies CUDA output -> OpenGL |
| `"read_write"` | Syncs OpenGL -> CUDA | Flushes CUDA changes back to OpenGL |

!!! danger "Three rules to avoid OpenGL/CUDA crashes"
    1. **Release interop first**: Always call `.release()` (or exit `with`) on `CudaGLBuffer` and `CudaGLTexture` **before** calling `.release()` on OpenGL buffers/textures or `gl_context.release()`.
    2. **Rebuild after `orphan()`**: Calling `gl_buffer.orphan()` moves OpenGL memory; release and re-create `CudaGLBuffer` around the resized buffer.
    3. **Pass `sync=True` before copying to OpenGL**: Call `sync=True` on your final ONNX/unprojection stage right before `write_gl_buffer()` so GPU compute finishes writing before the copy starts.

---

## Next

Every building block is now in place. See them work together in **[Putting It All Together](end_to_end_pipeline.md)**.

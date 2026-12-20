# Core API Reference

Complete symbol reference for `spatialhub.core`.

---

## Tensors & Pooling

::: spatialhub.core.tensor.DeviceTensor
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.tensor.MemoryFormat
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.tensor.as_device_tensor
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.tensor.as_numpy
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.pool.TensorPool
    options:
      show_root_heading: true
      show_source: false

---

## Inference

::: spatialhub.core.runtime.IOBindingRunner
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.runtime.GraphOp
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.runtime.TensorSpec
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.runtime.resolve_execution_providers
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.runtime.create_ort_session
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.runtime.resolve_model_path
    options:
      show_root_heading: true
      show_source: false

---

## Preprocessing & Geometry

::: spatialhub.core.preproc.ImagePreprocessor
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.preproc.RoiBatcher
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.view.Transform2D
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.unproject.DepthUnprojector
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.unproject.normalized_ray_grid
    options:
      show_root_heading: true
      show_source: false

---

## Vector Ops

::: spatialhub.core.ops.L2Normalizer
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.ops.CosineSimilarity
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.ops.TopK
    options:
      show_root_heading: true
      show_source: false

---

## Interop

::: spatialhub.core.cuda_gl.CudaGLBuffer
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.cuda_gl.CudaGLTexture
    options:
      show_root_heading: true
      show_source: false

::: spatialhub.core.cuda_gl.write_gl_buffer
    options:
      show_root_heading: true
      show_source: false

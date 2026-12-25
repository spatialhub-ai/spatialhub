"""GPU-resident dynamic ROI cropping, masking, and renormalization via ONNX subgraphs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from spatialhub.core import blocks
from spatialhub.core.graph import GraphBuilder
from spatialhub.core.runtime import GraphOp, IOBindingRunner
from spatialhub.core.tensor import DeviceTensor, as_device_tensor


class RoiBatcher(GraphOp):
    """Extracts and resizes K bounding-box ROIs (with optional masks) from an NCHW tensor on GPU."""

    def __init__(
        self,
        output_hw: tuple[int, int],
        *,
        channels: int = 3,
        dtype: np.dtype | type = np.float32,
        sampling_ratio: int = 1,
        spatial_scale: float = 1.0,
        mask_threshold: float = 0.5,
        mean: tuple[float, ...] | None = None,
        std: tuple[float, ...] | None = None,
        providers: list[str | tuple[str, dict[str, Any]]] | tuple[str, dict[str, Any]] | str | None = None,
        session_options: ort.SessionOptions | None = None,
        trt_cache_dir: str | Path | None = None,
        trt_fp16: bool = True,
    ) -> None:
        """Build an in-memory RoiAlign (+ optional mask & renormalization) ONNX subgraph.

        Args:
            output_hw: Target `(height, width)` for each cropped ROI.
            channels: Channel count of the input NCHW tensor.
            dtype: Tensor element dtype (`np.float32` or `np.float16`).
            sampling_ratio: RoiAlign sampling grid density per bin (default: 1).
            spatial_scale: Scale from input box coordinates to feature-map coordinates (default: 1.0).
            mask_threshold: Threshold applied to aligned masks; pixels <= threshold are zeroed (default: 0.5).
            mean: Optional per-channel mean subtracted after RoiAlign (and masking).
            std: Optional per-channel std dividing centered ROI outputs.
            providers: Execution provider specification forwarded to `resolve_execution_providers`.
            session_options: Optional custom ONNX Runtime SessionOptions.
            trt_cache_dir: Optional TensorRT engine cache directory.
            trt_fp16: Enable FP16 when TensorRT caching is configured.
        """
        # Validate target ROI size, channel count, and floating-point dtype
        out_h, out_w = int(output_hw[0]), int(output_hw[1])
        if out_h <= 0 or out_w <= 0:
            raise ValueError(f"output_hw dimensions must be positive, got {output_hw}")
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")

        np_dtype = np.dtype(dtype)
        if np_dtype not in (np.dtype(np.float32), np.dtype(np.float16)):
            raise ValueError(f"Unsupported dtype {np_dtype}. Expected float32 or float16.")

        self._output_hw = (out_h, out_w)
        self._channels = int(channels)
        self._dtype = np_dtype
        self._sampling_ratio = int(sampling_ratio)
        self._spatial_scale = float(spatial_scale)
        self._mask_threshold = float(mask_threshold)
        self._providers = providers
        self._session_options = session_options
        self._trt_cache_dir = trt_cache_dir
        self._trt_fp16 = trt_fp16

        # Validate optional per-channel ROI mean and standard deviation
        self._mean_vals: tuple[float, ...] | None = None
        self._std_vals: tuple[float, ...] | None = None
        if mean is not None or std is not None:
            mean_vals = tuple(float(v) for v in (mean if mean is not None else (0.0,) * self._channels))
            std_vals = tuple(float(v) for v in (std if std is not None else (1.0,) * self._channels))
            if len(mean_vals) != self._channels or len(std_vals) != self._channels:
                raise ValueError(f"mean and std must match channels={self._channels}")
            if any(s <= 0 for s in std_vals):
                raise ValueError(f"std values must be positive, got {std_vals}")
            self._mean_vals = mean_vals
            self._std_vals = std_vals

        model_bytes, out_name = self._build_subgraph(with_masks=False)
        self._output_name = out_name
        super().__init__(
            model_bytes,
            providers=providers,
            session_options=session_options,
            trt_cache_dir=trt_cache_dir,
            trt_fp16=trt_fp16,
        )
        # Lazy runners for masked RoiAlign and single-frame GridSample variants
        self._mask_runner: IOBindingRunner | None = None
        self._mask_output_name: str = out_name
        self._gs_runner: IOBindingRunner | None = None
        self._gs_output_name: str = out_name
        self._gs_mask_runner: IOBindingRunner | None = None
        self._gs_mask_output_name: str = out_name

    def _build_gridsample_subgraph(self, *, with_masks: bool) -> tuple[bytes, str]:
        """Build a fast GridSample ROI subgraph for single-frame (N == 1, sampling_ratio == 1) inputs."""
        gb = GraphBuilder("roi_batcher_gs_masked" if with_masks else "roi_batcher_gs")
        image = gb.input("image_nchw", self._dtype, (1, self._channels, "H", "W"))
        rois = gb.input("rois", self._dtype, ("K", 4))
        inv_wh = gb.input("inv_wh", self._dtype, (1, 1, 1, 2))
        masks = gb.input("masks", self._dtype, ("K", 1, "Hm", "Wm")) if with_masks else None
        out = blocks.roi_grid_sample(
            gb,
            image,
            rois,
            inv_wh,
            self._output_hw,
            masks=masks,
            mask_threshold=self._mask_threshold,
            mean=self._mean_vals,
            std=self._std_vals,
        )
        return gb.build(out), out.name

    def _build_subgraph(self, *, with_masks: bool) -> tuple[bytes, str]:
        """Build the box-only or masked RoiAlign ONNX subgraph."""
        gb = GraphBuilder("roi_batcher_masked" if with_masks else "roi_batcher")
        image = gb.input("image_nchw", self._dtype, ("N", self._channels, "H", "W"))
        rois = gb.input("rois", self._dtype, ("K", 4))
        batch_indices = gb.input("batch_indices", np.int64, ("K",))
        masks = gb.input("masks", self._dtype, ("K", 1, "Hm", "Wm")) if with_masks else None
        mask_bidx = gb.input("mask_batch_indices", np.int64, ("K",)) if with_masks else None
        out = blocks.roi_align(
            gb,
            image,
            rois,
            batch_indices,
            self._output_hw,
            sampling_ratio=self._sampling_ratio,
            spatial_scale=self._spatial_scale,
            masks=masks,
            mask_batch_indices=mask_bidx,
            mask_threshold=self._mask_threshold,
            mean=self._mean_vals,
            std=self._std_vals,
        )
        return gb.build(out), out.name

    def run(
        self,
        image_nchw: DeviceTensor | np.ndarray,
        boxes_xyxy: DeviceTensor | np.ndarray,
        *,
        masks: DeviceTensor | np.ndarray | None = None,
        batch_indices: DeviceTensor | np.ndarray | None = None,
        sync: bool = False,
    ) -> DeviceTensor | None:
        """Crop and resize `K` boxes `(K, 4)` from `image_nchw`; returns None when `K == 0`.

        Args:
            image_nchw: Source image tensor of shape `(N, C, H, W)`.
            boxes_xyxy: Bounding boxes of shape `(K, 4)` in `[x1, y1, x2, y2]` order.
            masks: Optional per-ROI masks of shape `(K, Hm, Wm)` or `(K, 1, Hm, Wm)`.
                Pixels with aligned mask value `<= mask_threshold` are zeroed out.
            batch_indices: Optional `(K,)` int64 array mapping each box to its batch image in `[0, N - 1]`.
            sync: Whether to synchronize GPU outputs before returning.

        Returns:
            Cropped `(K, C, out_h, out_w)` `DeviceTensor` on device, or `None` when `K == 0`.
        """
        # Validate NCHW input image, (K, 4) boxes, and optional (K, 1, Hm, Wm) masks
        img_dt = as_device_tensor(image_nchw, memory_format="nchw")
        if img_dt.ndim != 4 or img_dt.shape[1] != self._channels:
            raise ValueError(f"Expected (N, {self._channels}, H, W) image tensor, got shape {img_dt.shape}")
        if img_dt.dtype != self._dtype:
            raise TypeError(f"Expected image dtype {self._dtype}, got {img_dt.dtype}")

        boxes_dt = as_device_tensor(boxes_xyxy)
        if boxes_dt.ndim != 2 or boxes_dt.shape[1] != 4:
            raise ValueError(f"Expected boxes_xyxy of shape (K, 4), got {boxes_dt.shape}")
        num_rois = boxes_dt.shape[0]

        mask_dt: DeviceTensor | None = None
        if masks is not None:
            mask_dt = as_device_tensor(masks)
            if mask_dt.ndim == 3:
                if mask_dt.shape[0] != num_rois:
                    raise ValueError(f"Expected {num_rois} masks matching boxes, got shape {mask_dt.shape}")
                mask_dt = mask_dt.view((num_rois, 1, mask_dt.shape[1], mask_dt.shape[2]), memory_format="nchw")
            elif mask_dt.ndim == 4:
                if mask_dt.shape[0] != num_rois or mask_dt.shape[1] != 1:
                    raise ValueError(f"Expected masks of shape ({num_rois}, 1, H, W), got {mask_dt.shape}")
            else:
                raise ValueError(f"Expected 3D (K, H, W) or 4D (K, 1, H, W) masks, got shape {mask_dt.shape}")

        # Short-circuit empty detections without invoking ONNX Runtime
        if num_rois == 0:
            return None

        if boxes_dt.dtype != self._dtype:
            if boxes_dt.is_cpu:
                boxes_dt = DeviceTensor.from_numpy(boxes_dt.numpy().astype(self._dtype, copy=False))
            else:
                raise TypeError(f"Expected boxes dtype {self._dtype}, got {boxes_dt.dtype}")

        # Single-frame bilinear ROI cropping uses GridSample instead of RoiAlign for faster CUDA execution
        if batch_indices is None and img_dt.shape[0] == 1 and self._sampling_ratio == 1:
            if mask_dt is not None and mask_dt.dtype != self._dtype:
                if mask_dt.is_cpu:
                    mask_dt = DeviceTensor.from_numpy(mask_dt.numpy().astype(self._dtype, copy=False))
                else:
                    raise TypeError(f"Expected masks dtype {self._dtype}, got {mask_dt.dtype}")

            inv_wh = np.array(
                [[[[2.0 * self._spatial_scale / float(img_dt.shape[3]), 2.0 * self._spatial_scale / float(img_dt.shape[2])]]]],
                dtype=self._dtype,
            )
            if mask_dt is None:
                if self._gs_runner is None:
                    gs_bytes, gs_out = self._build_gridsample_subgraph(with_masks=False)
                    self._gs_output_name = gs_out
                    self._gs_runner = IOBindingRunner.from_bytes(
                        model_bytes=gs_bytes,
                        providers=self._providers,
                        session_options=self._session_options,
                        trt_cache_dir=self._trt_cache_dir,
                        trt_fp16=self._trt_fp16,
                    )
                out = self._gs_runner.run(
                    {"image_nchw": img_dt, "rois": boxes_dt, "inv_wh": inv_wh},
                    sync=sync,
                )[self._gs_output_name]
                return out.view(out.shape, memory_format="nchw")

            if self._gs_mask_runner is None:
                gsm_bytes, gsm_out = self._build_gridsample_subgraph(with_masks=True)
                self._gs_mask_output_name = gsm_out
                self._gs_mask_runner = IOBindingRunner.from_bytes(
                    model_bytes=gsm_bytes,
                    providers=self._providers,
                    session_options=self._session_options,
                    trt_cache_dir=self._trt_cache_dir,
                    trt_fp16=self._trt_fp16,
                )
            out = self._gs_mask_runner.run(
                {"image_nchw": img_dt, "rois": boxes_dt, "inv_wh": inv_wh, "masks": mask_dt},
                sync=sync,
            )[self._gs_mask_output_name]
            return out.view(out.shape, memory_format="nchw")

        # Multi-frame or multi-sample path falls back to RoiAlign
        if batch_indices is None:
            bidx_dt = DeviceTensor.from_numpy(np.zeros((num_rois,), dtype=np.int64))
        else:
            bidx_dt = as_device_tensor(batch_indices)
            if bidx_dt.shape != (num_rois,):
                raise ValueError(f"Expected batch_indices of shape ({num_rois},), got {bidx_dt.shape}")
            if bidx_dt.dtype != np.dtype(np.int64):
                if bidx_dt.is_cpu:
                    bidx_dt = DeviceTensor.from_numpy(bidx_dt.numpy().astype(np.int64, copy=False))
                else:
                    raise TypeError(f"Expected batch_indices dtype int64, got {bidx_dt.dtype}")

        if mask_dt is None:
            out = self._runner.run(
                {"image_nchw": img_dt, "rois": boxes_dt, "batch_indices": bidx_dt},
                sync=sync,
            )[self._output_name]
            return out.view(out.shape, memory_format="nchw")

        if mask_dt.dtype != self._dtype:
            if mask_dt.is_cpu:
                mask_dt = DeviceTensor.from_numpy(mask_dt.numpy().astype(self._dtype, copy=False))
            else:
                raise TypeError(f"Expected masks dtype {self._dtype}, got {mask_dt.dtype}")

        if self._mask_runner is None:
            mask_bytes, mask_out_name = self._build_subgraph(with_masks=True)
            self._mask_output_name = mask_out_name
            self._mask_runner = IOBindingRunner.from_bytes(
                model_bytes=mask_bytes,
                providers=self._providers,
                session_options=self._session_options,
                trt_cache_dir=self._trt_cache_dir,
                trt_fp16=self._trt_fp16,
            )

        mask_bidx_dt = DeviceTensor.from_numpy(np.arange(num_rois, dtype=np.int64))
        out = self._mask_runner.run(
            {
                "image_nchw": img_dt,
                "rois": boxes_dt,
                "batch_indices": bidx_dt,
                "masks": mask_dt,
                "mask_batch_indices": mask_bidx_dt,
            },
            sync=sync,
        )[self._mask_output_name]
        return out.view(out.shape, memory_format="nchw")

    def close(self) -> None:
        """Release the primary and secondary `IOBindingRunner` instances."""
        super().close()
        if self._mask_runner is not None:
            self._mask_runner.close()
            self._mask_runner = None
        if self._gs_runner is not None:
            self._gs_runner.close()
            self._gs_runner = None
        if self._gs_mask_runner is not None:
            self._gs_mask_runner.close()
            self._gs_mask_runner = None


__all__ = [
    "RoiBatcher",
]

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from spatialhub.core.runtime import IOBindingRunner
from spatialhub.core.tensor import DeviceTensor, as_numpy
from spatialhub.structures import DepthMap
from spatialhub.utils import scale_intrinsics, validate_array

from .input_processor import InputProcessor
from .utils import (
    align_nested_depth_np,
    align_poses_umeyama,
    affine_inverse_np,
    normalize_extrinsics,
    process_mono_sky_estimation_np
)

logger = logging.getLogger(__name__)


def _squeeze_leading(val: DeviceTensor | np.ndarray) -> DeviceTensor | np.ndarray:
    """Drop a leading singleton batch dimension without copying DeviceTensor storage."""
    if isinstance(val, DeviceTensor):
        return val.squeeze_batch()
    return np.squeeze(val, axis=0)

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    # Any-view models
    "da3_small": {
        "files": ["da3_small.onnx"],
        "is_metric": False,
    },
    "da3_base": {
        "files": ["da3_base.onnx"],
        "is_metric": False,
    },
    "da3_large": {
        "files": ["da3_large.onnx"],
        "is_metric": False,
    },
    "da3_giant": {
        "files": ["da3_giant.onnx"],
        "is_metric": False,
    },
    # Monocular relative model
    "da3mono_large": {
        "files": ["da3mono_large.onnx"],
        "is_metric": False,
    },
    # Monocular metric model
    "da3metric_large": {
        "files": ["da3metric_large.onnx"],
        "is_metric": True,
    },
    # Nested combinations (any-view + metric_large)
    "da3nested_small_large": {
        "files": ["da3_small.onnx", "da3metric_large.onnx"],
        "is_metric": True,
    },
    "da3nested_base_large": {
        "files": ["da3_base.onnx", "da3metric_large.onnx"],
        "is_metric": True,
    },
    "da3nested_large_large": {
        "files": ["da3_large.onnx", "da3metric_large.onnx"],
        "is_metric": True,
    },
    "da3nested_giant_large": {
        "files": ["da3_giant.onnx", "da3metric_large.onnx"],
        "is_metric": True,
    },
}


class DepthAnything3Adapter:
    """Depth estimation and camera alignment pipeline using Depth Anything 3 (DA3).

    Supports monocular relative depth estimation, metric depth scaling, multi-view
    camera pose alignment using Umeyama Sim(3) transformations, and nested dual-model
    alignment (combining detail from high-res models with physical scale from metric models).
    """

    def __init__(
        self,
        model_name: str | Path | list[str | Path] = "da3_base",
        model_variant: str | None = None,
        providers: list[str | tuple[str, dict[str, Any]]] | str | None = None,
        align_to_input_ext_scale: bool = True,
        ransac_view_thresh: int = 10,
        process_res: int = 504,
        process_res_method: str = "upper_bound_resize",
    ) -> None:
        """Initialize Depth Anything 3 pipeline.

        Args:
            model_name:
                Name of the model preset, local ONNX file path, or list of file paths (for nested models).
                Supported presets:
                - Any-view foundation models ("da3_small", "da3_base", "da3_giant", "da3_large")
                - "da3mono_large":
                  Monocular model fine-tuned for high-detail relative depth estimation.
                - "da3metric_large":
                  Monocular model trained on metric depth with canonical focal length normalization (f_c = 300 px).
                  Physical depth in meters is obtained at inference by scaling predictions by camera focal length:
                  depth_metric = depth_raw * ((fx + fy) / (2 * 300)).
                - Nested Models ("da3nested_giant_large", etc.):
                  Nested architectures combining the respective any-view model with "da3metric_large".
                  The metric branch estimates physical scale, which is transferred to the any-view
                  reconstruction via least-squares scale fitting.
            model_variant:
                Depth interpretation mode ('relative' or 'metric'). If None, automatically determined
                ('metric' for nested presets and metric models, otherwise 'relative').
            providers:
                Execution providers. Accepts None, 'cpu', 'cuda', full provider names, or custom options list.
            align_to_input_ext_scale:
                If True, scales predicted depth to match original input camera extrinsics scale.
            ransac_view_thresh:
                Minimum view count threshold to trigger RANSAC filtering during Umeyama pose alignment.
            process_res:
                Target spatial resolution for image preprocessing. Must be a positive integer
                and a multiple of patch size 14 (default: 504).
            process_res_method:
                Spatial resizing and patch-alignment strategy. Supported options:
                - 'upper_bound_resize': Scales longest dimension to process_res, rounds dimensions to multiples of 14.
                - 'upper_bound_crop': Scales longest dimension to process_res, center-crops dimensions to multiples of 14.
                - 'lower_bound_resize': Scales shortest dimension to process_res, rounds dimensions to multiples of 14.
                - 'lower_bound_crop': Scales shortest dimension to process_res, center-crops dimensions to multiples of 14.

        Raises:
            TypeError:
                If model_name is not a string, Path, or list of strings/Paths.
            ValueError:
                If model_name is unknown, process_res is invalid, or model_variant is unsupported.
            RuntimeError:
                If model initialization fails.
        """
        if process_res <= 0 or process_res % 14 != 0:
            raise ValueError(
                f"process_res must be a positive multiple of 14, received process_res={process_res}."
            )

        if not isinstance(model_name, (str, Path, list, tuple)):
            raise TypeError(
                f"model_name must be a string preset, path, or list of paths, received {type(model_name).__name__}."
            )

        # Resolve model files and default metric status
        if isinstance(model_name, (list, tuple)):
            models_to_load = [str(item) for item in model_name]
            # Infer metric behavior if multiple sessions or any filename contains 'metric'
            is_metric = len(models_to_load) > 1 or any(
                "metric" in Path(p).stem.lower() for p in models_to_load
            )
        elif isinstance(model_name, Path) or (
            isinstance(model_name, str)
            and (
                model_name.lower().endswith(".onnx")
                or Path(model_name).exists()
                or "/" in model_name
                or "\\" in model_name
            )
        ):
            path_obj = Path(model_name)
            models_to_load = [str(path_obj)]
            stem = path_obj.stem.lower()
            if stem in MODEL_REGISTRY:
                is_metric = MODEL_REGISTRY[stem]["is_metric"]
            else:
                is_metric = "metric" in stem
        elif model_name in MODEL_REGISTRY:
            registry_entry = MODEL_REGISTRY[model_name]
            models_to_load = registry_entry["files"]
            is_metric = registry_entry["is_metric"]
        else:
            presets = ", ".join(sorted(MODEL_REGISTRY.keys()))
            raise ValueError(
                f"Unsupported model_name '{model_name}'. Supported presets: {presets}."
            )

        # Resolve model variant ('metric' or 'relative')
        if model_variant is not None:
            if model_variant not in ("relative", "metric"):
                raise ValueError(f"model_variant must be 'relative' or 'metric', got '{model_variant}'.")
            self.model_variant = model_variant
        else:
            self.model_variant = "metric" if is_metric else "relative"

        logger.info("Detected DA3 variant: %s", self.model_variant)

        self.runners: list[IOBindingRunner] = []

        # Resolve and load ONNX runner(s) using core runtime helper
        for filename in models_to_load:
            file_path = Path(filename)
            runner = IOBindingRunner.from_model(
                model_path=filename if file_path.exists() else None,
                repo_id="SpatialHub/depth-anything-3-onnx",
                filename=file_path.name,
                providers=providers,
            )
            self.runners.append(runner)

        # Preprocessing and Alignment Configs
        self.input_processor = InputProcessor()
        self.process_res = process_res
        self.process_res_method = process_res_method
        self.align_to_input_ext_scale = align_to_input_ext_scale
        self.ransac_view_thresh = ransac_view_thresh

    def estimate_depth(
        self,
        images: np.ndarray | DeviceTensor | str | Path | Sequence[np.ndarray | DeviceTensor | str | Path],
        extrinsics: list[np.ndarray] | None = None,
        intrinsics: list[np.ndarray] | None = None,
    ) -> DepthMap:
        """Estimate depth and camera parameters across one or more input images.

        Args:
            images:
                List of input images, single image (file paths, RGB NumPy arrays, or DeviceTensors).
            extrinsics:
                Optional ground truth camera extrinsics matrices of shape (N, 4, 4).
            intrinsics:
                Optional camera intrinsics matrices of shape (N, 3, 3).

        Returns:
            DepthMap:
                Structured depth dataclass containing depth maps, confidence maps,
                and aligned camera intrinsic/extrinsic parameters.
        """
        if not getattr(self, "runners", None):
            raise RuntimeError("Inference session has been closed or was not initialized.")

        if isinstance(images, (DeviceTensor, np.ndarray)):
            img_arr = as_numpy(images)
            validate_array("images", img_arr, ndim=(2, 3, 4))
            resolved_images: Any = img_arr
        elif isinstance(images, (str, Path)):
            resolved_images = images
        elif isinstance(images, (list, tuple)):
            resolved_images = [as_numpy(img) if isinstance(img, DeviceTensor) else img for img in images]
        else:
            raise TypeError(
                f"images must be a numpy.ndarray, DeviceTensor, str, Path, or sequence of images, "
                f"got {type(images).__name__}"
            )

        # Preprocess input images and camera parameters
        np_inputs = self._preprocess(images=resolved_images, extrinsics=extrinsics, intrinsics=intrinsics)

        # Run inference (single runner or dual-model nested runners)
        if len(self.runners) == 1:
            raw_output = self._run_inference(self.runners[0], np_inputs)
            depth, conf, sky, pred_ext, pred_int = self._extract_outputs(raw_output)

        else:
            raw_main = self._run_inference(self.runners[0], np_inputs)
            raw_metric = self._run_inference(self.runners[1], np_inputs)

            main_depth, main_conf, _, pred_ext, pred_int = self._extract_outputs(raw_main)
            metric_depth, _, metric_sky, _, _ = self._extract_outputs(raw_metric)

            nested_intrinsics = np_inputs.get("original_intrinsics") if np_inputs.get("original_intrinsics") is not None else pred_int
            
            # Dual-model nested alignment
            depth, scale = align_nested_depth_np(
                main_depth=as_numpy(main_depth),
                main_conf=as_numpy(main_conf),
                metric_depth=as_numpy(metric_depth),
                metric_sky=metric_sky,
                intrinsics=nested_intrinsics,
            )

            sky = metric_sky
            conf = main_conf

            if pred_ext is not None:
                pred_ext[:, :3, 3] *= scale

        # Postprocessing
        depth, conf, pred_ext, resolved_intrinsics = self._postprocess(
            depth=depth,
            conf=conf,
            sky=sky,
            pred_ext=pred_ext,
            pred_int=pred_int,
            np_inputs=np_inputs,
        )

        return DepthMap(
            depth=depth,
            confidence=conf,
            depth_type=self.model_variant,
            intrinsics=resolved_intrinsics,
            extrinsics=pred_ext,
        )

    def _postprocess(
        self,
        depth: DeviceTensor | np.ndarray,
        conf: DeviceTensor | np.ndarray | None,
        sky: np.ndarray | None,
        pred_ext: np.ndarray | None,
        pred_int: np.ndarray | None,
        np_inputs: dict[str, Any],
    ) -> tuple[DeviceTensor | np.ndarray, DeviceTensor | np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Apply sky suppression, trajectory alignment, and resolution restoration.

        Keeps depth and confidence on GPU as DeviceTensors when no pixel-level CPU
        postprocessing step is triggered.
        """
        original_intrinsics = np_inputs.get("original_intrinsics")
        if len(self.runners) == 1 and self.model_variant == "metric":
            metric_ixt = original_intrinsics if original_intrinsics is not None else pred_int
            depth = self._apply_metric_scaling(as_numpy(depth), metric_ixt)

        # Only materialize depth/conf to CPU for sky estimation when sky pixels exist
        if sky is not None and np.sum(sky < 0.3) > 10 and np.sum(sky >= 0.3) > 10:
            depth, conf = process_mono_sky_estimation_np(as_numpy(depth), as_numpy(conf), sky)

        # Umeyama Camera Trajectory Alignment
        orig_extrinsics = np_inputs.get("original_extrinsics")
        depth, pred_ext = self._align_prediction_extrinsics(
            depth=depth,
            pred_extrinsics=pred_ext,
            original_extrinsics=orig_extrinsics,
        )

        # Restore original input image resolution
        orig_sizes = np_inputs.get("orig_sizes")

        if orig_sizes is not None and len(orig_sizes) == len(depth):
            if len(set(orig_sizes)) == 1:
                target_h, target_w = orig_sizes[0]
                curr_h, curr_w = depth.shape[1], depth.shape[2]
                if (curr_h, curr_w) != (target_h, target_w):
                    depth = np.stack(
                        [cv2.resize(d, (target_w, target_h), interpolation=cv2.INTER_LINEAR) for d in as_numpy(depth)],
                        axis=0,
                    )
                    if conf is not None:
                        conf = np.stack(
                            [cv2.resize(c, (target_w, target_h), interpolation=cv2.INTER_LINEAR) for c in as_numpy(conf)],
                            axis=0,
                        )
                    if pred_int is not None and original_intrinsics is None:
                        pred_int = scale_intrinsics(
                            pred_int,
                            orig_size=(curr_w, curr_h),
                            new_size=(target_w, target_h),
                        )
            else:
                logger.warning("Varying input image resolutions detected in batch; skipping uniform resize.")

        resolved_intrinsics = original_intrinsics if original_intrinsics is not None else pred_int
        return depth, conf, pred_ext, resolved_intrinsics

    def _preprocess(
        self,
        images: list[np.ndarray | str] | np.ndarray | str,
        extrinsics: np.ndarray | None = None,
        intrinsics: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Preprocess inputs for model execution."""
        if isinstance(images, (str, Path)) or (isinstance(images, np.ndarray) and images.ndim == 3):
            image_list = [images]
        elif isinstance(images, list):
            image_list = images
        else:
            image_list = list(images)

        original_extrinsics = np.asarray(extrinsics, dtype=np.float32) if extrinsics is not None else None
        if original_extrinsics is not None and original_extrinsics.ndim == 2:
            original_extrinsics = original_extrinsics[np.newaxis, ...]

        original_intrinsics = np.asarray(intrinsics, dtype=np.float32) if intrinsics is not None else None
        if original_intrinsics is not None and original_intrinsics.ndim == 2:
            original_intrinsics = original_intrinsics[np.newaxis, ...]

        imgs_cpu, proc_extrinsics, proc_intrinsics, orig_sizes = self.input_processor(
            image_list,
            original_extrinsics.copy() if original_extrinsics is not None else None,
            original_intrinsics.copy() if original_intrinsics is not None else None,
            process_res=self.process_res,
            process_res_method=self.process_res_method,
            sequential=True,
        )

        imgs = np.expand_dims(imgs_cpu, axis=0).astype(np.float32)
        ex_t = np.expand_dims(proc_extrinsics, axis=0).astype(np.float32) if proc_extrinsics is not None else None
        in_t = np.expand_dims(proc_intrinsics, axis=0).astype(np.float32) if proc_intrinsics is not None else None

        ex_t_norm = normalize_extrinsics(ex_t.copy() if ex_t is not None else None)

        b, n = imgs.shape[0], imgs.shape[1]

        if ex_t_norm is None:
            ex_t_norm = np.full((b, n, 4, 4), -1.0, dtype=np.float32)

        if in_t is None:
            in_t = np.full((b, n, 3, 3), -1.0, dtype=np.float32)

        return {
            "imgs": imgs,
            "ex_t_norm": ex_t_norm,
            "in_t": in_t,
            "imgs_cpu": imgs_cpu,
            "original_extrinsics": proc_extrinsics,
            "original_intrinsics": original_intrinsics,
            "orig_sizes": orig_sizes,
        }

    def _run_inference(
        self,
        runner: IOBindingRunner,
        np_inputs: dict[str, np.ndarray],
    ) -> dict[str, DeviceTensor]:
        """Run inference pass on preprocessed arrays via IOBindingRunner."""
        return runner.run(
            {
                "image": DeviceTensor.from_numpy(np_inputs["imgs"], memory_format="nchw"),
                "extrinsics_in": DeviceTensor.from_numpy(np_inputs["ex_t_norm"]),
                "intrinsics_in": DeviceTensor.from_numpy(np_inputs["in_t"]),
            }
        )

    def _extract_outputs(
        self,
        raw_output: dict[str, DeviceTensor | np.ndarray],
    ) -> tuple[
        DeviceTensor | np.ndarray,
        DeviceTensor | np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        """Extract and reshape raw model outputs without forcing CPU copies on depth/confidence."""
        depth = _squeeze_leading(raw_output["depth"])
        conf_raw = raw_output.get("depth_conf")
        if conf_raw is not None and conf_raw.size > 0:
            conf = _squeeze_leading(conf_raw)
            if conf.ndim > depth.ndim:
                conf = conf.view((conf.shape[0], *conf.shape[2:])) if isinstance(conf, DeviceTensor) else np.squeeze(conf, axis=1)
        else:
            conf = None

        sky = as_numpy(raw_output.get("sky"))
        if sky is not None and sky.size > 0:
            sky = np.squeeze(sky, axis=0)
            if sky.ndim > depth.ndim:
                sky = np.squeeze(sky, axis=1)
        else:
            sky = None

        extrinsics = as_numpy(raw_output.get("extrinsics_out"))
        if extrinsics is not None and extrinsics.size > 0 and extrinsics.flat[0] != -1.0:
            extrinsics = np.squeeze(extrinsics, axis=0)
            if extrinsics.shape[-2:] == (3, 4):
                h_ext = np.zeros((*extrinsics.shape[:-2], 4, 4), dtype=extrinsics.dtype)
                h_ext[..., :3, :4] = extrinsics
                h_ext[..., 3, 3] = 1.0
                extrinsics = h_ext
        else:
            extrinsics = None

        intrinsics = as_numpy(raw_output.get("intrinsics_out"))
        if intrinsics is not None and intrinsics.size > 0 and intrinsics.flat[0] != -1.0:
            intrinsics = np.squeeze(intrinsics, axis=0)
        else:
            intrinsics = None

        return depth, conf, sky, extrinsics, intrinsics

    def _align_prediction_extrinsics(
        self,
        depth: DeviceTensor | np.ndarray,
        pred_extrinsics: np.ndarray | None,
        original_extrinsics: np.ndarray | None,
    ) -> tuple[DeviceTensor | np.ndarray, np.ndarray | None]:
        """Align predicted camera trajectory to original extrinsics via Umeyama algorithm."""
        if original_extrinsics is None or pred_extrinsics is None:
            return depth, pred_extrinsics

        n_views = len(original_extrinsics)

        if n_views == 1:
            # Adopt the input world pose directly
            if self.align_to_input_ext_scale:
                pred_extrinsics = original_extrinsics
            return depth, pred_extrinsics

        if n_views == 2:
            # Compute scale directly from true 3D camera centers
            c2w_gt = affine_inverse_np(original_extrinsics)
            c2w_pred = affine_inverse_np(pred_extrinsics)
            t_gt_dist = float(np.linalg.norm(c2w_gt[1, :3, 3] - c2w_gt[0, :3, 3]))
            t_pred_dist = float(np.linalg.norm(c2w_pred[1, :3, 3] - c2w_pred[0, :3, 3]))

            if self.align_to_input_ext_scale:
                pred_extrinsics = original_extrinsics
                if t_gt_dist > 1e-4 and t_pred_dist > 1e-4:
                    scale = t_pred_dist / t_gt_dist
                    if abs(scale) > 1e-6:
                        depth = as_numpy(depth) / np.float32(scale)
            return depth, pred_extrinsics

        # Full Umeyama Sim(3) / RANSAC trajectory fitting (n_views>=3)
        try:
            _, _, scale, aligned_extrinsics = align_poses_umeyama(
                pred_extrinsics,
                original_extrinsics,
                ransac=n_views >= self.ransac_view_thresh,
                return_aligned=True,
                random_state=42,
            )
        except Exception as err:
            logger.warning("Umeyama trajectory alignment skipped: %s", err)
            return depth, pred_extrinsics

        if self.align_to_input_ext_scale:
            pred_extrinsics = original_extrinsics
            if scale is not None and abs(scale) > 1e-6:
                depth = as_numpy(depth) / np.float32(scale)
        else:
            pred_extrinsics = aligned_extrinsics

        return depth, pred_extrinsics

    def _apply_metric_scaling(self, depth: np.ndarray, intrinsics: np.ndarray | None) -> np.ndarray:
        """Apply metric focal scaling to depth map."""
        if self.model_variant != "metric":
            return depth

        if intrinsics is None or intrinsics.shape[-2:] != (3, 3):
            logger.warning("Intrinsics missing or invalid. Metric scaling requires (N,3,3) intrinsics. Returning unscaled depth.")
            return depth

        fx = intrinsics[..., 0, 0]
        fy = intrinsics[..., 1, 1]
        focal = ((fx + fy) / 2.0).reshape(-1, 1, 1)

        return (focal * depth / np.float32(300.0)).astype(np.float32)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Release underlying runtime inference runner(s) and memory resources."""
        if getattr(self, "runners", None) is not None:
            for runner in self.runners:
                runner.clear_binding()
            self.runners.clear()


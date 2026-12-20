"""Single-query Visual Place Recognition, 6-DoF Verification, and Point-Cloud Fusion.

Demonstrates how `spatialhub.core` (`ImagePreprocessor`, `IOBindingRunner`,
`L2Normalizer`, `CosineSimilarity`, `TopK`, `Transform2D`, `DepthUnprojector`),
`spatialhub.structures` (`FeatureEmbedding`, `KeypointMatches`, `DepthMap`,
`CameraIntrinsics`, `RigidTransform3D`), and `spatialhub.utils` connect two ONNX
models with GPU-resident intermediate tensors and calibrated RGB-D alignment.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import trimesh

from spatialhub.core import (
    CosineSimilarity,
    DepthUnprojector,
    DeviceTensor,
    IOBindingRunner,
    ImagePreprocessor,
    L2Normalizer,
    TensorPool,
    TopK,
)
from spatialhub.structures import (
    CameraIntrinsics,
    DepthMap,
    FeatureEmbedding,
    KeypointMatches,
    RigidTransform3D,
)
from spatialhub.utils import (
    invert_transform,
    load_image,
    project_points_to_image,
    save_image,
    scale_depth,
    solve_pnp_ransac,
    to_color,
    transform_points,
    unproject_depth_map,
    unproject_points,
)
from spatialhub.utils.constants import IMAGENET_MEAN, IMAGENET_STD

ort.set_default_logger_severity(3)
logger = logging.getLogger(__name__)

DEFAULT_QUERY = Path("data/7scenes/office/seq-06/frame-000000.color.png")
OUTPUT_DIR = Path("examples/output/vpr_7scenes_office")
MIN_INLIERS = 30
MIN_INLIER_RATIO = 0.35
MIN_SPREAD_PX = 25.0
PNP_THRESH_PX = 4.0
Z_MIN_M = 0.2
Z_MAX_M = 5.0


@dataclass(frozen=True)
class CameraCalibration:
    """Calibrated RGB/depth intrinsics and extrinsics from 7-Scenes `calibration.txt`."""

    rgb_intrinsics: CameraIntrinsics
    depth_intrinsics: CameraIntrinsics
    depth_to_rgb: RigidTransform3D
    rgb_to_depth: RigidTransform3D


@dataclass(frozen=True)
class FrameRecord:
    """Metadata for a single calibrated RGB-D frame."""

    seq_name: str
    rgb_path: Path
    depth_path: Path
    world_from_rgb: np.ndarray | None


@dataclass(frozen=True)
class CandidateResult:
    """Verification result pairing retrieved frame metadata with SpatialHub structures."""

    rank: int
    similarity: float
    frame: FrameRecord
    matches: KeypointMatches
    inlier_mask: np.ndarray
    transform: RigidTransform3D | None


def load_calibration(calibration_path: Path) -> CameraCalibration:
    """Parse `[K_rgb]`, `[K_depth]`, `[T_depth_to_rgb]`, and `[T_rgb_to_depth]` sections."""
    if not calibration_path.exists():
        raise FileNotFoundError(f"Calibration file not found: {calibration_path}")

    sections: dict[str, list[list[float]]] = {}
    active_section: str | None = None
    for line in calibration_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            active_section = stripped[1:-1].strip()
            sections[active_section] = []
        elif active_section is not None:
            sections[active_section].append([float(value) for value in stripped.split()])

    rgb_intrinsics = CameraIntrinsics(np.array(sections["K_rgb"], dtype=np.float32))
    depth_intrinsics = CameraIntrinsics(np.array(sections["K_depth"], dtype=np.float32))
    depth_to_rgb = RigidTransform3D(np.array(sections["T_depth_to_rgb"], dtype=np.float32))
    rgb_to_depth = RigidTransform3D(np.array(sections["T_rgb_to_depth"], dtype=np.float32))
    return CameraCalibration(
        rgb_intrinsics=rgb_intrinsics,
        depth_intrinsics=depth_intrinsics,
        depth_to_rgb=depth_to_rgb,
        rgb_to_depth=rgb_to_depth,
    )


def _read_rgb_pose(pose_path: Path, calibration: CameraCalibration) -> np.ndarray | None:
    """Load `*.pose.txt` (`T_world_depth`) and convert it into the RGB camera frame."""
    if not pose_path.exists():
        return None
    world_from_depth = np.loadtxt(pose_path, dtype=np.float32)
    # 7-Scenes writes NaN/inf when camera tracking fails
    if world_from_depth.shape != (4, 4) or not np.all(np.isfinite(world_from_depth)):
        return None
    return (world_from_depth @ calibration.rgb_to_depth.matrix[0]).astype(np.float32)


def load_query_record(rgb_path: Path, calibration: CameraCalibration) -> FrameRecord:
    """Build a calibrated `FrameRecord` for a single 7-Scenes query image."""
    stem = rgb_path.name.removesuffix(".color.png")
    depth_path = rgb_path.parent / f"{stem}.depth.png"
    pose_path = rgb_path.parent / f"{stem}.pose.txt"
    if not rgb_path.exists():
        raise FileNotFoundError(f"Query image not found: {rgb_path}")
    if not depth_path.exists():
        raise FileNotFoundError(f"Matching depth map not found: {depth_path}")
    return FrameRecord(rgb_path.parent.name, rgb_path, depth_path, _read_rgb_pose(pose_path, calibration))


def load_split_records(
    dataset_dir: Path,
    split_file: str,
    stride: int,
    calibration: CameraCalibration,
) -> list[FrameRecord]:
    """Load sampled database RGB-D frames and valid RGB-frame extrinsics from a 7-Scenes split."""
    split_path = dataset_dir / split_file
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    records: list[FrameRecord] = []
    for line in split_path.read_text(encoding="utf-8").splitlines():
        token = line.strip()
        if not token:
            continue
        seq_number = int(token.removeprefix("sequence"))
        seq_dir = dataset_dir / f"seq-{seq_number:02d}"
        if not seq_dir.is_dir():
            continue

        for rgb_path in sorted(seq_dir.glob("*.color.png"))[:: max(1, int(stride))]:
            stem = rgb_path.name.removesuffix(".color.png")
            depth_path = seq_dir / f"{stem}.depth.png"
            pose_path = seq_dir / f"{stem}.pose.txt"
            if not depth_path.exists():
                continue
            world_from_rgb = _read_rgb_pose(pose_path, calibration)
            if world_from_rgb is None:
                continue
            records.append(FrameRecord(seq_dir.name, rgb_path, depth_path, world_from_rgb))

    if not records:
        raise FileNotFoundError(f"No valid frames found for {split_file} in {dataset_dir}")
    return records


def load_aligned_depth(depth_path: Path, calibration: CameraCalibration) -> DepthMap:
    """Load a 16-bit 7-Scenes depth map and warp it into the calibrated RGB pixel grid."""
    depth_mm = load_image(depth_path, color_mode=None)
    depth_m = scale_depth(depth_mm, depth_unit=1.0 / 1000.0)
    depth_m[(depth_mm == 0) | (depth_mm >= 65535)] = 0.0

    height, width = depth_m.shape
    points_depth = unproject_depth_map(
        depth_m,
        calibration.depth_intrinsics.matrix[0],
        z_min=Z_MIN_M,
        z_max=Z_MAX_M,
    )
    valid_mask = points_depth[..., 2] > 0.0
    if not np.any(valid_mask):
        return DepthMap(depth=np.zeros((height, width), dtype=np.float32), depth_type="metric")

    points_rgb = transform_points(points_depth[valid_mask], calibration.depth_to_rgb.matrix[0])
    pixels_rgb, front_mask = project_points_to_image(points_rgb, calibration.rgb_intrinsics.matrix[0])

    u = np.round(pixels_rgb[:, 0]).astype(np.int32)
    v = np.round(pixels_rgb[:, 1]).astype(np.int32)
    in_bounds = front_mask & (u >= 0) & (u < width) & (v >= 0) & (v < height)

    u_valid = u[in_bounds]
    v_valid = v[in_bounds]
    z_valid = points_rgb[in_bounds, 2]

    # Write farthest-to-nearest so closer surfaces overwrite occluded background points
    aligned_depth = np.zeros((height, width), dtype=np.float32)
    depth_order = np.argsort(z_valid)[::-1]
    aligned_depth[v_valid[depth_order], u_valid[depth_order]] = z_valid[depth_order]
    return DepthMap(
        depth=aligned_depth,
        depth_type="metric",
        intrinsics=calibration.rgb_intrinsics,
    )


def encode_database(
    records: list[FrameRecord],
    descriptor_model: IOBindingRunner,
    preprocessor: ImagePreprocessor,
    normalizer: L2Normalizer,
    batch_size: int = 16,
) -> FeatureEmbedding:
    """Extract L2-normalized descriptors directly into a pre-allocated GPU `TensorPool` bank."""

    # Determine the model's input/output shapes and compute a static batch size if available
    input_spec = descriptor_model.input()
    output_spec = descriptor_model.output()
    static_batch = input_spec.shape[0] if isinstance(input_spec.shape[0], int) else None
    step = static_batch if static_batch is not None else max(1, int(batch_size))
    embed_dim = int(output_spec.shape[-1])
    total_frames = len(records)

    # Pre-allocate a GPU tensor pool for the entire database embedding bank, rounded up to the nearest multiple of `step` if using a static batch size
    capacity = ((total_frames + step - 1) // step) * step if static_batch is not None else total_frames
    with TensorPool(
        max_batch=capacity,
        sample_shape=(embed_dim,),
        dtype=np.float32,
        device=descriptor_model.device,
        device_id=descriptor_model.device_id,
        memory_format="generic",
    ) as bank_pool:

        # Acquire a contiguous slice of the tensor pool for the database embedding bank and ensure it is valid
        bank_buffer = bank_pool.acquire(capacity)
        assert bank_buffer is not None

        for start in range(0, total_frames, step):

            # Load a batch of RGB images
            batch_records = records[start : start + step]
            actual_count = len(batch_records)
            images = [load_image(record.rgb_path, color_mode="RGB") for record in batch_records]
            if static_batch is not None and actual_count < static_batch:
                images.extend([images[-1]] * (static_batch - actual_count))
            write_count = static_batch if static_batch is not None else actual_count

            # Preprocess the batch of images on GPU, run the descriptor model, and L2-normalize the resulting descriptors into the database embedding bank
            batch_tensor = preprocessor.run(np.stack(images, axis=0), sync=False)
            descriptors = descriptor_model.run({input_spec.name: batch_tensor}, sync=False)[output_spec.name]
            normalizer.run(descriptors, out=bank_buffer[start : start + write_count], sync=False)

        # Slice retains its own OrtValue reference after the pool releases its backing handle
        return FeatureEmbedding(features=bank_buffer[:total_frames], embedding_type="global", l2_normalized=True)


def match_pair(
    matcher_model: IOBindingRunner,
    preprocessor: ImagePreprocessor,
    database_image: np.ndarray,
    query_image: np.ndarray,
) -> KeypointMatches:
    """Batch-preprocess two grayscale images on GPU, run the matcher, and wrap as `KeypointMatches`."""
    database_gray = to_color(database_image, "GRAY")[..., None]
    query_gray = to_color(query_image, "GRAY")[..., None]
    height, width = database_gray.shape[:2]

    # Batch both frames so ImagePreprocessor returns distinct slices of one GPU buffer
    pair_batch = preprocessor.run(np.stack([database_gray, query_gray], axis=0), sync=False)
    database_tensor, query_tensor = pair_batch[0:1], pair_batch[1:2]

    # Run the matcher model with GPU-resident tensors and retrieve keypoints and confidence scores
    input_names = matcher_model.input_names
    outputs = matcher_model.run(
        {input_names[0]: database_tensor, input_names[1]: query_tensor},
        output_device="cpu",
        sync=True,
    )
    keypoints_a = outputs["mkpts0_f"].numpy().astype(np.float32)
    keypoints_b = outputs["mkpts1_f"].numpy().astype(np.float32)
    confidence = outputs["mconf"].numpy().astype(np.float32)

    if len(confidence) == 0:
        return KeypointMatches(
            keypoints_a=np.empty((0, 2), dtype=np.float32),
            keypoints_b=np.empty((0, 2), dtype=np.float32),
            confidence=np.empty((0,), dtype=np.float32),
        )

    # Transform keypoints back to the original image coordinate space and filter out-of-bounds matches
    frame_transform = preprocessor.transform_for((height, width))
    keypoints_a = frame_transform.to_source_points(keypoints_a)
    keypoints_b = frame_transform.to_source_points(keypoints_b)

    in_bounds = (
        (keypoints_a[:, 0] >= 0) & (keypoints_a[:, 0] < width)
        & (keypoints_a[:, 1] >= 0) & (keypoints_a[:, 1] < height)
        & (keypoints_b[:, 0] >= 0) & (keypoints_b[:, 0] < width)
        & (keypoints_b[:, 1] >= 0) & (keypoints_b[:, 1] < height)
    )
    return KeypointMatches(
        keypoints_a=keypoints_a[in_bounds],
        keypoints_b=keypoints_b[in_bounds],
        confidence=confidence[in_bounds],
    )


def compute_pose_errors(estimated: np.ndarray, ground_truth: np.ndarray) -> tuple[float, float]:
    """Return geodesic rotation error (deg) and translation error (m)."""
    rotation_delta = estimated[:3, :3].T @ ground_truth[:3, :3]
    cos_angle = float(np.clip((np.trace(rotation_delta) - 1.0) * 0.5, -1.0, 1.0))
    rotation_error_deg = math.degrees(math.acos(cos_angle))
    translation_error_m = float(np.linalg.norm(estimated[:3, 3] - ground_truth[:3, 3]))
    return rotation_error_deg, translation_error_m


def verify_pair_pnp(
    matches: KeypointMatches,
    database_depth: DepthMap,
    intrinsics: CameraIntrinsics,
) -> tuple[RigidTransform3D | None, np.ndarray]:
    """Lift database keypoints to 3D and verify 6-DoF relative extrinsics with PnP RANSAC."""

    # Sample depth values at database keypoints and filter out invalid points
    match_count = len(matches)
    empty_mask = np.zeros(match_count, dtype=bool)
    if match_count < MIN_INLIERS:
        return None, empty_mask

    camera_matrix = intrinsics.matrix[0]
    depth_map = database_depth.depth[0]
    height, width = depth_map.shape
    u = np.clip(np.round(matches.keypoints_a[:, 0]).astype(int), 0, width - 1)
    v = np.clip(np.round(matches.keypoints_a[:, 1]).astype(int), 0, height - 1)
    sampled_depth = depth_map[v, u]
    valid_depth = np.isfinite(sampled_depth) & (sampled_depth >= Z_MIN_M) & (sampled_depth <= Z_MAX_M)
    if int(np.count_nonzero(valid_depth)) < MIN_INLIERS:
        return None, empty_mask

    # Unproject valid database keypoints into 3D and solve PnP RANSAC for relative transform
    points_3d = unproject_points(matches.keypoints_a[valid_depth], sampled_depth[valid_depth], camera_matrix)
    relative_transform, valid_inliers = solve_pnp_ransac(
        points_3d=points_3d,
        points_2d=matches.keypoints_b[valid_depth],
        intrinsics=camera_matrix,
        reprojection_error_px=PNP_THRESH_PX,
        refine_lm=True,
    )

    # Build a boolean mask of inliers for the original match set and compute inlier ratio and spread
    inlier_mask = np.zeros(match_count, dtype=bool)
    inlier_mask[valid_depth] = valid_inliers
    inlier_count = int(np.count_nonzero(inlier_mask))
    inlier_ratio = inlier_count / float(match_count)

    spread_px = 0.0
    if inlier_count >= 4:
        database_spread = float(np.mean(np.std(matches.keypoints_a[inlier_mask], axis=0)))
        query_spread = float(np.mean(np.std(matches.keypoints_b[inlier_mask], axis=0)))
        spread_px = min(database_spread, query_spread)

    accepted = (
        inlier_count >= MIN_INLIERS
        and inlier_ratio >= MIN_INLIER_RATIO
        and spread_px >= MIN_SPREAD_PX
    )
    return (RigidTransform3D(relative_transform) if accepted else None), inlier_mask


def _pose_error(candidate: CandidateResult, query_frame: FrameRecord) -> tuple[float, float] | None:
    """Return `(rotation_deg, translation_m)` relative to `query_frame` ground truth, if available."""
    if (
        candidate.transform is None
        or query_frame.world_from_rgb is None
        or candidate.frame.world_from_rgb is None
    ):
        return None
    gt_relative = invert_transform(query_frame.world_from_rgb) @ candidate.frame.world_from_rgb
    return compute_pose_errors(candidate.transform.matrix[0], gt_relative)


def render_topk_strip(
    query_image: np.ndarray,
    query_frame: FrameRecord,
    results: list[CandidateResult],
    winner: CandidateResult | None,
    *,
    tile_width: int = 384,
    tile_height: int = 288,
) -> np.ndarray:
    """Render a widescreen `[Query -> #1 | #2 | #3]` strip labeled with SpatialHub stages."""
    padding = 18
    arrow_width = 48
    header_height = 68
    caption_height = 56
    border = 4
    background = (15, 20, 28)

    total_width = padding + tile_width + arrow_width + len(results) * tile_width + (len(results) - 1) * padding + padding
    total_height = header_height + tile_height + caption_height + padding
    canvas = np.full((total_height, total_width, 3), background, dtype=np.uint8)

    cv2.putText(
        canvas,
        "SpatialHub  |  GPU Retrieval + 6-DoF Geometric Verification",
        (padding, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (226, 232, 240),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "ImagePreprocessor + L2Normalizer  ->  CosineSimilarity + TopK  ->  KeypointMatches + solve_pnp_ransac",
        (padding, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )

    top_y = header_height
    query_x = padding
    query_tile = cv2.resize(query_image, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
    cv2.rectangle(
        canvas,
        (query_x - border, top_y - border),
        (query_x + tile_width + border, top_y + tile_height + border),
        (99, 102, 241),
        border,
    )
    canvas[top_y : top_y + tile_height, query_x : query_x + tile_width] = query_tile
    cv2.putText(canvas, f"QUERY ({query_frame.seq_name})", (query_x, top_y + tile_height + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (199, 210, 254), 1, cv2.LINE_AA)
    cv2.putText(canvas, query_frame.rgb_path.name, (query_x, top_y + tile_height + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (148, 163, 184), 1, cv2.LINE_AA)

    arrow_x = query_x + tile_width + 10
    arrow_y = top_y + tile_height // 2
    cv2.arrowedLine(canvas, (arrow_x, arrow_y), (arrow_x + arrow_width - 20, arrow_y), (148, 163, 184), 2, cv2.LINE_AA, tipLength=0.35)

    card_x = query_x + tile_width + arrow_width
    for candidate in results:
        database_frame = candidate.frame
        if winner is not None and candidate.rank == winner.rank:
            accent, badge = (34, 197, 94), "SELECTED"
        elif candidate.transform is not None:
            accent, badge = (56, 189, 248), "VERIFIED"
        else:
            accent, badge = (239, 68, 68), "REJECTED"

        candidate_image = load_image(database_frame.rgb_path, color_mode="RGB")
        candidate_tile = cv2.resize(candidate_image, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
        cv2.rectangle(
            canvas,
            (card_x - border, top_y - border),
            (card_x + tile_width + border, top_y + tile_height + border),
            accent,
            border,
        )
        canvas[top_y : top_y + tile_height, card_x : card_x + tile_width] = candidate_tile

        cv2.rectangle(canvas, (card_x + 8, top_y + 8), (card_x + 112, top_y + 34), accent, -1)
        cv2.putText(canvas, badge, (card_x + 18, top_y + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (10, 14, 20), 2, cv2.LINE_AA)

        inlier_count = len(candidate.matches[candidate.inlier_mask])
        total_matches = len(candidate.matches)
        inlier_ratio = inlier_count / float(max(total_matches, 1))
        summary_line = f"#{candidate.rank}  sim {candidate.similarity:.2f}  |  {inlier_ratio:.0%} inliers"
        pose_error = _pose_error(candidate, query_frame)
        if pose_error is not None:
            rot_deg, trans_m = pose_error
            detail_line = f"{database_frame.seq_name}  |  {rot_deg:.1f} deg, {trans_m * 100:.1f} cm"
        else:
            detail_line = f"{database_frame.seq_name}  |  {inlier_count}/{total_matches} matches"
        cv2.putText(canvas, summary_line, (card_x, top_y + tile_height + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (226, 232, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, detail_line, (card_x, top_y + tile_height + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (148, 163, 184), 1, cv2.LINE_AA)
        card_x += tile_width + padding

    return canvas


def render_verification_canvas(
    query_image: np.ndarray,
    query_frame: FrameRecord,
    rejected: CandidateResult,
    winner: CandidateResult,
    *,
    canvas_width: int = 1280,
    max_lines: int = 140,
) -> np.ndarray:
    """Render 2-row correspondence comparison: rejected candidate (top) vs. verified winner (bottom)."""
    half_width = canvas_width // 2
    row_height = int(half_width * (query_image.shape[0] / query_image.shape[1]))
    banner_height, divider_height = 38, 10

    def _build_row(candidate: CandidateResult, label: str, text_color: tuple[int, int, int]) -> np.ndarray:
        database_image = load_image(candidate.frame.rgb_path, color_mode="RGB")
        left = cv2.resize(query_image, (half_width, row_height), interpolation=cv2.INTER_AREA)
        right = cv2.resize(database_image, (half_width, row_height), interpolation=cv2.INTER_AREA)
        row = np.hstack([left, right])
        scale_x = half_width / float(query_image.shape[1])
        scale_y = row_height / float(query_image.shape[0])
        match_count = len(candidate.matches)
        step = max(1, match_count // max_lines) if match_count > 0 else 1
        for i in range(0, match_count, step):
            point_query = (
                int(round(candidate.matches.keypoints_b[i, 0] * scale_x)),
                int(round(candidate.matches.keypoints_b[i, 1] * scale_y)),
            )
            point_database = (
                int(round(candidate.matches.keypoints_a[i, 0] * scale_x)) + half_width,
                int(round(candidate.matches.keypoints_a[i, 1] * scale_y)),
            )
            color = (34, 197, 94) if candidate.inlier_mask[i] else (239, 68, 68)
            cv2.circle(row, point_query, 2, color, -1, cv2.LINE_AA)
            cv2.circle(row, point_database, 2, color, -1, cv2.LINE_AA)
            cv2.line(row, point_query, point_database, color, 1, cv2.LINE_AA)
        banner = np.full((banner_height, canvas_width, 3), 15, dtype=np.uint8)
        cv2.putText(banner, label, (16, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.54, text_color, 1, cv2.LINE_AA)
        return np.vstack([banner, row])

    rejected_inliers = len(rejected.matches[rejected.inlier_mask])
    rejected_total = len(rejected.matches)
    winner_inliers = len(winner.matches[winner.inlier_mask])
    winner_total = len(winner.matches)
    pose_error = _pose_error(winner, query_frame)
    error_text = f"  |  error: {pose_error[0]:.1f} deg, {pose_error[1] * 100:.1f} cm" if pose_error is not None else ""
    rejected_label = (
        f"REJECTED  #{rejected.rank}  |  sim {rejected.similarity:.2f}  |  "
        f"{rejected_inliers}/{rejected_total} inliers ({rejected_inliers / float(max(rejected_total, 1)):.0%})  "
        "[green: inliers, red: outliers]"
    )
    winner_label = (
        f"SELECTED  #{winner.rank}  |  sim {winner.similarity:.2f}  |  "
        f"{winner_inliers}/{winner_total} inliers ({winner_inliers / float(max(winner_total, 1)):.0%}){error_text}"
    )
    divider = np.full((divider_height, canvas_width, 3), 30, dtype=np.uint8)
    return np.vstack([_build_row(rejected, rejected_label, (248, 113, 113)), divider, _build_row(winner, winner_label, (74, 222, 128))])


def export_fused_ply(
    output_path: Path,
    database_image: np.ndarray,
    database_depth: DepthMap,
    query_image: np.ndarray,
    query_depth: DepthMap,
    query_from_database: RigidTransform3D,
    intrinsics: CameraIntrinsics,
    providers: str,
) -> int:
    """Unproject both RGB-aligned depth maps on GPU, align, and save a fused `.ply`."""

    # Unproject both depth maps into 3D point clouds on GPU and convert to NumPy arrays
    height, width = database_depth.depth.shape[1:]
    with DepthUnprojector(
        height=height,
        width=width,
        intrinsics=intrinsics.matrix[0],
        z_min=Z_MIN_M,
        z_max=Z_MAX_M,
        flatten=True,
        providers=providers,
    ) as unprojector:
        database_points = unprojector.run(database_depth.depth[0], sync=True).numpy()[0]
        query_points = unprojector.run(query_depth.depth[0], sync=True).numpy()[0]

    # Align the database points into the query frame using the estimated 6-DoF transform and filter out invalid points
    aligned_database_points = transform_points(database_points, query_from_database.matrix[0])
    valid_database = database_points[:, 2] > 0.0
    valid_query = query_points[:, 2] > 0.0

    database_colors = (
        (database_image.reshape(-1, 3)[valid_database].astype(np.float32) * np.array([0.82, 1.0, 0.82]))
        .clip(0, 255)
        .astype(np.uint8)
    )
    query_colors = query_image.reshape(-1, 3)[valid_query]
    merged_points = np.vstack([aligned_database_points[valid_database], query_points[valid_query]])
    merged_colors = np.vstack([database_colors, query_colors])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.PointCloud(vertices=merged_points, colors=merged_colors).export(str(output_path))
    return len(merged_points)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Single-query VPR, 6-DoF verification, and GPU point-cloud fusion using spatialhub.core."
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/7scenes/office"))
    parser.add_argument("--query-image", type=Path, default=DEFAULT_QUERY)
    parser.add_argument("--descriptor-model", type=Path, default=Path("onnx_weight/dinov2_vits14.onnx"))
    parser.add_argument("--matcher-model", type=Path, default=Path("onnx_weight/eloftr_outdoor_opt.onnx"))
    parser.add_argument("--providers", type=str, default="cuda")
    parser.add_argument("--stride", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    calibration = load_calibration(args.dataset_dir / "calibration.txt")
    database_records = load_split_records(args.dataset_dir, "TrainSplit.txt", args.stride, calibration)
    query_frame = load_query_record(args.query_image, calibration)
    query_image = load_image(query_frame.rgb_path, color_mode="RGB")
    query_depth = load_aligned_depth(query_frame.depth_path, calibration)

    # --8<-- [start:visual_place_recognition]

    # Load DINOv2 descriptor model
    descriptor_model = IOBindingRunner.from_model(args.descriptor_model, providers=args.providers)
    logger.info("Descriptor [%s]: %s -> %s", descriptor_model.device, descriptor_model.inputs, descriptor_model.outputs)

    descriptor_input = descriptor_model.input()
    hw = descriptor_input.shape[-2:]

    # Build a GPU preprocessor for DINOv2 descriptors, which expects 3-channel RGB images normalized to ImageNet statistics and resized to the model's input shape
    descriptor_preprocessor = ImagePreprocessor(
        channels=3,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        resize_hw=hw if all(isinstance(dim, int) for dim in hw) else (224, 224),
        resize_mode="letterbox",
        output_dtype=descriptor_input.dtype,
        providers=args.providers,
    )

    # Load LoFTR matcher model
    matcher_model = IOBindingRunner.from_model(args.matcher_model, providers=args.providers)
    logger.info("Matcher [%s]: %s -> %s", matcher_model.device, matcher_model.inputs, matcher_model.outputs)

    # For ELoFTR, the input is a batch of two grayscale images, so we use `channels=1` and `pad_to_multiple=32` to ensure the model's internal feature pyramid works correctly
    matcher_preprocessor = ImagePreprocessor(
        channels=1,
        pixel_scale=1.0 / 255.0,
        pad_to_multiple=32,
        output_dtype=np.float32,
        providers=args.providers,
    )
    logger.info("Matcher preprocessor: %s -> %s", matcher_preprocessor.inputs, matcher_preprocessor.outputs)

    # Build a GPU L2-normalizer, cosine similarity, and top-K operator for retrieval
    normalizer = L2Normalizer(ndim=2, input_dtype=descriptor_input.dtype, providers=args.providers)
    logger.info("L2Normalizer: %s -> %s", normalizer.inputs, normalizer.outputs)

    similarity = CosineSimilarity(providers=args.providers)
    logger.info("CosineSimilarity: %s -> %s", similarity.inputs, similarity.outputs)

    topk = TopK(ndim=2, largest=True, sorted=True, providers=args.providers)
    logger.info("TopK: %s -> %s", topk.inputs, topk.outputs)

    try:
        # Compute L2-normalized descriptors for all database frames and store them in a GPU `TensorPool`
        database_embeddings = encode_database(
            database_records,
            descriptor_model,
            descriptor_preprocessor,
            normalizer,
        )
        assert isinstance(database_embeddings.features, DeviceTensor)

        # Compute a normalized descriptor for the query image and normalize it for cosine similarity retrieval
        query_tensor = descriptor_preprocessor.run(query_image, sync=False)
        query_descriptor = descriptor_model.run({descriptor_input.name: query_tensor}, sync=False)[
            descriptor_model.output().name
        ]
        normalized_query = normalizer.run(query_descriptor, sync=False)

        # Compute cosine similarity between query and database embeddings, then select top-K candidates
        similarity_scores = similarity.run(normalized_query, database_embeddings.features, sync=False)
        top_scores, top_indices = topk.run(similarity_scores, k=args.top_k, sync=True)

        # Match and verify each top-K candidate with calibrated RGB-D PnP RANSAC
        results: list[CandidateResult] = []
        for rank_offset, (index_value, score_value) in enumerate(zip(top_indices.numpy()[0], top_scores.numpy()[0])):

            # Load the database frame and its aligned depth map
            database_frame = database_records[int(index_value)]
            database_image = load_image(database_frame.rgb_path, color_mode="RGB")
            database_depth = load_aligned_depth(database_frame.depth_path, calibration)

            # Match the query image against the retrieved database image using LoFTR and verify with PnP RANSAC
            matches = match_pair(matcher_model, matcher_preprocessor, database_image, query_image)
            transform, inlier_mask = verify_pair_pnp(
                matches,
                database_depth,
                calibration.rgb_intrinsics,
            )

            # Store the candidate result with its rank, similarity score, frame metadata, matches, inlier mask, and estimated transform (if verified)
            results.append(
                CandidateResult(
                    rank=rank_offset + 1,
                    similarity=float(score_value),
                    frame=database_frame,
                    matches=matches,
                    inlier_mask=inlier_mask,
                    transform=transform,
                )
            )
    finally:
        for resource in (
            descriptor_model,
            matcher_model,
            descriptor_preprocessor,
            matcher_preprocessor,
            normalizer,
            similarity,
            topk,
        ):
            resource.close()
    # --8<-- [end:visual_place_recognition]

    verified = [candidate for candidate in results if candidate.transform is not None]
    rejected = [candidate for candidate in results if candidate.transform is None]
    winner = max(verified, key=lambda candidate: len(candidate.matches[candidate.inlier_mask])) if verified else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    strip = render_topk_strip(query_image, query_frame, results, winner)
    save_image(strip, args.output_dir / "vpr_topk_retrieval.png")

    if winner is not None and rejected:
        canvas = render_verification_canvas(query_image, query_frame, rejected[0], winner)
        save_image(canvas, args.output_dir / "vpr_verification_matches.png")

    logger.info("DB frames: %d | Query: %s/%s", len(database_records), query_frame.seq_name, query_frame.rgb_path.name)
    for candidate in results:
        database_frame = candidate.frame
        if winner is not None and candidate.rank == winner.rank:
            status = "SELECTED"
        elif candidate.transform is not None:
            status = "VERIFIED"
        else:
            status = "REJECTED"
        inlier_count = len(candidate.matches[candidate.inlier_mask])
        total_matches = len(candidate.matches)
        inlier_ratio = inlier_count / float(max(total_matches, 1))
        pose_error = _pose_error(candidate, query_frame)
        error_text = (
            f" | err={pose_error[0]:.2f} deg, {pose_error[1] * 100:.2f} cm"
            if pose_error is not None
            else ""
        )
        logger.info(
            "  #%d [%-8s] %s/%s | sim=%.3f | inliers=%d/%d (%.0f%%)%s",
            candidate.rank,
            status,
            database_frame.seq_name,
            database_frame.rgb_path.name,
            candidate.similarity,
            inlier_count,
            total_matches,
            inlier_ratio * 100.0,
            error_text,
        )

    if winner is not None and winner.transform is not None:
        winner_image = load_image(winner.frame.rgb_path, color_mode="RGB")
        winner_depth = load_aligned_depth(winner.frame.depth_path, calibration)
        vertex_count = export_fused_ply(
            args.output_dir / "fused_verified_loop.ply",
            winner_image,
            winner_depth,
            query_image,
            query_depth,
            winner.transform,
            calibration.rgb_intrinsics,
            providers=args.providers,
        )
        logger.info("Exported fused point cloud: %d vertices -> %s", vertex_count, args.output_dir / "fused_verified_loop.ply")


if __name__ == "__main__":
    main()

"""Deterministic single-process EGL synthetic PCB inspection dataset generator.

The generator compiles one jittered workpiece scene per part, solves sequential
spherical camera poses with warm-started Mink IK, randomizes the key spotlight,
and exports three synchronized views of every frame:

- COCO instance segmentation (pixel-accurate uncompressed RLE masks + bboxes)
- Anomalib ``normal``/``abnormal``/``mask`` image folders for ``EfficientAd``
- ``manifest.jsonl`` with deterministic lighting, pose, glare, and IK metadata
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from sim2edge.sim.ik import (
    PHI_MAX,
    PHI_MIN,
    RADIUS_MAX_M,
    RADIUS_MIN_M,
    SphericalPose,
    UR5eMinkIKController,
)
from sim2edge.sim.renderer import InspectionRenderer, SegmentedRenderObservation
from sim2edge.sim.scene import (
    InspectionScene,
    LightingConfig,
    apply_lighting_to_model,
    build_scene,
    default_cold_dir,
)
from sim2edge.sim.workpieces import DEFECT_TYPES, DefectType, sample_workpiece_config

IMAGE_WIDTH = 512
IMAGE_HEIGHT = 512
MIN_VISIBLE_DEFECT_PIXELS = 16
VAL_STRIDE = 5
MAX_VIEW_ATTEMPTS = 40

COCO_CATEGORIES: tuple[tuple[str, int], ...] = (
    ("pcb_board", 1),
    ("ic_package", 2),
    ("solder_bridge", 3),
    ("lifted_lead", 4),
    ("surface_scratch", 5),
)
COCO_CATEGORY_IDS = dict(COCO_CATEGORIES)
DEFECT_CATEGORIES: tuple[str, ...] = DEFECT_TYPES
REQUIRED_CLASSES: tuple[str, ...] = tuple(name for name, _ in COCO_CATEGORIES)

_SPLIT = Literal["train", "val"]


def default_synth_dataset_dir() -> Path:
    """Return ``<SIM2EDGE_COLD_DIR>/datasets/synth_v1`` without creating it."""
    return default_cold_dir() / "datasets" / "synth_v1"


class DatasetGenerationSummary(BaseModel):
    """High-level metrics returned by one dataset generation run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    out_dir: Path
    seed: int
    num_parts: int = Field(ge=1)
    num_normal_parts: int = Field(ge=0)
    num_defective_parts: int = Field(ge=0)
    views_per_part: int = Field(ge=1)
    num_frames: int = Field(ge=1)
    num_normal_images: int = Field(ge=0)
    num_abnormal_images: int = Field(ge=0)
    num_train_images: int = Field(ge=0)
    num_val_images: int = Field(ge=0)
    elapsed_s: float = Field(ge=0.0)
    frames_per_second: float = Field(ge=0.0)
    glare_min: float = Field(ge=0.0, le=1.0)
    glare_median: float = Field(ge=0.0, le=1.0)
    glare_max: float = Field(ge=0.0, le=1.0)
    glare_nonzero_frames: int = Field(ge=0)
    collision_frames: int = Field(ge=0)
    min_clearance_m: float
    min_defect_pixels: int = Field(ge=0)
    total_defect_pixels: int = Field(ge=0)


@dataclass(frozen=True, slots=True)
class _PartSpec:
    part_index: int
    split: _SPLIT
    is_defective: bool
    defect_type: DefectType


@dataclass(frozen=True, slots=True)
class _AcceptedView:
    pose: SphericalPose
    lighting: LightingConfig
    qpos: tuple[float, ...]
    solve_ms: float
    min_clearance_m: float
    collision_detected: bool
    observation: SegmentedRenderObservation
    class_masks: dict[str, NDArray[np.bool_]]
    defect_area: int


def _plan_parts(num_normal: int, num_defective: int, rng: np.random.Generator) -> list[_PartSpec]:
    total_parts = num_normal + num_defective
    defect_cycle = list(DEFECT_TYPES)
    rng.shuffle(defect_cycle)
    parts: list[_PartSpec] = []
    for part_index in range(total_parts):
        is_defective = part_index >= num_normal
        if is_defective:
            defect_type: DefectType = defect_cycle[(part_index - num_normal) % len(defect_cycle)]
        else:
            defect_type = "normal"
        split: _SPLIT = "val" if part_index % VAL_STRIDE == VAL_STRIDE - 1 else "train"
        parts.append(
            _PartSpec(
                part_index=part_index,
                split=split,
                is_defective=is_defective,
                defect_type=defect_type,
            )
        )

    if total_parts >= 2 and not any(part.split == "val" for part in parts):
        last = parts[-1]
        parts[-1] = _PartSpec(
            part_index=last.part_index,
            split="val",
            is_defective=last.is_defective,
            defect_type=last.defect_type,
        )
    return parts


def _sample_free_pose(rng: np.random.Generator) -> SphericalPose:
    return SphericalPose(
        theta=float(rng.uniform(0.0, 2.0 * math.pi)),
        phi=float(rng.uniform(math.radians(42.0), math.radians(68.0))),
        r=float(rng.uniform(0.27, 0.39)),
    )


def _step_pose(
    previous: SphericalPose,
    rng: np.random.Generator,
    *,
    scale: float = 1.0,
) -> SphericalPose:
    theta = (previous.theta + float(rng.uniform(-0.15, 0.15)) * scale) % (2.0 * math.pi)
    phi = min(
        PHI_MAX,
        max(PHI_MIN, previous.phi + float(rng.uniform(-0.10, 0.10)) * scale),
    )
    radius = min(
        RADIUS_MAX_M,
        max(RADIUS_MIN_M, previous.r + float(rng.uniform(-0.03, 0.03)) * scale),
    )
    return SphericalPose(theta=theta, phi=phi, r=radius)


def _sample_lighting(rng: np.random.Generator, pose: SphericalPose) -> LightingConfig:
    theta_deg = math.degrees(pose.theta)
    if float(rng.random()) < 0.68:
        # Align the key roughly opposite the camera so flat copper/solder can
        # produce realistic, view-dependent specular glare without overexposing
        # the rest of the inspection frame.
        azimuth = theta_deg + 180.0 + float(rng.normal(0.0, 26.0))
    else:
        azimuth = float(rng.uniform(-180.0, 180.0))
    azimuth = (azimuth + 180.0) % 360.0 - 180.0
    elevation = math.degrees(pose.phi) + float(rng.normal(0.0, 12.0))
    elevation = float(np.clip(elevation, 18.0, 82.0))
    return LightingConfig(
        kind="spot",
        azimuth_deg=float(azimuth),
        elevation_deg=elevation,
        distance_m=float(rng.uniform(0.70, 1.20)),
        intensity=float(rng.uniform(0.45, 1.25)),
        specular_intensity=float(rng.uniform(0.80, 3.00)),
        color=(
            float(rng.uniform(0.96, 1.0)),
            float(rng.uniform(0.95, 1.0)),
            float(rng.uniform(0.91, 0.99)),
        ),
        spot_cutoff_deg=float(rng.uniform(45.0, 65.0)),
        spot_exponent=float(rng.uniform(1.0, 4.0)),
        fill_intensity=0.22,
        headlight_ambient=0.18,
        headlight_diffuse=0.10,
    )


def _geom_mask(
    segmentation: NDArray[np.int32],
    geom_ids: tuple[int, ...],
) -> NDArray[np.bool_]:
    is_geom = segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    return is_geom & np.isin(segmentation[..., 0], np.asarray(geom_ids, dtype=np.int32))


def _mask_bbox(mask: NDArray[np.bool_]) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    x_min = int(xs.min())
    x_max = int(xs.max())
    y_min = int(ys.min())
    y_max = int(ys.max())
    return [x_min, y_min, x_max - x_min + 1, y_max - y_min + 1]


def encode_coco_rle(mask: NDArray[np.bool_]) -> dict[str, Any]:
    """Encode a binary mask as standard COCO uncompressed column-major RLE."""
    mask_array = np.asarray(mask, dtype=np.bool_)
    if mask_array.ndim != 2:
        raise ValueError("COCO RLE expects a 2-D binary mask")
    height, width = mask_array.shape
    flat = mask_array.astype(np.uint8).ravel(order="F")
    if flat.size == 0:
        return {"size": [height, width], "counts": []}
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    edges = np.concatenate((np.array([0], dtype=np.int64), changes, np.array([flat.size])))
    runs = np.diff(edges)
    counts: list[int] = []
    if bool(flat[0]):
        counts.append(0)
    counts.extend(int(value) for value in runs)
    return {"size": [int(height), int(width)], "counts": counts}


def _accept_view(
    *,
    rng: np.random.Generator,
    scene: InspectionScene,
    controller: UR5eMinkIKController,
    renderer: InspectionRenderer,
    previous_pose: SphericalPose | None,
    previous_qpos: NDArray[np.float64] | None,
    is_defective: bool,
) -> _AcceptedView:
    for attempt in range(MAX_VIEW_ATTEMPTS):
        if previous_pose is None:
            pose = _sample_free_pose(rng)
        elif attempt < 14:
            pose = _step_pose(previous_pose, rng)
        elif attempt < 26:
            pose = _step_pose(previous_pose, rng, scale=1.8)
        else:
            pose = _sample_free_pose(rng)

        ik_result = controller.solve_spherical(pose, warm_start_qpos=previous_qpos)
        if not ik_result.converged or ik_result.collision_detected:
            continue

        lighting = _sample_lighting(rng, pose)
        apply_lighting_to_model(scene.model, lighting, scene.roi_centroid)
        observation = renderer.capture_with_segmentation(ik_result.qpos)
        class_masks = {
            class_name: _geom_mask(observation.segmentation, geom_ids)
            for class_name, geom_ids in scene.segmentation_classes.items()
        }
        board_mask = class_masks.get("pcb_board")
        ic_mask = class_masks.get("ic_package")
        if board_mask is None or ic_mask is None:
            continue
        if not np.any(board_mask) or not np.any(ic_mask):
            continue

        defect_mask = np.zeros(observation.frame.shape[:2], dtype=np.bool_)
        for defect_class in DEFECT_CATEGORIES:
            if defect_class in class_masks:
                defect_mask |= class_masks[defect_class]
        defect_area = int(np.count_nonzero(defect_mask))
        if is_defective and defect_area < MIN_VISIBLE_DEFECT_PIXELS:
            continue
        if not is_defective and defect_area != 0:
            raise RuntimeError("Normal workpiece unexpectedly produced defect pixels")
        class_masks["defect"] = defect_mask

        return _AcceptedView(
            pose=pose,
            lighting=lighting,
            qpos=ik_result.qpos,
            solve_ms=ik_result.solve_time_ms,
            min_clearance_m=ik_result.min_clearance_m,
            collision_detected=ik_result.collision_detected,
            observation=observation,
            class_masks=class_masks,
            defect_area=defect_area,
        )

    raise RuntimeError(
        f"Could not find a collision-free view with >= {MIN_VISIBLE_DEFECT_PIXELS} "
        f"visible defect pixels after {MAX_VIEW_ATTEMPTS} attempts"
    )


def _write_png(path: Path, array: NDArray[np.uint8]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, format="PNG")


def _write_coco_file(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def generate_synthetic_dataset(
    out_dir: Path,
    *,
    num_normal: int = 10,
    num_defective: int = 15,
    views_per_part: int = 2,
    seed: int = 42,
    overwrite: bool = False,
) -> DatasetGenerationSummary:
    """Generate COCO, Anomalib, and manifest outputs in one EGL process."""
    if num_normal < 0 or num_defective < 0:
        raise ValueError("num_normal and num_defective must be non-negative")
    if num_normal + num_defective < 1:
        raise ValueError("At least one normal or defective part is required")
    if views_per_part < 1:
        raise ValueError("views_per_part must be at least 1")

    out_path = Path(out_dir).expanduser().resolve(strict=False)
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output directory already exists: {out_path}; pass overwrite=True/--overwrite"
        )

    parent = out_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_path.name}.staging-", dir=parent))
    started = time.perf_counter()

    try:
        coco_payloads: dict[str, dict[str, Any]] = {
            "train": {
                "info": {
                    "description": "Sim2Edge synthetic PCB inspection dataset",
                    "version": "1.0",
                    "year": 2026,
                    "contributor": "Sim2Edge-Agentic",
                    "date_created": "2026-01-01",
                },
                "licenses": [],
                "images": [],
                "annotations": [],
                "categories": [
                    {"id": category_id, "name": name, "supercategory": "pcb"}
                    for name, category_id in COCO_CATEGORIES
                ],
            },
            "val": {
                "info": {
                    "description": "Sim2Edge synthetic PCB inspection dataset",
                    "version": "1.0",
                    "year": 2026,
                    "contributor": "Sim2Edge-Agentic",
                    "date_created": "2026-01-01",
                },
                "licenses": [],
                "images": [],
                "annotations": [],
                "categories": [
                    {"id": category_id, "name": name, "supercategory": "pcb"}
                    for name, category_id in COCO_CATEGORIES
                ],
            },
        }
        next_ids: dict[str, dict[str, int]] = {
            "train": {"image": 1, "annotation": 1},
            "val": {"image": 1, "annotation": 1},
        }
        for split in ("train", "val"):
            (staging / "coco_seg" / split / "images").mkdir(parents=True, exist_ok=True)
        for folder in ("normal", "abnormal", "mask"):
            (staging / "anomalib_pcb" / folder).mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(seed)
        parts = _plan_parts(num_normal, num_defective, rng)
        manifest_rows: list[dict[str, Any]] = []
        glare_values: list[float] = []
        normal_count = 0
        abnormal_count = 0
        collision_count = 0
        min_clearance = float("inf")
        defective_areas: list[int] = []

        for part in parts:
            workpiece = sample_workpiece_config(rng, defect_type=part.defect_type)
            scene = build_scene(workpiece=workpiece)
            controller = UR5eMinkIKController(
                scene.model,
                roi_centroid=scene.roi_centroid,
            )
            previous_pose: SphericalPose | None = None
            previous_qpos: NDArray[np.float64] | None = None

            with InspectionRenderer(
                scene.model,
                roi_geom_names=scene.roi_geom_names,
                width=IMAGE_WIDTH,
                height=IMAGE_HEIGHT,
            ) as renderer:
                for view_index in range(views_per_part):
                    accepted = _accept_view(
                        rng=rng,
                        scene=scene,
                        controller=controller,
                        renderer=renderer,
                        previous_pose=previous_pose,
                        previous_qpos=previous_qpos,
                        is_defective=part.is_defective,
                    )
                    previous_pose = accepted.pose
                    previous_qpos = np.asarray(accepted.qpos, dtype=np.float64)

                    frame_id = f"{part.split}_p{part.part_index:04d}_v{view_index:02d}"
                    image_name = f"{frame_id}.png"
                    _write_png(
                        staging / "coco_seg" / part.split / "images" / image_name,
                        accepted.observation.frame,
                    )
                    if part.is_defective:
                        _write_png(
                            staging / "anomalib_pcb" / "abnormal" / image_name,
                            accepted.observation.frame,
                        )
                        mask_uint8 = (accepted.class_masks["defect"].astype(np.uint8) * 255)
                        _write_png(
                            staging / "anomalib_pcb" / "mask" / image_name,
                            mask_uint8,
                        )
                        abnormal_count += 1
                        defective_areas.append(accepted.defect_area)
                    else:
                        _write_png(
                            staging / "anomalib_pcb" / "normal" / image_name,
                            accepted.observation.frame,
                        )
                        normal_count += 1

                    split_payload = coco_payloads[part.split]
                    image_id = next_ids[part.split]["image"]
                    next_ids[part.split]["image"] += 1
                    split_payload["images"].append(
                        {
                            "id": image_id,
                            "file_name": image_name,
                            "width": IMAGE_WIDTH,
                            "height": IMAGE_HEIGHT,
                        }
                    )
                    for class_name in REQUIRED_CLASSES:
                        mask = accepted.class_masks.get(class_name)
                        if mask is None:
                            continue
                        area = int(np.count_nonzero(mask))
                        bbox = _mask_bbox(mask)
                        if area == 0 or bbox is None:
                            continue
                        annotation_id = next_ids[part.split]["annotation"]
                        next_ids[part.split]["annotation"] += 1
                        split_payload["annotations"].append(
                            {
                                "id": annotation_id,
                                "image_id": image_id,
                                "category_id": COCO_CATEGORY_IDS[class_name],
                                "segmentation": encode_coco_rle(mask),
                                "area": area,
                                "bbox": bbox,
                                "iscrowd": 0,
                            }
                        )

                    glare_ratio = float(accepted.observation.glare_ratio)
                    glare_values.append(glare_ratio)
                    collision_count += int(accepted.collision_detected)
                    min_clearance = min(min_clearance, accepted.min_clearance_m)
                    manifest_rows.append(
                        {
                            "frame_id": frame_id,
                            "split": part.split,
                            "defect_type": part.defect_type,
                            "spherical_pose": {
                                "theta": float(accepted.pose.theta),
                                "phi": float(accepted.pose.phi),
                                "r": float(accepted.pose.r),
                            },
                            "light_azimuth_deg": float(accepted.lighting.azimuth_deg),
                            "light_elevation_deg": float(accepted.lighting.elevation_deg),
                            "glare_ratio": glare_ratio,
                            "defect_pixel_area": int(accepted.defect_area),
                            "ik_solve_ms": float(accepted.solve_ms),
                            "part_index": part.part_index,
                            "view_index": view_index,
                            "qpos": [float(value) for value in accepted.qpos],
                            "collision_detected": bool(accepted.collision_detected),
                            "min_clearance_m": float(accepted.min_clearance_m),
                        }
                    )

        for split in ("train", "val"):
            _write_coco_file(
                staging / "coco_seg" / split / "_annotations.coco.json",
                coco_payloads[split],
            )
        with (staging / "manifest.jsonl").open("w", encoding="utf-8") as handle:
            for row in manifest_rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")

        elapsed_s = time.perf_counter() - started
        if out_path.exists():
            backup = out_path.with_name(f".{out_path.name}.replace-{os.getpid()}")
            if backup.exists():
                if backup.is_dir():
                    shutil.rmtree(backup)
                else:
                    backup.unlink()
            out_path.replace(backup)
            try:
                staging.replace(out_path)
            except BaseException:
                if not out_path.exists():
                    backup.replace(out_path)
                raise
            if backup.is_dir():
                shutil.rmtree(backup, ignore_errors=True)
            else:
                backup.unlink(missing_ok=True)
        else:
            staging.replace(out_path)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    total_frames = len(manifest_rows)
    glare_array = np.asarray(glare_values, dtype=np.float64)
    return DatasetGenerationSummary(
        out_dir=out_path,
        seed=seed,
        num_parts=len(parts),
        num_normal_parts=num_normal,
        num_defective_parts=num_defective,
        views_per_part=views_per_part,
        num_frames=total_frames,
        num_normal_images=normal_count,
        num_abnormal_images=abnormal_count,
        num_train_images=len(coco_payloads["train"]["images"]),
        num_val_images=len(coco_payloads["val"]["images"]),
        elapsed_s=elapsed_s,
        frames_per_second=(total_frames / elapsed_s if elapsed_s > 0.0 else 0.0),
        glare_min=float(np.min(glare_array)),
        glare_median=float(np.median(glare_array)),
        glare_max=float(np.max(glare_array)),
        glare_nonzero_frames=int(np.count_nonzero(glare_array > 0.0)),
        collision_frames=collision_count,
        min_clearance_m=min_clearance,
        min_defect_pixels=min(defective_areas) if defective_areas else 0,
        total_defect_pixels=int(sum(defective_areas)),
    )

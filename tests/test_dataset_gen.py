"""Warm-start IK, external OBJ, workpiece segmentation, and dataset integrity tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest
from PIL import Image

from sim2edge.sim.dataset_gen import (
    COCO_CATEGORIES,
    DEFECT_CATEGORIES,
    MIN_VISIBLE_DEFECT_PIXELS,
    REQUIRED_CLASSES,
    encode_coco_rle,
    generate_synthetic_dataset,
)
from sim2edge.sim.ik import (
    PHI_MAX,
    PHI_MIN,
    RADIUS_MAX_M,
    RADIUS_MIN_M,
    SphericalPose,
    UR5eMinkIKController,
)
from sim2edge.sim.renderer import InspectionRenderer
from sim2edge.sim.scene import InspectionScene, build_scene
from sim2edge.sim.workpieces import (
    DEFECT_TYPES,
    ExternalMeshError,
    WorkpieceConfig,
    sample_workpiece_config,
)


@pytest.fixture(scope="module")
def scene() -> InspectionScene:
    return build_scene()


@pytest.fixture(scope="module")
def controller(scene: InspectionScene) -> UR5eMinkIKController:
    return UR5eMinkIKController(scene.model)


def _assert_joint_limits(model: mujoco.MjModel, qpos: tuple[float, ...] | np.ndarray) -> None:
    values = np.asarray(qpos, dtype=np.float64)
    assert values.shape == (model.nq,)
    for joint_index in range(model.njnt):
        if not model.jnt_limited[joint_index]:
            continue
        address = int(model.jnt_qposadr[joint_index])
        lower, upper = model.jnt_range[joint_index]
        value = float(values[address])
        assert lower - 1e-9 <= value <= upper + 1e-9


def _assert_no_contacts(
    model: mujoco.MjModel,
    qpos: tuple[float, ...] | np.ndarray,
) -> None:
    data = mujoco.MjData(model)
    data.qpos[:] = np.asarray(qpos, dtype=np.float64)
    mujoco.mj_forward(model, data)
    assert data.ncon == 0, f"Unexpected MuJoCo contacts: {data.ncon}"


def _decode_coco_rle(segmentation: dict[str, Any]) -> np.ndarray:
    height, width = segmentation["size"]
    counts = segmentation["counts"]
    assert isinstance(counts, list)
    flat = np.zeros(height * width, dtype=np.uint8)
    position = 0
    foreground = False
    for run in counts:
        assert isinstance(run, int) and run >= 0
        if foreground:
            flat[position : position + run] = 1
        position += run
        foreground = not foreground
    assert position == height * width
    return flat.reshape((height, width), order="F").astype(bool)


def _write_cube_obj(path: Path) -> None:
    path.write_text(
        "\n".join(
            (
                "v -1 -1 -1",
                "v 1 -1 -1",
                "v 1 1 -1",
                "v -1 1 -1",
                "v -1 -1 1",
                "v 1 -1 1",
                "v 1 1 1",
                "v -1 1 1",
                "f 1 4 3 2",
                "f 5 6 7 8",
                "f 1 2 6 5",
                "f 2 3 7 6",
                "f 3 4 8 7",
                "f 4 1 5 8",
            )
        )
        + "\n",
        encoding="utf-8",
    )


def test_warm_start_sequential_deltas_collision_free_and_faster(
    scene: InspectionScene,
    controller: UR5eMinkIKController,
) -> None:
    rng = np.random.default_rng(42)
    pose = SphericalPose(
        theta=1.1,
        phi=math.radians(56.0),
        r=0.33,
    )
    initial = controller.solve_spherical(pose)
    assert initial.converged is True
    assert initial.collision_detected is False

    previous_qpos = np.asarray(initial.qpos, dtype=np.float64)
    warm_times: list[float] = []
    cold_times: list[float] = []
    for step in range(32):
        theta = (pose.theta + float(rng.uniform(-0.15, 0.15))) % (2.0 * math.pi)
        phi = float(
            np.clip(
                pose.phi + float(rng.uniform(-0.10, 0.10)),
                PHI_MIN,
                PHI_MAX,
            )
        )
        radius = float(
            np.clip(
                pose.r + float(rng.uniform(-0.03, 0.03)),
                RADIUS_MIN_M,
                RADIUS_MAX_M,
            )
        )
        pose = SphericalPose(theta=theta, phi=phi, r=radius)

        warm = controller.solve_spherical(pose, warm_start_qpos=previous_qpos)
        cold = controller.solve_spherical(pose)
        assert warm.converged is True, f"warm-start step {step} failed to converge"
        assert warm.collision_detected is False
        assert warm.min_clearance_m >= -1e-9
        _assert_joint_limits(scene.model, warm.qpos)
        _assert_no_contacts(scene.model, warm.qpos)
        assert cold.collision_detected is False
        warm_times.append(warm.solve_time_ms)
        cold_times.append(cold.solve_time_ms)
        previous_qpos = np.asarray(warm.qpos, dtype=np.float64)

    warm_p50, warm_p95 = np.percentile(warm_times, [50.0, 95.0])
    cold_p50, cold_p95 = np.percentile(cold_times, [50.0, 95.0])
    print(
        "\nWarm-start spherical walk: "
        f"warm_ms p50={warm_p50:.2f} p95={warm_p95:.2f}, "
        f"cold_ms p50={cold_p50:.2f} p95={cold_p95:.2f}, collisions=0"
    )
    assert warm_p50 < cold_p50
    assert warm_p95 < cold_p95

    with pytest.raises(ValueError):
        controller.solve_spherical(
            pose,
            warm_start_qpos=np.zeros(scene.model.nq - 1, dtype=np.float64),
        )
    invalid = np.zeros(scene.model.nq, dtype=np.float64)
    invalid[0] = float("nan")
    with pytest.raises(ValueError):
        controller.solve_spherical(pose, warm_start_qpos=invalid)


def test_segmentation_classes_distinguish_board_ic_and_each_defect() -> None:
    rng = np.random.default_rng(42)
    for defect_type in DEFECT_TYPES:
        workpiece = sample_workpiece_config(rng, defect_type=defect_type)
        part_scene = build_scene(workpiece=workpiece)
        classes = part_scene.segmentation_classes
        assert {"pcb_board", "ic_package", defect_type} <= set(classes)
        assert defect_type in part_scene.defect_geom_ids

        all_class_ids = [set(ids) for ids in classes.values()]
        for left_index, left in enumerate(all_class_ids):
            for right in all_class_ids[left_index + 1 :]:
                assert left.isdisjoint(right)
        assert set(classes["pcb_board"]).isdisjoint(set(classes["ic_package"]))
        assert set(classes[defect_type]).isdisjoint(set(classes["pcb_board"]))
        assert set(classes[defect_type]).isdisjoint(set(classes["ic_package"]))

        part_controller = UR5eMinkIKController(
            part_scene.model,
            roi_centroid=part_scene.roi_centroid,
        )
        result = part_controller.solve_spherical(
            SphericalPose(theta=0.8, phi=math.radians(55.0), r=0.32)
        )
        assert result.converged is True
        with InspectionRenderer(
            part_scene.model,
            roi_geom_names=part_scene.roi_geom_names,
        ) as renderer:
            observation = renderer.capture_with_segmentation(result.qpos)
        masks: dict[str, np.ndarray] = {}
        for class_name in ("pcb_board", "ic_package", defect_type):
            is_geom = observation.segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
            mask = is_geom & np.isin(
                observation.segmentation[..., 0],
                np.asarray(classes[class_name], dtype=np.int32),
            )
            masks[class_name] = mask
            assert np.any(mask), f"class {class_name} was not visible"
        assert not np.any(masks["pcb_board"] & masks["ic_package"])
        assert not np.any(masks["pcb_board"] & masks[defect_type])
        assert not np.any(masks["ic_package"] & masks[defect_type])


def test_external_obj_loader_validates_watertight_mesh_and_segment(tmp_path: Path) -> None:
    cube_path = tmp_path / "cube.obj"
    _write_cube_obj(cube_path)
    workpiece = WorkpieceConfig(
        kind="external_obj",
        obj_path=cube_path,
        target_size_m=(0.10, 0.08, 0.04),
        fixture_offset_xy_m=(0.004, -0.003),
        fixture_yaw_rad=0.05,
    )
    cache_dir = tmp_path / "mesh_cache"
    external_scene = build_scene(workpiece=workpiece, mesh_cache_dir=cache_dir)
    geom_names = {external_scene.model.geom(i).name for i in range(external_scene.model.ngeom)}
    assert {"workpiece_mesh", "workpiece_hull", "fixture_visual"} <= geom_names
    assert "workpiece_obj" in external_scene.segmentation_classes
    assert "workpiece_mesh" in external_scene.roi_geom_names
    assert list(cache_dir.glob("*.obj")), "normalized OBJ cache was not written"

    controller = UR5eMinkIKController(
        external_scene.model,
        roi_centroid=external_scene.roi_centroid,
    )
    result = controller.solve_spherical(
        SphericalPose(theta=math.radians(40.0), phi=math.radians(55.0), r=0.32)
    )
    assert result.converged is True
    assert result.collision_detected is False
    _assert_no_contacts(external_scene.model, result.qpos)

    with InspectionRenderer(
        external_scene.model,
        roi_geom_names=external_scene.roi_geom_names,
    ) as renderer:
        observation = renderer.capture_with_segmentation(result.qpos)
    is_geom = observation.segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    object_mask = is_geom & np.isin(
        observation.segmentation[..., 0],
        np.asarray(external_scene.segmentation_classes["workpiece_obj"], dtype=np.int32),
    )
    assert int(np.count_nonzero(object_mask)) > 0

    open_obj = tmp_path / "open.obj"
    open_obj.write_text(
        "\n".join(
            (
                "v 0 0 0",
                "v 1 0 0",
                "v 1 1 0",
                "v 0 1 0",
                "f 1 2 3",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ExternalMeshError, match="watertight"):
        build_scene(
            workpiece=WorkpieceConfig(kind="external_obj", obj_path=open_obj),
            mesh_cache_dir=cache_dir,
        )


def test_mini_dataset_coco_anomalib_and_manifest_integrity(tmp_path: Path) -> None:
    out_dir = tmp_path / "synth_mini"
    summary = generate_synthetic_dataset(
        out_dir,
        num_normal=2,
        num_defective=3,
        views_per_part=2,
        seed=42,
    )
    assert summary.num_frames == 10
    assert summary.num_normal_images == 4
    assert summary.num_abnormal_images == 6
    assert summary.collision_frames == 0
    assert summary.min_clearance_m >= -1e-9
    assert summary.num_train_images + summary.num_val_images == 10

    manifest_path = out_dir / "manifest.jsonl"
    rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 10
    required_fields = {
        "frame_id",
        "split",
        "defect_type",
        "spherical_pose",
        "light_azimuth_deg",
        "light_elevation_deg",
        "glare_ratio",
        "defect_pixel_area",
        "ik_solve_ms",
    }
    for row in rows:
        assert required_fields <= set(row)
        assert 0.0 <= float(row["glare_ratio"]) <= 1.0
        assert float(row["ik_solve_ms"]) >= 0.0
        assert row["collision_detected"] is False
        assert float(row["min_clearance_m"]) >= -1e-9
        assert row["split"] in {"train", "val"}
        pose = row["spherical_pose"]
        assert 0.0 <= float(pose["theta"]) < 2.0 * math.pi
        assert PHI_MIN <= float(pose["phi"]) <= PHI_MAX
        assert RADIUS_MIN_M <= float(pose["r"]) <= RADIUS_MAX_M

    by_part: dict[int, set[str]] = {}
    for row in rows:
        by_part.setdefault(int(row["part_index"]), set()).add(str(row["split"]))
    assert len(by_part) == 5
    assert all(len(splits) == 1 for splits in by_part.values()), "part split leakage detected"
    assert {next(iter(splits)) for splits in by_part.values()} == {"train", "val"}

    normal_files = sorted((out_dir / "anomalib_pcb" / "normal").glob("*.png"))
    abnormal_files = sorted((out_dir / "anomalib_pcb" / "abnormal").glob("*.png"))
    mask_files = sorted((out_dir / "anomalib_pcb" / "mask").glob("*.png"))
    assert len(normal_files) == 4
    assert len(abnormal_files) == 6
    assert {path.name for path in abnormal_files} == {path.name for path in mask_files}

    rows_by_id = {row["frame_id"]: row for row in rows}
    for path in normal_files + abnormal_files:
        with Image.open(path) as image:
            assert image.mode == "RGB"
            assert image.size == (512, 512)
        row = rows_by_id[path.stem]
        coco_image_path = (
            out_dir / "coco_seg" / str(row["split"]) / "images" / f"{path.stem}.png"
        )
        assert coco_image_path.is_file()
        assert coco_image_path.read_bytes() == path.read_bytes()

    mask_counts: dict[str, int] = {}
    for mask_path in mask_files:
        with Image.open(mask_path) as mask_image:
            assert mask_image.mode == "L"
            assert mask_image.size == (512, 512)
            mask = np.asarray(mask_image)
        assert mask.dtype == np.uint8
        assert set(np.unique(mask).tolist()) <= {0, 255}
        nonzero = int(np.count_nonzero(mask))
        assert nonzero >= MIN_VISIBLE_DEFECT_PIXELS
        frame_id = mask_path.stem
        assert nonzero == int(rows_by_id[frame_id]["defect_pixel_area"])
        mask_counts[frame_id] = nonzero

    for row in rows:
        frame_id = str(row["frame_id"])
        if row["defect_type"] == "normal":
            assert int(row["defect_pixel_area"]) == 0
        else:
            assert row["defect_type"] in DEFECT_CATEGORIES
            assert frame_id in mask_counts
            assert int(row["defect_pixel_area"]) == mask_counts[frame_id]

    expected_categories = [name for name, _ in COCO_CATEGORIES]
    assert expected_categories == list(REQUIRED_CLASSES)
    for split in ("train", "val"):
        split_dir = out_dir / "coco_seg" / split
        annotation_path = split_dir / "_annotations.coco.json"
        payload = json.loads(annotation_path.read_text(encoding="utf-8"))
        assert [item["name"] for item in payload["categories"]] == expected_categories
        category_names = {item["id"]: item["name"] for item in payload["categories"]}

        images = payload["images"]
        annotations = payload["annotations"]
        assert images, f"{split} split has no images"
        image_ids = {int(image["id"]) for image in images}
        assert len(image_ids) == len(images)
        annotations_by_image: dict[int, list[dict[str, Any]]] = {}
        for image in images:
            assert int(image["width"]) == 512
            assert int(image["height"]) == 512
            image_path = split_dir / "images" / str(image["file_name"])
            assert image_path.is_file()
            with Image.open(image_path) as rendered:
                assert rendered.mode == "RGB"
                assert rendered.size == (512, 512)
        for annotation in annotations:
            assert int(annotation["image_id"]) in image_ids
            category_name = category_names[int(annotation["category_id"])]
            bbox = annotation["bbox"]
            x, y, width, height = (int(value) for value in bbox)
            assert 0 <= x < 512 and 0 <= y < 512
            assert width > 0 and height > 0
            assert x + width <= 512 and y + height <= 512
            segmentation = annotation["segmentation"]
            assert segmentation["size"] == [512, 512]
            assert isinstance(segmentation["counts"], list)
            assert all(isinstance(value, int) for value in segmentation["counts"])
            mask = _decode_coco_rle(segmentation)
            area = int(np.count_nonzero(mask))
            assert area > 0
            assert area == int(annotation["area"])
            ys, xs = np.nonzero(mask)
            assert [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(
                ys.max() - ys.min() + 1
            )] == bbox
            if category_name in DEFECT_CATEGORIES:
                assert area >= MIN_VISIBLE_DEFECT_PIXELS
            annotations_by_image.setdefault(int(annotation["image_id"]), []).append(annotation)

        for image in images:
            frame_id = Path(str(image["file_name"])).stem
            row = rows_by_id[frame_id]
            assert row["split"] == split
            image_annotations = annotations_by_image.get(int(image["id"]), [])
            names = {category_names[int(item["category_id"])] for item in image_annotations}
            assert {"pcb_board", "ic_package"} <= names
            defect_names = names & set(DEFECT_CATEGORIES)
            if row["defect_type"] == "normal":
                assert not defect_names
            else:
                assert row["defect_type"] in defect_names
                assert len(defect_names) == 1

    sample_mask = np.zeros((4, 4), dtype=bool)
    sample_mask[0, 0] = True
    sample_mask[1:, 2:] = True
    encoded = encode_coco_rle(sample_mask)
    assert encoded["size"] == [4, 4]
    assert np.array_equal(_decode_coco_rle(encoded), sample_mask)

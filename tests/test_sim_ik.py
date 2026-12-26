"""Collision-safety, spherical IK, and deterministic EGL rendering tests."""

from __future__ import annotations

import math

import mink
import mujoco
import numpy as np
import pytest
from pydantic import ValidationError

from sim2edge.sim.ik import (
    PHI_MAX,
    PHI_MIN,
    RADIUS_MAX_M,
    RADIUS_MIN_M,
    IKResult,
    SphericalPose,
    UR5eMinkIKController,
)
from sim2edge.sim.renderer import InspectionRenderer
from sim2edge.sim.scene import (
    CAMERA_SITE_NAME,
    ROI_CENTROID,
    DefectConfig,
    InspectionScene,
    LightingConfig,
    build_scene,
)


@pytest.fixture(scope="module")
def scene() -> InspectionScene:
    return build_scene()


@pytest.fixture(scope="module")
def controller(scene: InspectionScene) -> UR5eMinkIKController:
    return UR5eMinkIKController(scene.model)


def _geom_names(model: mujoco.MjModel) -> set[str]:
    return {model.geom(index).name for index in range(model.ngeom)}


def _assert_no_contacts(
    model: mujoco.MjModel,
    qpos: tuple[float, ...] | np.ndarray,
    *,
    context: str = "",
) -> None:
    data = mujoco.MjData(model)
    data.qpos[:] = np.asarray(qpos, dtype=np.float64)
    mujoco.mj_forward(model, data)
    contacts = [
        (
            model.geom(data.contact[index].geom1).name,
            model.geom(data.contact[index].geom2).name,
            float(data.contact[index].dist),
        )
        for index in range(data.ncon)
    ]
    assert data.ncon == 0, f"Unexpected MuJoCo contacts {context}: {contacts}"


def _assert_joint_limits(model: mujoco.MjModel, qpos: tuple[float, ...] | np.ndarray) -> None:
    values = np.asarray(qpos, dtype=np.float64)
    assert values.shape == (model.nq,)
    for joint_index in range(model.njnt):
        if not model.jnt_limited[joint_index]:
            continue
        qpos_address = int(model.jnt_qposadr[joint_index])
        lower, upper = model.jnt_range[joint_index]
        value = float(values[qpos_address])
        assert lower - 1e-9 <= value <= upper + 1e-9, (
            f"Joint {model.joint(joint_index).name} at {value} outside [{lower}, {upper}]"
        )


def test_scene_contains_required_camera_colliders_materials_and_defects() -> None:
    base = build_scene()
    names = _geom_names(base.model)
    assert {"table_col", "workpiece_hull"} <= names
    assert "table_visual" in names

    camera_id = mujoco.mj_name2id(base.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    site_id = mujoco.mj_name2id(base.model, mujoco.mjtObj.mjOBJ_SITE, CAMERA_SITE_NAME)
    assert camera_id >= 0 and site_id >= 0
    assert 40.0 <= float(base.model.cam_fovy[camera_id]) <= 50.0
    wrist_body = base.model.body("wrist_3_link").id
    assert int(base.model.site_bodyid[site_id]) == wrist_body

    for material_name in ("copper", "solder"):
        material_id = mujoco.mj_name2id(
            base.model,
            mujoco.mjtObj.mjOBJ_MATERIAL,
            material_name,
        )
        assert material_id >= 0
        assert float(base.model.mat_specular[material_id]) >= 0.9
        assert float(base.model.mat_shininess[material_id]) >= 0.9

    assert "defect_solder_bridge" not in names
    assert "defect_lifted_lead" not in names
    assert "defect_scratch" not in names

    defective = build_scene(
        defects=DefectConfig(solder_bridge=True, lifted_lead=True, scratch=True),
        lighting=LightingConfig(kind="directional", azimuth_deg=120.0),
    )
    defect_names = _geom_names(defective.model)
    assert {
        "defect_solder_bridge",
        "defect_lifted_lead",
        "defect_scratch",
    } <= defect_names
    assert defective.model.nlight >= 1


def test_spherical_pose_validates_envelope_and_aims_at_roi() -> None:
    pose = SphericalPose(theta=math.radians(120.0), phi=math.radians(55.0), r=0.32)
    position = pose.camera_position()
    assert np.isclose(np.linalg.norm(position - ROI_CENTROID), 0.32)

    target = pose.camera_pose()
    forward = -target.rotation().as_matrix()[:, 2]
    to_roi = ROI_CENTROID - target.translation()
    to_roi = to_roi / np.linalg.norm(to_roi)
    assert np.allclose(forward, to_roi, atol=1e-12)

    invalid_cases = (
        {"theta": -1e-6, "phi": math.radians(55.0), "r": 0.32},
        {"theta": 2.0 * math.pi, "phi": math.radians(55.0), "r": 0.32},
        {"theta": 0.0, "phi": PHI_MIN - 1e-4, "r": 0.32},
        {"theta": 0.0, "phi": PHI_MAX + 1e-4, "r": 0.32},
        {"theta": 0.0, "phi": math.radians(55.0), "r": RADIUS_MIN_M - 1e-4},
        {"theta": 0.0, "phi": math.radians(55.0), "r": RADIUS_MAX_M + 1e-4},
    )
    for kwargs in invalid_cases:
        with pytest.raises(ValidationError):
            SphericalPose(**kwargs)


def test_200_random_spherical_poses_collision_safe_limits_and_accuracy(
    scene: InspectionScene,
    controller: UR5eMinkIKController,
) -> None:
    model = scene.model
    rng = np.random.default_rng(42)
    results: list[IKResult] = []

    for index in range(200):
        pose = SphericalPose(
            theta=float(rng.uniform(0.0, 2.0 * math.pi)),
            phi=float(rng.uniform(PHI_MIN, PHI_MAX)),
            r=float(rng.uniform(RADIUS_MIN_M, RADIUS_MAX_M)),
        )
        result = controller.solve(pose)
        assert isinstance(result, IKResult)
        _assert_joint_limits(model, result.qpos)
        _assert_no_contacts(model, result.qpos, context=f"pose={index}")
        assert result.collision_detected is False
        assert result.min_clearance_m >= -1e-9
        results.append(result)

    converged = [result for result in results if result.converged]
    convergence_ratio = len(converged) / len(results)
    solve_times_ms = np.array([result.solve_time_ms for result in results])
    position_errors_m = np.array([result.pos_error_m for result in converged])
    rotation_errors_rad = np.array([result.rot_error_rad for result in converged])

    p50_ms, p95_ms = np.percentile(solve_times_ms, [50.0, 95.0])
    p50_pos, p95_pos = np.percentile(position_errors_m, [50.0, 95.0])
    p50_rot, p95_rot = np.percentile(rotation_errors_rad, [50.0, 95.0])

    print(
        "\n200-pose benchmark: "
        f"converged={len(converged)}/200 ({convergence_ratio:.1%}), "
        f"IK_ms p50={p50_ms:.2f} p95={p95_ms:.2f}, "
        f"pos_m p50={p50_pos:.6f} p95={p95_pos:.6f}, "
        f"rot_rad p50={p50_rot:.6f} p95={p95_rot:.6f}, "
        "collisions=0, joint_limit_violations=0"
    )

    assert convergence_ratio >= 0.85
    assert p50_pos <= 5e-4
    assert p95_pos <= 1.5e-3
    assert p50_rot <= 2e-3
    assert p95_rot <= 5e-3


def test_unsafe_and_out_of_envelope_poses_are_safely_rejected(
    scene: InspectionScene,
    controller: UR5eMinkIKController,
) -> None:
    model = scene.model
    malformed_poses = (
        SphericalPose.model_construct(theta=0.0, phi=math.radians(-30.0), r=0.32),
        SphericalPose.model_construct(theta=0.0, phi=math.radians(55.0), r=0.90),
        SphericalPose.model_construct(theta=-0.2, phi=math.radians(55.0), r=0.32),
    )
    for malformed in malformed_poses:
        result = controller.solve_spherical(malformed)
        assert result.converged is False
        assert result.collision_detected is False
        _assert_joint_limits(model, result.qpos)
        _assert_no_contacts(model, result.qpos, context="malformed spherical target")

    below_table = mink.SE3.from_rotation_and_translation(
        mink.SO3.from_matrix(np.eye(3)),
        np.array([0.50, 0.0, -0.05]),
    )
    result = controller.solve_pose(below_table)
    assert result.converged is False
    assert result.collision_detected is False
    assert result.min_clearance_m >= 0.0
    _assert_joint_limits(model, result.qpos)
    _assert_no_contacts(model, result.qpos, context="below-table target")


def test_egl_render_is_deterministic_and_glare_changes_with_light_angle(
    scene: InspectionScene,
    controller: UR5eMinkIKController,
) -> None:
    pose = SphericalPose(theta=math.radians(35.0), phi=math.radians(55.0), r=0.32)
    result = controller.solve(pose)
    assert result.converged is True

    with InspectionRenderer(scene.model, roi_geom_names=scene.roi_geom_names) as renderer:
        first = renderer.capture(result.qpos)
        second = renderer.capture(result.qpos)

        assert first.frame.shape == (512, 512, 3)
        assert first.frame.dtype == np.uint8
        assert float(first.frame.std()) > 5.0
        assert first.roi_pixels > 0
        assert 0.0 <= first.glare_ratio <= 1.0
        assert np.array_equal(first.frame, second.frame)
        assert first.glare_ratio == second.glare_ratio

    with pytest.raises(RuntimeError):
        renderer.capture(result.qpos)

    alternate_scene = build_scene(
        lighting=LightingConfig(azimuth_deg=180.0, elevation_deg=55.0),
    )
    with InspectionRenderer(
        alternate_scene.model,
        roi_geom_names=alternate_scene.roi_geom_names,
    ) as alternate_renderer:
        alternate = alternate_renderer.capture(result.qpos)
        assert alternate.frame.shape == (512, 512, 3)
        assert alternate.frame.dtype == np.uint8
        assert alternate.roi_pixels > 0
        assert 0.0 <= alternate.glare_ratio <= 1.0

    assert abs(alternate.glare_ratio - first.glare_ratio) > 0.01

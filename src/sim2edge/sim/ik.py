"""Spherical active-vision targets and collision-safe Mink QP inverse kinematics."""

from __future__ import annotations

import math
import time

import mink
import mujoco
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from sim2edge.sim.scene import (
    CAMERA_SITE_NAME,
    PEDESTAL_HEIGHT,
    ROI_CENTROID,
    TABLE_TOP_Z,
)

PHI_MIN = math.radians(25.0)
PHI_MAX = math.radians(85.0)
RADIUS_MIN_M = 0.22
RADIUS_MAX_M = 0.45

OBSTACLE_GEOM_NAMES: tuple[str, ...] = ("table_col", "workpiece_hull", "pedestal_col")


def _camera_position_for(
    theta: float,
    phi: float,
    radius: float,
    roi_centroid: NDArray[np.float64],
) -> NDArray[np.float64]:
    return roi_centroid + radius * np.array(
        [
            math.cos(phi) * math.cos(theta),
            math.cos(phi) * math.sin(theta),
            math.sin(phi),
        ],
        dtype=np.float64,
    )


def _look_at_rotation(
    camera_position: NDArray[np.float64],
    target: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Rotation whose local -Z axis looks at ``target`` and +Y is image-up."""
    forward = target - camera_position
    forward_norm = float(np.linalg.norm(forward))
    if forward_norm < 1e-9:
        raise ValueError("Camera position coincides with the ROI target")
    forward = forward / forward_norm
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right_norm = float(np.linalg.norm(right))
    if right_norm < 1e-9:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        right_norm = float(np.linalg.norm(right))
    right = right / right_norm
    up = np.cross(right, forward)
    up = up / float(np.linalg.norm(up))
    # MuJoCo cameras look along local -Z with local +Y as image-up.
    return np.column_stack((right, up, -forward))


class SphericalPose(BaseModel):
    """Validated spherical camera pose around the PCB ROI centroid.

    Angles are radians. ``theta`` is world-Z azimuth in ``[0, 2*pi)``;
    ``phi`` is elevation above the workbench plane in ``[25 deg, 85 deg]``;
    ``r`` is the camera-to-ROI radius in ``[0.22, 0.45]`` metres.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    theta: float = Field(ge=0.0, lt=2.0 * math.pi)
    phi: float = Field(ge=PHI_MIN, le=PHI_MAX)
    r: float = Field(ge=RADIUS_MIN_M, le=RADIUS_MAX_M)

    def camera_position(
        self,
        roi_centroid: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """World position of the camera at this spherical coordinate."""
        roi = ROI_CENTROID if roi_centroid is None else np.asarray(roi_centroid, dtype=np.float64)
        return _camera_position_for(self.theta, self.phi, self.r, roi)

    def camera_rotation(
        self,
        roi_centroid: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """World rotation matrix of the aimed camera/site frame."""
        roi = ROI_CENTROID if roi_centroid is None else np.asarray(roi_centroid, dtype=np.float64)
        position = self.camera_position(roi)
        return _look_at_rotation(position, roi)

    def camera_pose(self, roi_centroid: NDArray[np.float64] | None = None) -> mink.SE3:
        """Six-DoF ``camera_site`` target transform aimed at the ROI centroid."""
        roi = ROI_CENTROID if roi_centroid is None else np.asarray(roi_centroid, dtype=np.float64)
        position = self.camera_position(roi)
        rotation = _look_at_rotation(position, roi)
        return mink.SE3.from_rotation_and_translation(
            mink.SO3.from_matrix(rotation),
            position,
        )


class IKResult(BaseModel):
    """Safety-audited output of one inverse-kinematics solve."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    converged: bool
    qpos: tuple[float, ...]
    pos_error_m: float = Field(ge=0.0)
    rot_error_rad: float = Field(ge=0.0)
    min_clearance_m: float
    collision_detected: bool
    solve_time_ms: float = Field(ge=0.0)


def _pose_errors(
    current: mink.SE3,
    target: mink.SE3,
) -> tuple[float, float]:
    pos_error = float(np.linalg.norm(current.translation() - target.translation()))
    rot_error = float(np.linalg.norm(target.rotation().rminus(current.rotation())))
    return pos_error, rot_error


class UR5eMinkIKController:
    """Deterministic multi-start differential IK for the UR5e wrist camera.

    Uses Mink v1.5 with the ``daqp`` QP solver, a weighted ``FrameTask`` on
    ``camera_site``, low-weight home ``PostureTask``, hard configuration and
    velocity limits, and an explicit ``CollisionAvoidanceLimit`` against the
    table, workpiece hull, pedestal, and robot self-collision pairs.
    """

    _SEED_JOINT_TEMPLATES: tuple[tuple[float, ...], ...] = (
        (-1.5708, 1.5708, -1.5708, -1.5708, 0.0),
        (-1.8200, 1.9100, -1.4600, 0.9400, 2.6900),
        (-1.5100, 2.0000, 1.7500, 0.7100, 2.9000),
    )

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        roi_centroid: NDArray[np.float64] | None = None,
        home_qpos: NDArray[np.float64] | None = None,
        max_iters: int = 250,
        dt: float = 0.02,
        damping: float = 0.01,
        position_tolerance_m: float = 2e-4,
        orientation_tolerance_rad: float = 5e-4,
    ) -> None:
        self.model = model
        self.roi_centroid = np.asarray(
            ROI_CENTROID if roi_centroid is None else roi_centroid,
            dtype=np.float64,
        )
        self._validate_required_frames()

        if home_qpos is None:
            home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
            if home_id < 0:
                raise ValueError("IK model requires a 'home' keyframe or explicit home_qpos")
            self.home_qpos = np.array(model.key_qpos[home_id], dtype=np.float64, copy=True)
        else:
            self.home_qpos = np.array(home_qpos, dtype=np.float64, copy=True)
        if self.home_qpos.shape != (model.nq,):
            raise ValueError(f"home_qpos must have shape ({model.nq},), got {self.home_qpos.shape}")

        self.max_iters = max_iters
        self.dt = dt
        self.damping = damping
        self.position_tolerance_m = position_tolerance_m
        self.orientation_tolerance_rad = orientation_tolerance_rad

        self._configuration = mink.Configuration(model, self.home_qpos)
        self._data = mujoco.MjData(model)

        self._frame_task = mink.FrameTask(
            frame_name=CAMERA_SITE_NAME,
            frame_type="site",
            position_cost=1.0,
            orientation_cost=1.0,
            gain=1.0,
        )
        self._posture_task = mink.PostureTask(model, cost=1e-3)
        self._posture_task.set_target(self.home_qpos)

        self._configuration_limit = mink.ConfigurationLimit(
            model,
            gain=0.95,
            min_distance_from_limits=0.001,
        )
        velocities = {model.joint(i).name: 4.0 for i in range(model.njnt)}
        self._velocity_limit = mink.VelocityLimit(model, velocities=velocities)

        self._collision_pairs = self._build_collision_pairs(model)
        self._collision_limit = mink.CollisionAvoidanceLimit(
            model,
            geom_pairs=self._collision_pairs,
            gain=0.5,
            minimum_distance_from_collisions=0.001,
            collision_detection_distance=0.06,
            broadphase=True,
        )
        self._limits = [
            self._configuration_limit,
            self._velocity_limit,
            self._collision_limit,
        ]
        self._q_lower = np.array(self._configuration_limit.lower, dtype=np.float64, copy=True)
        self._q_upper = np.array(self._configuration_limit.upper, dtype=np.float64, copy=True)

        # A near-optimal pan offset maps the target's horizontal azimuth onto the
        # base yaw joint, greatly improving convergence without warm-start state.
        home_site_position = self._site_position(self.home_qpos)
        self._pan_offset = math.atan2(home_site_position[1], home_site_position[0])
        self._pan_zero = self.home_qpos[0] - self._pan_offset
        self._home_clearance = self._measure_collision_clearance(self.home_qpos)

    def _validate_required_frames(self) -> None:
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, CAMERA_SITE_NAME)
        if site_id < 0:
            raise ValueError(f"Scene is missing required site {CAMERA_SITE_NAME!r}")

    @staticmethod
    def _build_collision_pairs(
        model: mujoco.MjModel,
    ) -> list[tuple[list[int], list[int]]]:
        base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        if base_body_id < 0:
            raise ValueError("UR5e model is missing the 'base' body")
        arm_geoms = [
            geom_id
            for geom_id in mink.get_subtree_geom_ids(model, base_body_id)
            if model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]
        ]
        obstacle_ids: list[int] = []
        for name in OBSTACLE_GEOM_NAMES:
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom_id < 0:
                raise ValueError(f"Scene is missing required collision geom {name!r}")
            obstacle_ids.append(geom_id)
        if not arm_geoms:
            raise ValueError("UR5e model exposes no arm collision geoms")
        return [(arm_geoms, obstacle_ids), (arm_geoms, arm_geoms)]

    def _site_position(self, qpos: NDArray[np.float64]) -> NDArray[np.float64]:
        self._data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self._data)
        mujoco.mj_comPos(self.model, self._data)
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, CAMERA_SITE_NAME)
        return np.array(self._data.site_xpos[site_id], dtype=np.float64, copy=True)

    def _measure_collision_clearance(
        self,
        qpos: NDArray[np.float64],
        *,
        distmax: float = 0.2,
    ) -> tuple[bool, float]:
        """Return ``(collision_detected, minimum_clearance_m)`` for ``qpos``."""
        self._data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self._data)
        if self._data.ncon > 0:
            clearance = min(float(self._data.contact[i].dist) for i in range(self._data.ncon))
            return True, clearance

        clearance = distmax
        fromto = np.empty(6, dtype=np.float64)
        for geom_a, geom_b in self._collision_limit.geom_id_pairs:
            distance = float(
                mujoco.mj_geomDistance(
                    self.model,
                    self._data,
                    geom_a,
                    geom_b,
                    distmax,
                    fromto,
                )
            )
            if distance < clearance:
                clearance = distance
        return False, clearance

    def _within_joint_limits(self, qpos: NDArray[np.float64]) -> bool:
        return bool(np.all(qpos >= self._q_lower - 1e-9) and np.all(qpos <= self._q_upper + 1e-9))

    def _seed_for(self, position: NDArray[np.float64], seed_index: int) -> NDArray[np.float64]:
        if math.hypot(float(position[0]), float(position[1])) > 1e-9:
            target_azimuth = math.atan2(float(position[1]), float(position[0]))
            pan = self._pan_zero + target_azimuth
        else:
            pan = self.home_qpos[0]
        pan = (pan + math.pi) % (2.0 * math.pi) - math.pi

        if seed_index == 0:
            joints = self.home_qpos[1:]
        else:
            joints = np.asarray(self._SEED_JOINT_TEMPLATES[seed_index], dtype=np.float64)
        seed = np.empty(self.model.nq, dtype=np.float64)
        seed[0] = pan
        seed[1:] = joints
        return seed

    def _requested_pose_is_valid(self, theta: float, phi: float, radius: float) -> bool:
        return (
            math.isfinite(theta)
            and math.isfinite(phi)
            and math.isfinite(radius)
            and 0.0 <= theta < 2.0 * math.pi
            and PHI_MIN <= phi <= PHI_MAX
            and RADIUS_MIN_M <= radius <= RADIUS_MAX_M
        )

    def _target_is_safe_position(self, position: NDArray[np.float64]) -> bool:
        if not np.all(np.isfinite(position)):
            return False
        if float(position[2]) <= TABLE_TOP_Z + 0.01:
            return False
        base_origin = np.array([0.0, 0.0, PEDESTAL_HEIGHT], dtype=np.float64)
        if float(np.linalg.norm(position - base_origin)) > 1.05:
            return False
        return True

    def _rejected_result(
        self,
        qpos: NDArray[np.float64],
        *,
        start_time: float,
        target_pose: mink.SE3 | None,
        collision_detected: bool,
        min_clearance_m: float,
    ) -> IKResult:
        if target_pose is not None:
            current = self._configuration.get_transform_frame_to_world(
                CAMERA_SITE_NAME, "site"
            )
            pos_error, rot_error = _pose_errors(current, target_pose)
        else:
            pos_error, rot_error = float("inf"), float("inf")
        return IKResult(
            converged=False,
            qpos=tuple(float(value) for value in qpos),
            pos_error_m=pos_error,
            rot_error_rad=rot_error,
            min_clearance_m=min_clearance_m,
            collision_detected=collision_detected,
            solve_time_ms=(time.perf_counter() - start_time) * 1000.0,
        )

    def solve_spherical(
        self,
        pose: SphericalPose,
        warm_start_qpos: NDArray[np.float64] | None = None,
    ) -> IKResult:
        """Solve a validated spherical camera pose; reject unsafe constructs safely.

        ``warm_start_qpos`` is an optional validated joint configuration from the
        previous view. A collision-free warm start is attempted before the
        deterministic home/template cold-start seeds; if it cannot converge the
        solver falls back to those seeds. Invalid warm-start arrays raise
        ``ValueError`` rather than being silently ignored.
        """
        validated_warm_start = self._validate_warm_start(warm_start_qpos)
        start_time = time.perf_counter()
        self._configuration.update(self.home_qpos)

        if not self._requested_pose_is_valid(float(pose.theta), float(pose.phi), float(pose.r)):
            target_pose: mink.SE3 | None = None
            try:
                finite_target = SphericalPose(
                    theta=float(pose.theta) % (2.0 * math.pi),
                    phi=float(min(max(pose.phi, PHI_MIN), PHI_MAX)),
                    r=float(min(max(pose.r, RADIUS_MIN_M), RADIUS_MAX_M)),
                )
                target_pose = finite_target.camera_pose(self.roi_centroid)
            except Exception:
                target_pose = None
            collision, clearance = self._home_clearance
            return self._rejected_result(
                self.home_qpos,
                start_time=start_time,
                target_pose=target_pose,
                collision_detected=collision,
                min_clearance_m=clearance,
            )

        target_pose = pose.camera_pose(self.roi_centroid)
        if not self._target_is_safe_position(target_pose.translation()):
            collision, clearance = self._home_clearance
            return self._rejected_result(
                self.home_qpos,
                start_time=start_time,
                target_pose=target_pose,
                collision_detected=collision,
                min_clearance_m=clearance,
            )

        return self._solve_target(
            target_pose,
            start_time=start_time,
            warm_start_qpos=validated_warm_start,
        )

    def solve_pose(
        self,
        target_pose: mink.SE3,
        warm_start_qpos: NDArray[np.float64] | None = None,
    ) -> IKResult:
        """Solve an arbitrary 6-DoF camera-site target with safe rejection."""
        validated_warm_start = self._validate_warm_start(warm_start_qpos)
        start_time = time.perf_counter()
        self._configuration.update(self.home_qpos)
        if not self._target_is_safe_position(target_pose.translation()):
            collision, clearance = self._home_clearance
            return self._rejected_result(
                self.home_qpos,
                start_time=start_time,
                target_pose=target_pose,
                collision_detected=collision,
                min_clearance_m=clearance,
            )
        return self._solve_target(
            target_pose,
            start_time=start_time,
            warm_start_qpos=validated_warm_start,
        )

    # Common shorthand used by callers that pass a SphericalPose.
    solve = solve_spherical

    def _validate_warm_start(
        self,
        warm_start_qpos: NDArray[np.float64] | None,
    ) -> NDArray[np.float64] | None:
        if warm_start_qpos is None:
            return None
        try:
            candidate = np.asarray(warm_start_qpos, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("warm_start_qpos must be a numeric array") from exc
        if candidate.shape != (self.model.nq,):
            raise ValueError(
                f"warm_start_qpos must have shape ({self.model.nq},), got {candidate.shape}"
            )
        if not np.all(np.isfinite(candidate)):
            raise ValueError("warm_start_qpos contains non-finite values")
        if not self._within_joint_limits(candidate):
            raise ValueError("warm_start_qpos violates UR5e joint limits")
        return candidate.copy()

    def _run_seed(
        self,
        seed: NDArray[np.float64],
        target_pose: mink.SE3,
    ) -> tuple[NDArray[np.float64], float, float, bool, float]:
        """Integrate one seed; return ``(qpos, pos_error, rot_error, converged, clearance)``."""
        self._configuration.update(seed)
        current = self._configuration.get_transform_frame_to_world(
            CAMERA_SITE_NAME, "site"
        )
        pos_error, rot_error = _pose_errors(current, target_pose)

        for _ in range(self.max_iters):
            try:
                velocity = mink.solve_ik(
                    self._configuration,
                    [self._frame_task, self._posture_task],
                    dt=self.dt,
                    solver="daqp",
                    damping=self.damping,
                    limits=self._limits,
                )
            except mink.MinkError:
                break

            next_qpos = self._configuration.integrate(velocity, self.dt)
            next_qpos = np.clip(next_qpos, self._q_lower, self._q_upper)
            self._configuration.update(next_qpos)

            current = self._configuration.get_transform_frame_to_world(
                CAMERA_SITE_NAME, "site"
            )
            pos_error, rot_error = _pose_errors(current, target_pose)
            if (
                pos_error <= self.position_tolerance_m
                and rot_error <= self.orientation_tolerance_rad
            ):
                candidate = self._configuration.q.copy()
                collision, clearance = self._measure_collision_clearance(candidate)
                if not collision and self._within_joint_limits(candidate):
                    return candidate, pos_error, rot_error, True, clearance
                break

        return self._configuration.q.copy(), pos_error, rot_error, False, 0.0

    def _solve_target(
        self,
        target_pose: mink.SE3,
        *,
        start_time: float,
        warm_start_qpos: NDArray[np.float64] | None = None,
    ) -> IKResult:
        target_position = target_pose.translation()
        self._frame_task.set_target(target_pose)

        if warm_start_qpos is not None:
            warm_collision, _ = self._measure_collision_clearance(warm_start_qpos)
            if not warm_collision:
                candidate, pos_error, rot_error, converged, clearance = self._run_seed(
                    warm_start_qpos,
                    target_pose,
                )
                if converged:
                    return IKResult(
                        converged=True,
                        qpos=tuple(float(value) for value in candidate),
                        pos_error_m=pos_error,
                        rot_error_rad=rot_error,
                        min_clearance_m=clearance,
                        collision_detected=False,
                        solve_time_ms=(time.perf_counter() - start_time) * 1000.0,
                    )

        best_qpos = self.home_qpos.copy()
        best_collision, best_clearance = self._home_clearance
        best_score = float("inf")

        for seed_index in range(len(self._SEED_JOINT_TEMPLATES)):
            seed = self._seed_for(target_position, seed_index)
            if not self._within_joint_limits(seed):
                seed = np.clip(seed, self._q_lower, self._q_upper)
            if seed_index > 0:
                seed_collision, _ = self._measure_collision_clearance(seed)
                if seed_collision:
                    continue

            final_qpos, pos_error, rot_error, converged, clearance = self._run_seed(
                seed,
                target_pose,
            )
            if converged:
                return IKResult(
                    converged=True,
                    qpos=tuple(float(value) for value in final_qpos),
                    pos_error_m=pos_error,
                    rot_error_rad=rot_error,
                    min_clearance_m=clearance,
                    collision_detected=False,
                    solve_time_ms=(time.perf_counter() - start_time) * 1000.0,
                )

            score = pos_error + 0.1 * rot_error
            if score < best_score and self._within_joint_limits(final_qpos):
                collision, clearance = self._measure_collision_clearance(final_qpos)
                if not collision:
                    best_qpos = final_qpos
                    best_collision = collision
                    best_clearance = clearance
                    best_score = score

        self._configuration.update(best_qpos)
        return self._rejected_result(
            best_qpos,
            start_time=start_time,
            target_pose=target_pose,
            collision_detected=best_collision,
            min_clearance_m=best_clearance,
        )

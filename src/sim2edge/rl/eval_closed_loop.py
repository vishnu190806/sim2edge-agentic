"""Single-process closed-loop MuJoCo EGL + Mink IK + TensorRT evaluation."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from stable_baselines3 import SAC

# MuJoCo must select EGL before the first renderer context is created.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402

from sim2edge.config import Settings  # noqa: E402
from sim2edge.perception.pipeline import System1PerceptionPipeline  # noqa: E402
from sim2edge.perception.trt_runner import current_process_vram_mb  # noqa: E402
from sim2edge.rl.state import (  # noqa: E402
    OBS_DIM,
    AnomalyEvidence,
    DefectEvidence,
    EpisodeBelief,
    ObservationBuilder,
    ObservationConfig,
    ObservationInputs,
    SphericalPoseState,
    ViewEvidence,
    angular_distance,
    apply_spherical_action,
    clamp_phi,
    clamp_radius,
    wrap_theta,
)
from sim2edge.sim.ik import (  # noqa: E402
    PHI_MIN,
    RADIUS_MIN_M,
    SphericalPose,
    UR5eMinkIKController,
)
from sim2edge.sim.renderer import InspectionRenderer  # noqa: E402
from sim2edge.sim.scene import (  # noqa: E402
    LightingConfig,
    apply_lighting_to_model,
    build_scene,
)
from sim2edge.sim.workpieces import sample_workpiece_config  # noqa: E402

PolicyName = Literal["static_top_down", "random_view", "fixed_4view_orbit", "sac_nbv"]
POLICY_NAMES: tuple[PolicyName, ...] = (
    "static_top_down",
    "random_view",
    "fixed_4view_orbit",
    "sac_nbv",
)
EVAL_SEED = 1000
EVAL_EPISODES = 100

# Real-scene workpiece configurations are deterministic and independent of the
# proxy training distribution and of the evaluation seed.
_WORKPIECE_SEED_BASE = 700_000
_WORKPIECE_LABELS: tuple[str, ...] = (
    "normal",
    "solder_bridge",
    "lifted_lead",
    "surface_scratch",
)

# Strong initial glare and low-elevation occlusion-side starting azimuths.
_OCCLUSION_THETA: dict[str, float] = {
    "normal": 0.0,
    "solder_bridge": math.pi / 2.0,
    "lifted_lead": -math.pi / 2.0,
    "surface_scratch": -math.pi / 2.0,
}
_STATIC_TOP_DOWN_POSE = SphericalPoseState(
    theta=0.0, phi=math.radians(80.0), r=0.34
)
_ORBIT_PHI = math.radians(55.0)
_ORBIT_RADIUS = 0.34


class EpisodeSpec(BaseModel):
    """One deterministic closed-loop evaluation episode."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(ge=0)
    defect_type: str
    initial_pose: tuple[float, float, float]
    lighting: LightingConfig


def _workpiece_configs() -> dict[str, Any]:
    configs: dict[str, Any] = {}
    for offset, label in enumerate(_WORKPIECE_LABELS):
        rng = np.random.default_rng(_WORKPIECE_SEED_BASE + offset)
        configs[label] = sample_workpiece_config(
            rng, defect_type=label  # type: ignore[arg-type]
        )
    return configs


def build_ablation_manifest(
    *,
    seed: int = EVAL_SEED,
    episodes: int = EVAL_EPISODES,
) -> list[EpisodeSpec]:
    """Create a balanced deterministic manifest of unseen closed-loop episodes."""
    if episodes < 4:
        raise ValueError("episodes must be at least 4 for balanced classes")
    rng = np.random.default_rng(seed)
    labels: list[str] = ["normal", "solder_bridge", "lifted_lead", "surface_scratch"]
    base, remainder = divmod(episodes, 4)
    population: list[str] = []
    for position, label in enumerate(labels):
        population.extend([label] * (base + (1 if position < remainder else 0)))
    rng.shuffle(population)

    manifest: list[EpisodeSpec] = []
    for index, label in enumerate(population):
        if label == "normal":
            theta = float(rng.uniform(0.0, 2.0 * math.pi))
            phi = float(rng.uniform(math.radians(45.0), math.radians(68.0)))
        else:
            theta = wrap_theta(
                _OCCLUSION_THETA[label] + float(rng.normal(0.0, math.radians(24.0)))
            )
            phi = float(rng.uniform(math.radians(43.0), math.radians(58.0)))
        radius = float(rng.uniform(0.27, 0.39))

        # Spotlights sit near the mirror reflection of the initial view, with
        # elevated intensity/specular so the first frame has real glare.
        azimuth_deg = (math.degrees(theta) + 180.0 + float(rng.normal(0.0, 12.0)))
        azimuth_deg = (azimuth_deg + 180.0) % 360.0 - 180.0
        elevation_deg = float(
            np.clip(
                math.degrees(phi) + float(rng.normal(0.0, 6.0)),
                18.0,
                84.0,
            )
        )
        lighting = LightingConfig(
            kind="spot",
            azimuth_deg=float(azimuth_deg),
            elevation_deg=elevation_deg,
            distance_m=float(rng.uniform(0.72, 1.0)),
            intensity=float(rng.uniform(0.55, 1.10)),
            specular_intensity=float(rng.uniform(2.0, 4.0)),
            color=(
                float(rng.uniform(0.96, 1.0)),
                float(rng.uniform(0.95, 1.0)),
                float(rng.uniform(0.92, 1.0)),
            ),
            spot_cutoff_deg=float(rng.uniform(52.0, 68.0)),
            spot_exponent=float(rng.uniform(1.5, 3.5)),
            fill_intensity=0.22,
            headlight_ambient=0.18,
            headlight_diffuse=0.10,
        )
        manifest.append(
            EpisodeSpec(
                index=index,
                defect_type=label,
                initial_pose=(theta, phi, radius),
                lighting=lighting,
            )
        )
    return manifest


def _joint_limits_ok(model: mujoco.MjModel, qpos: np.ndarray) -> bool:
    for joint_index in range(model.njnt):
        if not bool(model.jnt_limited[joint_index]):
            continue
        address = int(model.jnt_qposadr[joint_index])
        lower, upper = model.jnt_range[joint_index]
        value = float(qpos[address])
        if value < float(lower) - 1e-9 or value > float(upper) + 1e-9:
            return False
    return True


def _to_pose_state(pose: SphericalPose) -> SphericalPoseState:
    return SphericalPoseState(theta=pose.theta, phi=pose.phi, r=pose.r)


def _to_spherical_pose(pose: SphericalPoseState) -> SphericalPose:
    return SphericalPose(
        theta=wrap_theta(pose.theta),
        phi=clamp_phi(pose.phi),
        r=clamp_radius(pose.r),
    )


@dataclass(slots=True)
class ClosedLoopState:
    observation: np.ndarray
    done: bool
    route: str
    decision: str | None
    views: int
    glare_ratio: float
    pose: SphericalPoseState


@dataclass(slots=True)
class ClosedLoopStep:
    observation: np.ndarray
    done: bool
    route: str | None
    decision: str | None
    views: int
    glare_ratio: float
    pose: SphericalPoseState
    accepted: bool
    angular_travel: float
    timings_ms: dict[str, float]


class ClosedLoopInspectionEnv:
    """Reusable single-process real inspection environment for all policies."""

    def __init__(
        self,
        *,
        cold_dir: str | Path | None = None,
        pipeline: System1PerceptionPipeline | None = None,
        observation_config: ObservationConfig | None = None,
        scene_seed: int = EVAL_SEED,
    ) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        self.cold_dir = (
            Path(cold_dir).expanduser().resolve()
            if cold_dir is not None
            else Settings().cold_dir
        )
        self.observation_config = observation_config or ObservationConfig()
        self.builder = ObservationBuilder(self.observation_config)
        self.belief = EpisodeBelief(
            max_steps=self.observation_config.max_steps,
            router_config=self.observation_config.router,
            observation_config=self.observation_config,
        )
        self._owns_pipeline = pipeline is None
        self.pipeline = pipeline or System1PerceptionPipeline(cold_dir=self.cold_dir)
        del scene_seed  # retained for API symmetry; scene models are fixed cold assets.

        self._workpieces = _workpiece_configs()
        self._scenes: dict[str, Any] = {}
        self._controllers: dict[str, UR5eMinkIKController] = {}
        self._renderer: InspectionRenderer | None = None
        self._renderer_key: str | None = None

        self.episode: EpisodeSpec | None = None
        self.pose = SphericalPoseState(theta=0.0, phi=PHI_MIN, r=RADIUS_MIN_M)
        self.qpos: np.ndarray | None = None
        self._last_view: ViewEvidence | None = None
        self._observation = np.zeros(OBS_DIM, dtype=np.float32)
        self._done = True
        self._decision: str | None = None
        self._views = 0
        self._glare = 0.0
        self._total_angular_travel = 0.0
        self._collisions = 0
        self._joint_violations = 0
        self._ik_rejections = 0
        self._ik_rejections_this_episode = 0

    # ------------------------------------------------------------------ assets
    def _ensure_scene(self, defect_type: str) -> None:
        if defect_type in self._scenes:
            return
        workpiece = self._workpieces[defect_type]
        scene = build_scene(workpiece=workpiece)
        self._scenes[defect_type] = scene
        self._controllers[defect_type] = UR5eMinkIKController(
            scene.model,
            roi_centroid=scene.roi_centroid,
        )

    def _ensure_renderer(self, defect_type: str) -> InspectionRenderer:
        scene = self._scenes[defect_type]
        if self._renderer is not None and self._renderer_key == defect_type:
            return self._renderer
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
            self._renderer_key = None
        self._renderer = InspectionRenderer(
            scene.model,
            roi_geom_names=scene.roi_geom_names,
            width=512,
            height=512,
        )
        self._renderer_key = defect_type
        return self._renderer

    # --------------------------------------------------------------- lifecycle
    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
            self._renderer_key = None
        if self._owns_pipeline:
            self.pipeline.close()

    def reset(
        self,
        episode: EpisodeSpec,
        *,
        initial_pose: SphericalPoseState | None = None,
    ) -> ClosedLoopState:
        self.episode = episode
        self._ensure_scene(episode.defect_type)
        scene = self._scenes[episode.defect_type]
        controller = self._controllers[episode.defect_type]
        renderer = self._ensure_renderer(episode.defect_type)
        apply_lighting_to_model(scene.model, episode.lighting, scene.roi_centroid)

        requested = initial_pose
        if requested is None:
            theta, phi, radius = episode.initial_pose
            requested = SphericalPoseState(theta=theta, phi=phi, r=radius)

        solve_started = time.perf_counter()
        accepted_pose: SphericalPoseState | None = None
        result = None
        for attempt in range(32):
            if attempt == 0:
                candidate = requested
            else:
                # Deterministic nearby fallback for the rare unreachable start.
                candidate = SphericalPoseState(
                    theta=wrap_theta(requested.theta + 0.23 * attempt),
                    phi=clamp_phi(
                        requested.phi + 0.07 * ((attempt % 5) - 2) * 0.5
                    ),
                    r=clamp_radius(
                        requested.r + 0.025 * ((attempt % 3) - 1)
                    ),
                )
            result = controller.solve_spherical(
                _to_spherical_pose(candidate), warm_start_qpos=None
            )
            if result.converged and not result.collision_detected:
                accepted_pose = candidate
                break
        if result is None or accepted_pose is None or not result.converged:
            raise RuntimeError(
                f"Could not find a collision-free initial pose for episode {episode.index}"
            )
        ik_ms = (time.perf_counter() - solve_started) * 1000.0
        self.pose = accepted_pose
        self.qpos = np.asarray(result.qpos, dtype=np.float64)
        if not _joint_limits_ok(scene.model, self.qpos):
            self._joint_violations += 1
            raise RuntimeError("Initial IK solution violates UR5e joint limits")

        self._total_angular_travel = 0.0
        self._ik_rejections_this_episode = 0
        self._collisions = 0
        self._joint_violations = 0
        self._ik_rejections = 0
        self._done = False
        self._decision = None
        self._last_view = None
        self.belief.reset(self.pose)

        view, render_ms, trt_ms, glare = self._inspect_current(
            renderer, started_ik_ms=ik_ms
        )
        self._last_view = view
        route, done = self.belief.add_view(view)
        self._done = done
        self._decision = self.belief.final_decision
        self._views = self.belief.view_count
        self._glare = glare
        self._observation = self._build_observation(view)
        self._last_timings = {
            "ik_ms": ik_ms,
            "render_ms": render_ms,
            "trt_ms": trt_ms,
        }
        del scene
        return ClosedLoopState(
            observation=self._observation.copy(),
            done=self._done,
            route=route,
            decision=self._decision,
            views=self._views,
            glare_ratio=self._glare,
            pose=self.pose,
        )

    def _inspect_current(
        self,
        renderer: InspectionRenderer,
        *,
        started_ik_ms: float | None = None,
    ) -> tuple[ViewEvidence, float, float, float]:
        if self.qpos is None:
            raise RuntimeError("Environment is not initialized")
        del started_ik_ms
        render_started = time.perf_counter()
        observation = renderer.capture(self.qpos)
        render_ms = (time.perf_counter() - render_started) * 1000.0
        trt_started = time.perf_counter()
        perception = self.pipeline.inspect_frame(
            observation.frame, glare_ratio=observation.glare_ratio
        )
        # inspect_frame synchronizes CUDA internally; wall time matches device work.
        trt_ms = (time.perf_counter() - trt_started) * 1000.0
        anomaly = perception.anomaly
        has_defect = perception.defect_confidence > 0.0
        view = ViewEvidence(
            pose=self.pose,
            anomaly=AnomalyEvidence(
                score=float(anomaly.anomaly_score),
                peak_score=float(anomaly.peak_score),
                peak_xy=(
                    float(anomaly.peak_xy_norm[0]),
                    float(anomaly.peak_xy_norm[1]),
                ),
                map_mean=float(anomaly.map_mean),
                high_anomaly_area_ratio=float(anomaly.high_anomaly_area_ratio),
                threshold=float(anomaly.threshold),
            ),
            glare_ratio=float(observation.glare_ratio),
            defect=DefectEvidence(
                confidence=float(perception.defect_confidence),
                class_margin=float(perception.class_margin),
                has_defect=bool(has_defect),
            ),
            prev_action=(
                self._last_view.prev_action
                if self._last_view is not None
                else (0.0, 0.0, 0.0)
            ),
        )
        return view, float(render_ms), float(trt_ms), float(observation.glare_ratio)

    def _build_observation(self, view: ViewEvidence) -> np.ndarray:
        prev_glare = (
            self._last_view.glare_ratio
            if self._last_view is not None
            else view.glare_ratio
        )
        steps_left = max(0, self.belief.max_steps - self.belief.view_count)
        return self.builder.build(
            ObservationInputs(
                pose=view.pose,
                anomaly=view.anomaly,
                glare_ratio=view.glare_ratio,
                prev_glare_ratio=prev_glare,
                sector_visits=tuple(self.belief.sector_visits),
                defect=view.defect,
                steps_left=steps_left,
                prev_action=view.prev_action,
            )
        )

    def _execute_target(
        self,
        target: SphericalPoseState,
        *,
        action_for_obs: tuple[float, float, float],
    ) -> ClosedLoopStep:
        if self._done:
            raise RuntimeError("Cannot step a finished episode")
        if self.episode is None or self.qpos is None:
            raise RuntimeError("Environment is not initialized")
        scene = self._scenes[self.episode.defect_type]
        controller = self._controllers[self.episode.defect_type]
        renderer = self._ensure_renderer(self.episode.defect_type)
        previous_view = self._last_view
        previous_pose = self.pose
        assert previous_view is not None

        ik_started = time.perf_counter()
        result = controller.solve_spherical(
            _to_spherical_pose(target),
            warm_start_qpos=self.qpos,
        )
        ik_ms = (time.perf_counter() - ik_started) * 1000.0
        candidate_qpos = np.asarray(result.qpos, dtype=np.float64)
        joint_ok = _joint_limits_ok(scene.model, candidate_qpos)
        collision, _ = controller._measure_collision_clearance(candidate_qpos)
        if not result.converged or result.collision_detected or collision or not joint_ok:
            # The target is never executed: the arm holds its last safe pose.
            self._ik_rejections += 1
            self._ik_rejections_this_episode += 1
            decision = self.belief.finalize()
            self._done = True
            self._decision = decision
            self._views = self.belief.view_count
            return ClosedLoopStep(
                observation=self._observation.copy(),
                done=True,
                route=None,
                decision=decision,
                views=self._views,
                glare_ratio=self._glare,
                pose=self.pose,
                accepted=False,
                angular_travel=0.0,
                timings_ms={
                    "ik_ms": ik_ms,
                    "render_ms": 0.0,
                    "trt_ms": 0.0,
                },
            )

        angular_travel = angular_distance(previous_pose, target)
        self._total_angular_travel += angular_travel
        self.pose = target
        self.qpos = candidate_qpos

        # Build the pending view with the applied action recorded.
        render_started = time.perf_counter()
        observation = renderer.capture(self.qpos)
        render_ms = (time.perf_counter() - render_started) * 1000.0
        trt_started = time.perf_counter()
        perception = self.pipeline.inspect_frame(
            observation.frame, glare_ratio=observation.glare_ratio
        )
        trt_ms = (time.perf_counter() - trt_started) * 1000.0
        anomaly = perception.anomaly
        view = ViewEvidence(
            pose=self.pose,
            anomaly=AnomalyEvidence(
                score=float(anomaly.anomaly_score),
                peak_score=float(anomaly.peak_score),
                peak_xy=(
                    float(anomaly.peak_xy_norm[0]),
                    float(anomaly.peak_xy_norm[1]),
                ),
                map_mean=float(anomaly.map_mean),
                high_anomaly_area_ratio=float(anomaly.high_anomaly_area_ratio),
                threshold=float(anomaly.threshold),
            ),
            glare_ratio=float(observation.glare_ratio),
            defect=DefectEvidence(
                confidence=float(perception.defect_confidence),
                class_margin=float(perception.class_margin),
                has_defect=bool(perception.defect_confidence > 0.0),
            ),
            prev_action=action_for_obs,
        )
        self._last_view = view
        route, done = self.belief.add_view(view)
        self._done = done
        self._decision = self.belief.final_decision
        self._views = self.belief.view_count
        self._glare = float(observation.glare_ratio)
        self._observation = self._build_observation(view)
        return ClosedLoopStep(
            observation=self._observation.copy(),
            done=self._done,
            route=route,
            decision=self._decision,
            views=self._views,
            glare_ratio=self._glare,
            pose=self.pose,
            accepted=True,
            angular_travel=float(angular_travel),
            timings_ms={
                "ik_ms": float(ik_ms),
                "render_ms": float(render_ms),
                "trt_ms": float(trt_ms),
            },
        )

    def step(self, action: np.ndarray | list[float]) -> ClosedLoopStep:
        target = apply_spherical_action(self.pose, action)
        values = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        return self._execute_target(
            target,
            action_for_obs=(float(values[0]), float(values[1]), float(values[2])),
        )

    def step_to_pose(
        self,
        target: SphericalPoseState,
        *,
        prev_action: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> ClosedLoopStep:
        return self._execute_target(target, action_for_obs=prev_action)

    def finalize(self) -> str:
        decision = self.belief.finalize()
        self._done = True
        self._decision = decision
        return decision

    @property
    def done(self) -> bool:
        return self._done

    @property
    def decision(self) -> str | None:
        return self._decision

    @property
    def views(self) -> int:
        return self._views

    @property
    def glare_ratio(self) -> float:
        return self._glare

    @property
    def total_angular_travel(self) -> float:
        return self._total_angular_travel

    @property
    def collision_count(self) -> int:
        return self._collisions

    @property
    def joint_violation_count(self) -> int:
        return self._joint_violations

    @property
    def ik_rejection_count(self) -> int:
        return self._ik_rejections

    @property
    def initial_timings_ms(self) -> dict[str, float]:
        return dict(self._last_timings)


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "count": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
        "mean_ms": float(np.mean(array)),
        "count": int(array.size),
    }


def summarize_latency(records: list[dict[str, float]]) -> dict[str, Any]:
    keys = ("ik", "render", "dual_trt", "policy", "total")
    return {
        key: _percentiles([float(record[f"{key}_ms"]) for record in records])
        for key in keys
    }


def _record_timings(
    records: list[dict[str, float]],
    timings: dict[str, float],
    policy_ms: float = 0.0,
) -> None:
    ik = float(timings.get("ik_ms", 0.0))
    render = float(timings.get("render_ms", 0.0))
    trt = float(timings.get("trt_ms", 0.0))
    records.append(
        {
            "ik_ms": ik,
            "render_ms": render,
            "dual_trt_ms": trt,
            "policy_ms": float(policy_ms),
            "total_ms": ik + render + trt + float(policy_ms),
        }
    )


def _run_static_top_down(
    env: ClosedLoopInspectionEnv,
    episode: EpisodeSpec,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    latency: list[dict[str, float]] = []
    state = env.reset(episode, initial_pose=_STATIC_TOP_DOWN_POSE)
    _record_timings(latency, env.initial_timings_ms, 0.0)
    peak_vram = current_process_vram_mb()
    if not state.done:
        env.finalize()
    peak_vram = max(peak_vram, current_process_vram_mb())
    return latency, {
        "collisions": env.collision_count,
        "joint_violations": env.joint_violation_count,
        "ik_rejections": env.ik_rejection_count,
        "peak_vram_mb": peak_vram,
    }


def _run_orbit(
    env: ClosedLoopInspectionEnv,
    episode: EpisodeSpec,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    latency: list[dict[str, float]] = []
    start = SphericalPoseState(theta=0.0, phi=_ORBIT_PHI, r=_ORBIT_RADIUS)
    state = env.reset(episode, initial_pose=start)
    _record_timings(latency, env.initial_timings_ms, 0.0)
    peak_vram = current_process_vram_mb()
    for quadrant in range(1, 4):
        if state.done:
            break
        target = SphericalPoseState(
            theta=wrap_theta(quadrant * math.pi / 2.0),
            phi=_ORBIT_PHI,
            r=_ORBIT_RADIUS,
        )
        result = env.step_to_pose(target)
        _record_timings(latency, result.timings_ms, 0.0)
        state = ClosedLoopState(
            observation=result.observation,
            done=result.done,
            route=result.route or "NBV_RESCAN",
            decision=result.decision,
            views=result.views,
            glare_ratio=result.glare_ratio,
            pose=result.pose,
        )
        peak_vram = max(peak_vram, current_process_vram_mb())
    if not env.done:
        env.finalize()
    return latency, {
        "collisions": env.collision_count,
        "joint_violations": env.joint_violation_count,
        "ik_rejections": env.ik_rejection_count,
        "peak_vram_mb": peak_vram,
    }


def _run_random(
    env: ClosedLoopInspectionEnv,
    episode: EpisodeSpec,
    *,
    seed: int,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    rng = np.random.default_rng(seed + episode.index)
    latency: list[dict[str, float]] = []
    state = env.reset(episode)
    _record_timings(latency, env.initial_timings_ms, 0.0)
    peak_vram = current_process_vram_mb()
    while not state.done:
        started = time.perf_counter()
        action = rng.uniform(-1.0, 1.0, size=3).astype(np.float32)
        policy_ms = (time.perf_counter() - started) * 1000.0
        result = env.step(action)
        _record_timings(latency, result.timings_ms, policy_ms)
        state = ClosedLoopState(
            observation=result.observation,
            done=result.done,
            route=result.route or "NBV_RESCAN",
            decision=result.decision,
            views=result.views,
            glare_ratio=result.glare_ratio,
            pose=result.pose,
        )
        peak_vram = max(peak_vram, current_process_vram_mb())
    return latency, {
        "collisions": env.collision_count,
        "joint_violations": env.joint_violation_count,
        "ik_rejections": env.ik_rejection_count,
        "peak_vram_mb": peak_vram,
    }


def _run_sac(
    env: ClosedLoopInspectionEnv,
    episode: EpisodeSpec,
    *,
    model: SAC,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    latency: list[dict[str, float]] = []
    state = env.reset(episode)
    _record_timings(latency, env.initial_timings_ms, 0.0)
    peak_vram = current_process_vram_mb()
    while not state.done:
        started = time.perf_counter()
        action, _ = model.predict(state.observation, deterministic=True)
        policy_ms = (time.perf_counter() - started) * 1000.0
        result = env.step(action)
        _record_timings(latency, result.timings_ms, policy_ms)
        state = ClosedLoopState(
            observation=result.observation,
            done=result.done,
            route=result.route or "NBV_RESCAN",
            decision=result.decision,
            views=result.views,
            glare_ratio=result.glare_ratio,
            pose=result.pose,
        )
        peak_vram = max(peak_vram, current_process_vram_mb())
    return latency, {
        "collisions": env.collision_count,
        "joint_violations": env.joint_violation_count,
        "ik_rejections": env.ik_rejection_count,
        "peak_vram_mb": peak_vram,
    }


def _aggregate_policy(
    episodes: list[EpisodeSpec],
    outcomes: list[dict[str, Any]],
    latency_records: list[dict[str, float]],
    peak_vram_mb: float,
    collisions: int,
    joint_violations: int,
    ik_rejections: int,
) -> dict[str, Any]:
    defect_total = sum(1 for episode in episodes if episode.defect_type != "normal")
    normal_total = len(episodes) - defect_total
    true_positive = 0
    false_calls = 0
    correct = 0
    for episode, outcome in zip(episodes, outcomes, strict=True):
        called = outcome["decision"] == "ESCALATE_AGENT"
        is_defect = episode.defect_type != "normal"
        if is_defect and called:
            true_positive += 1
        if not is_defect and called:
            false_calls += 1
        correct += int(called == is_defect)
    total = max(1, len(episodes))
    return {
        "num_episodes": len(episodes),
        "num_defect": defect_total,
        "num_normal": normal_total,
        "defect_recall": true_positive / defect_total if defect_total else 0.0,
        "false_call_rate": false_calls / normal_total if normal_total else 0.0,
        "accuracy": correct / total,
        "mean_views": float(np.mean([item["views"] for item in outcomes])),
        "mean_angular_travel_rad": float(
            np.mean([item["angular_travel_rad"] for item in outcomes])
        ),
        "mean_final_glare_ratio": float(
            np.mean([item["final_glare_ratio"] for item in outcomes])
        ),
        "collisions": int(collisions),
        "joint_limit_violations": int(joint_violations),
        "ik_rejections": int(ik_rejections),
        "peak_vram_mb": float(peak_vram_mb),
        "latency_ms": summarize_latency(latency_records),
        "episodes": outcomes,
    }


def run_ablation(
    *,
    seed: int = EVAL_SEED,
    episodes: int = EVAL_EPISODES,
    cold_dir: str | Path | None = None,
    sac_model_path: str | Path | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run all four policies on the same deterministic closed-loop manifest."""
    cold_root = (
        Path(cold_dir).expanduser().resolve()
        if cold_dir is not None
        else Settings().cold_dir
    )
    sac_path = (
        Path(sac_model_path).expanduser().resolve()
        if sac_model_path is not None
        else cold_root / "models" / "nbv_sac" / "best_sac.zip"
    )
    if not sac_path.is_file():
        raise FileNotFoundError(f"SAC policy checkpoint not found: {sac_path}")
    model = SAC.load(sac_path, device="cpu")
    manifest = build_ablation_manifest(seed=seed, episodes=episodes)

    env = ClosedLoopInspectionEnv(cold_dir=cold_root)
    policy_reports: dict[str, Any] = {}
    try:
        for policy in POLICY_NAMES:
            outcomes: list[dict[str, Any]] = []
            latency_records: list[dict[str, float]] = []
            collisions = 0
            joint_violations = 0
            ik_rejections = 0
            peak_vram = 0.0
            # Group scene switches per defect class to keep one renderer alive.
            ordered = sorted(manifest, key=lambda item: item.defect_type)
            for episode in ordered:
                if policy == "static_top_down":
                    latency, safety = _run_static_top_down(env, episode)
                elif policy == "random_view":
                    latency, safety = _run_random(env, episode, seed=seed)
                elif policy == "fixed_4view_orbit":
                    latency, safety = _run_orbit(env, episode)
                else:
                    latency, safety = _run_sac(env, episode, model=model)
                latency_records.extend(latency)
                collisions += int(safety["collisions"])
                joint_violations += int(safety["joint_violations"])
                ik_rejections += int(safety["ik_rejections"])
                peak_vram = max(peak_vram, float(safety["peak_vram_mb"]))
                outcomes.append(
                    {
                        "index": episode.index,
                        "defect_type": episode.defect_type,
                        "decision": env.decision,
                        "views": env.views,
                        "angular_travel_rad": float(env.total_angular_travel),
                        "final_glare_ratio": float(env.glare_ratio),
                    }
                )
            # Restore original manifest ordering for per-episode reporting.
            by_index = {item["index"]: item for item in outcomes}
            ordered_outcomes = [by_index[item.index] for item in manifest]
            policy_reports[policy] = _aggregate_policy(
                manifest,
                ordered_outcomes,
                latency_records,
                max(peak_vram, current_process_vram_mb()),
                collisions,
                joint_violations,
                ik_rejections,
            )
    finally:
        env.close()

    report = {
        "evaluation_seed": int(seed),
        "num_episodes": int(episodes),
        "class_balance": {
            label: sum(1 for item in manifest if item.defect_type == label)
            for label in _WORKPIECE_LABELS
        },
        "max_steps": env.belief.max_steps,
        "observation_config": env.observation_config.to_metadata(),
        "sac_model": str(sac_path),
        "policies": policy_reports,
    }
    destination = (
        Path(out_path).expanduser().resolve()
        if out_path is not None
        else cold_root / "models" / "nbv_sac" / "ablation_report.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(destination)
    return report


def format_ablation_table(report: dict[str, Any]) -> list[str]:
    lines = [
        "| Policy | Recall | False Call | Accuracy | Views | "
        "Angular Travel (rad) | Final Glare | Collisions | Joint Viol. | "
        "IK Rej. | Peak VRAM (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for policy in POLICY_NAMES:
        metrics = report["policies"][policy]
        lines.append(
            f"| {policy} | {metrics['defect_recall']:.3f} | "
            f"{metrics['false_call_rate']:.3f} | {metrics['accuracy']:.3f} | "
            f"{metrics['mean_views']:.2f} | {metrics['mean_angular_travel_rad']:.3f} | "
            f"{metrics['mean_final_glare_ratio']:.3f} | {metrics['collisions']} | "
            f"{metrics['joint_limit_violations']} | {metrics['ik_rejections']} | "
            f"{metrics['peak_vram_mb']:.1f} |"
        )
    lines.extend(
        [
            "",
            "| Policy | Phase | p50 (ms) | p95 (ms) |",
            "|---|---|---:|---:|",
        ]
    )
    for policy in POLICY_NAMES:
        latency = report["policies"][policy]["latency_ms"]
        for phase, label in (
            ("ik", "Mink IK"),
            ("render", "EGL render"),
            ("dual_trt", "Dual TensorRT"),
            ("policy", "SAC policy"),
            ("total", "Total step"),
        ):
            entry = latency[phase]
            lines.append(
                f"| {policy} | {label} | {entry['p50_ms']:.3f} | {entry['p95_ms']:.3f} |"
            )
    return lines


__all__ = [
    "ClosedLoopInspectionEnv",
    "ClosedLoopState",
    "ClosedLoopStep",
    "EpisodeSpec",
    "EVAL_EPISODES",
    "EVAL_SEED",
    "POLICY_NAMES",
    "PolicyName",
    "build_ablation_manifest",
    "format_ablation_table",
    "run_ablation",
    "summarize_latency",
]

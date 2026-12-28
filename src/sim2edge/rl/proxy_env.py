"""Fast CPU analytic-visibility Gymnasium proxy for active-vision SAC training.

No MuJoCo or EGL context is created here. Geometry mirrors the spherical
inspection envelope and the Blinn-Phong specular setup of the real workcell so
policies can be trained quickly on CPU and deployed in the single-process
MuJoCo/TensorRT evaluator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim2edge.rl.state import (
    MAX_D_PHI,
    MAX_D_R,
    MAX_D_THETA,
    OBS_DIM,
    AnomalyEvidence,
    DefectEvidence,
    EpisodeBelief,
    ObservationBuilder,
    ObservationConfig,
    ObservationInputs,
    SphericalPoseState,
    ViewEvidence,
    apply_spherical_action,
    observation_high,
    observation_low,
    sector_index,
    spherical_to_cartesian,
    wrap_theta,
)
from sim2edge.sim.ik import PHI_MAX, PHI_MIN, RADIUS_MAX_M, RADIUS_MIN_M

TruthLabel = Literal["normal", "solder_bridge", "lifted_lead", "surface_scratch"]
TRUTH_LABELS: tuple[TruthLabel, ...] = (
    "normal",
    "solder_bridge",
    "lifted_lead",
    "surface_scratch",
)
DEFECT_LABELS: tuple[TruthLabel, ...] = (
    "solder_bridge",
    "lifted_lead",
    "surface_scratch",
)

# IC packages in ROI-relative metres (x, y, z); the PCB top is at z = 0.
_IC_BOXES: tuple[tuple[np.ndarray, np.ndarray], ...] = (
    (np.array([-0.036, -0.009, -0.002]), np.array([0.006, 0.021, 0.007])),
    (np.array([0.027, -0.030, -0.002]), np.array([0.053, -0.010, 0.006])),
)
_NOISE_FLOOR = 0.25
_ESCALATE_CONFIDENCE = 0.75
_MIN_CLASS_MARGIN = 0.15


@dataclass(frozen=True, slots=True)
class RewardConfig:
    w_info: float = 1.0
    w_glare: float = 1.2
    w_cov: float = 0.20
    w_move: float = 0.12
    w_step: float = 0.04
    terminal_correct: float = 1.5
    terminal_incorrect: float = 1.5
    terminal_glare: float = 0.25
    terminal_efficiency: float = 0.25

    def to_metadata(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class _Lighting:
    azimuth: float
    elevation: float
    specular_strength: float
    shininess: float


@dataclass(frozen=True, slots=True)
class _HiddenDefect:
    label: TruthLabel
    xy: tuple[float, float]
    ideal_theta: float
    ideal_phi: float

    @property
    def is_defect(self) -> bool:
        return self.label != "normal"


def _segment_intersects_aabb(
    start: np.ndarray,
    end: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> bool:
    direction = end - start
    t_min = 0.02
    t_max = 0.98
    for axis in range(3):
        component = float(direction[axis])
        if abs(component) < 1e-12:
            if start[axis] < lower[axis] or start[axis] > upper[axis]:
                return False
            continue
        t1 = (float(lower[axis]) - float(start[axis])) / component
        t2 = (float(upper[axis]) - float(start[axis])) / component
        if t1 > t2:
            t1, t2 = t2, t1
        t_min = max(t_min, t1)
        t_max = min(t_max, t2)
        if t_min > t_max:
            return False
    return True


def _is_occluded(pose: SphericalPoseState, defect: _HiddenDefect) -> bool:
    direction = spherical_to_cartesian(pose)
    start = np.array([defect.xy[0], defect.xy[1], 0.0], dtype=np.float64)
    end = direction * pose.r
    return any(
        _segment_intersects_aabb(start, end, lower, upper)
        for lower, upper in _IC_BOXES
    )


def _specular_glare(pose: SphericalPoseState, lighting: _Lighting) -> float:
    azimuth = lighting.azimuth
    elevation = lighting.elevation
    to_light = np.array(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ],
        dtype=np.float64,
    )
    to_camera = spherical_to_cartesian(pose)
    half = to_light + to_camera
    norm = float(np.linalg.norm(half))
    if norm < 1e-9:
        return 0.0
    half /= norm
    cos_normal = max(0.0, float(half[2]))
    specular = lighting.specular_strength * cos_normal**lighting.shininess
    return min(1.0, max(0.0, 0.45 * specular))


def _angle_difference(first: float, second: float) -> float:
    return (first - second + math.pi) % (2.0 * math.pi) - math.pi


def _align_gaussian(delta: float, sigma: float) -> float:
    return math.exp(-0.5 * (delta / sigma) ** 2)


class ActiveVisionProxyEnv(gym.Env[Any, Any]):
    """CPU analytic next-best-view environment with the shared 24-dim state."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        observation_config: ObservationConfig | None = None,
        reward_config: RewardConfig | None = None,
        max_steps: int | None = None,
    ) -> None:
        super().__init__()
        base_config = observation_config or ObservationConfig()
        if max_steps is not None:
            base_config = base_config.model_copy(update={"max_steps": int(max_steps)})
        self.observation_config = base_config
        self.reward_config = reward_config or RewardConfig()
        self.max_steps = self.observation_config.max_steps
        self.builder = ObservationBuilder(self.observation_config)
        self.belief = EpisodeBelief(
            max_steps=self.max_steps,
            router_config=self.observation_config.router,
            observation_config=self.observation_config,
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=observation_low(),
            high=observation_high(),
            shape=(OBS_DIM,),
            dtype=np.float32,
        )
        self._pose = SphericalPoseState(theta=0.0, phi=PHI_MIN, r=RADIUS_MIN_M)
        self._defect = _HiddenDefect("normal", (0.0, 0.0), 0.0, 0.5)
        self._lighting = _Lighting(0.0, 0.5, 2.0, 80.0)
        self._last_view: ViewEvidence | None = None
        self._done = True
        self._episode_steps = 0

    def _sample_defect(self, rng: np.random.Generator) -> _HiddenDefect:
        label: TruthLabel = str(rng.choice(TRUTH_LABELS))  # type: ignore[assignment]
        if label == "normal":
            return _HiddenDefect(label, (0.0, 0.0), 0.0, 0.5)
        if label == "solder_bridge":
            x = float(rng.uniform(-0.032, 0.032))
            y = float(rng.uniform(-0.050, -0.035))
            ideal_phi = 0.95
        elif label == "lifted_lead":
            x = float(rng.uniform(0.035, 0.052))
            y = float(rng.uniform(-0.004, 0.016))
            ideal_phi = 1.00
        else:
            x = float(rng.uniform(-0.045, 0.045))
            y = float(rng.uniform(0.030, 0.046))
            ideal_phi = 1.10
        ideal_theta = wrap_theta(math.atan2(y, x) + float(rng.normal(0.0, 0.15)))
        return _HiddenDefect(label, (x, y), ideal_theta, ideal_phi)

    def _sample_episode(
        self,
        rng: np.random.Generator,
    ) -> tuple[SphericalPoseState, _HiddenDefect, _Lighting]:
        defect = self._sample_defect(rng)
        if defect.is_defect and float(rng.random()) < 0.65:
            # Start on the far side of the IC package with a low elevation.
            theta = wrap_theta(defect.ideal_theta + math.pi + float(rng.normal(0.0, 0.35)))
            phi = min(PHI_MAX, max(PHI_MIN, float(rng.uniform(0.44, 0.72))))
        else:
            theta = float(rng.uniform(0.0, 2.0 * math.pi))
            phi = float(rng.uniform(PHI_MIN, PHI_MAX))
        radius = float(rng.uniform(0.25, RADIUS_MAX_M))
        pose = SphericalPoseState(theta=theta, phi=phi, r=radius)

        strength = float(rng.uniform(1.8, 3.2))
        shininess = float(rng.uniform(70.0, 110.0))
        if float(rng.random()) < 0.85:
            # Align the key light with the camera's mirror reflection so the
            # initial view starts inside (or near) the specular lobe.
            azimuth = wrap_theta(theta + math.pi + float(rng.normal(0.0, 0.12)))
            elevation = min(
                math.radians(85.0),
                max(
                    math.radians(15.0),
                    phi + float(rng.normal(0.0, 0.07)),
                ),
            )
        else:
            azimuth = float(rng.uniform(-math.pi, math.pi))
            elevation = float(rng.uniform(math.radians(18.0), math.radians(82.0)))
        lighting = _Lighting(azimuth, elevation, strength, shininess)
        return pose, defect, lighting

    def _defect_visibility(
        self,
        pose: SphericalPoseState,
        glare: float,
    ) -> tuple[float, bool]:
        if not self._defect.is_defect:
            return 0.0, False
        occluded = _is_occluded(pose, self._defect)
        theta_align = _align_gaussian(
            _angle_difference(pose.theta, self._defect.ideal_theta), 0.85
        )
        phi_align = _align_gaussian(pose.phi - self._defect.ideal_phi, 0.38)
        framing = 0.15 + 0.85 * theta_align * phi_align
        line_of_sight = 0.04 if occluded else 1.0
        glare_penalty = max(0.05, 1.0 - 0.92 * glare)
        return min(1.0, max(0.0, framing * line_of_sight * glare_penalty)), occluded

    def _generate_view(
        self,
        pose: SphericalPoseState,
        *,
        rng: np.random.Generator,
        prev_action: tuple[float, float, float],
    ) -> ViewEvidence:
        glare = _specular_glare(pose, self._lighting)
        visibility, _ = self._defect_visibility(pose, glare)
        threshold = self.observation_config.router.glare_threshold

        if self._defect.is_defect:
            score = 0.060 + 0.112 * visibility + float(rng.normal(0.0, 0.013))
            score = min(1.0, max(0.0, score))
            peak = min(1.0, max(score, score + abs(float(rng.normal(0.0, 0.004)))))
            confidence = 0.08 + 0.88 * visibility + float(rng.normal(0.0, 0.035))
            confidence = min(1.0, max(0.0, confidence))
            if confidence < _NOISE_FLOOR or visibility < 0.12:
                has_defect = False
                confidence = min(confidence, _NOISE_FLOOR - 0.01)
                margin = 0.0
            else:
                has_defect = True
                runner_up = min(confidence, 0.05 + 0.18 * (1.0 - visibility))
                margin = min(1.0, max(0.0, confidence - runner_up))
            peak_xy = self._project_defect(pose)
            map_mean = min(1.0, max(0.0, 0.30 * score + float(rng.normal(0.0, 0.002))))
            area = min(
                1.0,
                max(0.0, 0.055 * visibility * min(2.0, score / max(threshold, 1e-6))),
            )
        else:
            score = 0.066 + float(rng.normal(0.0, 0.017))
            score = min(1.0, max(0.0, score))
            peak = min(1.0, max(score, score + abs(float(rng.normal(0.0, 0.006)))))
            confidence = min(0.22, max(0.0, float(rng.normal(0.06, 0.04))))
            has_defect = False
            margin = 0.0
            peak_xy = (
                float(rng.uniform(0.15, 0.85)),
                float(rng.uniform(0.15, 0.85)),
            )
            map_mean = min(1.0, max(0.0, 0.30 * score + float(rng.normal(0.0, 0.002))))
            area = min(1.0, max(0.0, 0.010 * max(0.0, score / max(threshold, 1e-6))))

        return ViewEvidence(
            pose=pose,
            anomaly=AnomalyEvidence(
                score=float(score),
                peak_score=float(peak),
                peak_xy=peak_xy,
                map_mean=float(map_mean),
                high_anomaly_area_ratio=float(area),
                threshold=threshold,
            ),
            glare_ratio=float(glare),
            defect=DefectEvidence(
                confidence=float(confidence),
                class_margin=float(margin),
                has_defect=bool(has_defect),
            ),
            prev_action=tuple(float(value) for value in prev_action),  # type: ignore[arg-type]
        )

    def _project_defect(self, pose: SphericalPoseState) -> tuple[float, float]:
        if not self._defect.is_defect:
            return 0.5, 0.5
        # Approximate perspective projection of the defect onto the image plane.
        direction = spherical_to_cartesian(pose)
        forward = -direction
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(forward, world_up)
        right_norm = float(np.linalg.norm(right))
        if right_norm < 1e-8:
            right = np.array([1.0, 0.0, 0.0])
        else:
            right /= right_norm
        up = np.cross(right, forward)
        defect_vec = np.array([self._defect.xy[0], self._defect.xy[1], 0.0])
        depth = max(0.05, float(-np.dot(defect_vec, direction)))
        x_ndc = float(np.dot(defect_vec, right)) / (depth * math.tan(math.radians(22.5)))
        y_ndc = float(np.dot(defect_vec, up)) / (depth * math.tan(math.radians(22.5)))
        return (
            min(0.98, max(0.02, 0.5 + 0.5 * x_ndc)),
            min(0.98, max(0.02, 0.5 - 0.5 * y_ndc)),
        )

    def _observation(self, view: ViewEvidence) -> np.ndarray:
        steps_left = max(0, self.max_steps - self.belief.view_count)
        prev_glare = (
            self._last_view.glare_ratio
            if self._last_view is not None
            else view.glare_ratio
        )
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

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del options
        super().reset(seed=seed)
        # Training episodes always need at least one camera move: resample the
        # initial scene until the first view routes to NBV_RESCAN.
        for _ in range(256):
            self._pose, self._defect, self._lighting = self._sample_episode(
                self.np_random
            )
            self.belief.reset(self._pose)
            self._episode_steps = 0
            view = self._generate_view(
                self._pose,
                rng=self.np_random,
                prev_action=(0.0, 0.0, 0.0),
            )
            route, done = self.belief.add_view(view)
            if not done or self.max_steps == 1:
                break
        else:
            # Extremely unlikely, but deterministic: force a new view attempt
            # by moving to the opposite azimuth and resampling noise.
            self.belief.reset(self._pose)
            moved = apply_spherical_action(self._pose, (-1.0, 0.0, 0.0))
            self._pose = moved
            view = self._generate_view(
                moved,
                rng=self.np_random,
                prev_action=(-1.0, 0.0, 0.0),
            )
            route, done = self.belief.add_view(view)
        self._last_view = view
        self._done = done
        observation = self._observation(view)
        info = self._info(route)
        return observation, info

    def _evidence_margin(self, view: ViewEvidence) -> float:
        score_ratio = min(
            1.0,
            max(0.0, view.anomaly.score / max(view.anomaly.threshold, 1e-6)),
        )
        signal = max(view.defect.confidence, score_ratio)
        return signal if self._defect.is_defect else 1.0 - signal

    def _correct_terminal(self) -> bool:
        decision = self.belief.final_decision
        if self._defect.is_defect:
            return decision == "ESCALATE_AGENT"
        return decision == "FAST_PASS"

    def step(
        self,
        action: np.ndarray | list[float],
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("step() called after episode termination; call reset()")
        values = np.asarray(action, dtype=np.float64)
        if values.shape != (3,):
            raise ValueError(f"action must have shape (3,), got {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError("action must contain only finite values")
        clipped = np.clip(values, -1.0, 1.0)
        previous_pose = self._pose
        previous_view = self._last_view
        assert previous_view is not None

        next_pose = apply_spherical_action(previous_pose, clipped)
        new_sector = sector_index(next_pose.theta)
        is_new_sector = not self.belief.visited_sectors[new_sector]
        view = self._generate_view(
            next_pose,
            rng=self.np_random,
            prev_action=(float(clipped[0]), float(clipped[1]), float(clipped[2])),
        )
        route, done = self.belief.add_view(view)
        self._pose = next_pose
        self._last_view = view
        self._done = done
        self._episode_steps += 1

        cfg = self.reward_config
        delta_margin = self._evidence_margin(view) - self._evidence_margin(previous_view)
        glare_reduction = max(0.0, previous_view.glare_ratio - view.glare_ratio)
        d_theta = _angle_difference(next_pose.theta, previous_pose.theta) / MAX_D_THETA
        d_phi = (next_pose.phi - previous_pose.phi) / MAX_D_PHI
        d_r = (next_pose.r - previous_pose.r) / MAX_D_R
        move_norm = math.sqrt(d_theta * d_theta + d_phi * d_phi + d_r * d_r)
        reward = (
            cfg.w_info * delta_margin
            + cfg.w_glare * glare_reduction
            + cfg.w_cov * float(is_new_sector)
            - cfg.w_move * move_norm
            - cfg.w_step
        )
        if done:
            correct = self._correct_terminal()
            reward += (
                cfg.terminal_correct if correct else -cfg.terminal_incorrect
            )
            reward += cfg.terminal_glare * (1.0 - view.glare_ratio)
            reward += cfg.terminal_efficiency * (
                (self.max_steps - self.belief.view_count) / self.max_steps
            )

        info = self._info(route)
        info.update(
            {
                "sector": new_sector,
                "new_sector": bool(is_new_sector),
                "move_norm": float(move_norm),
            }
        )
        return self._observation(view), float(reward), bool(done), False, info

    def _info(self, route: str) -> dict[str, Any]:
        return {
            "route": route,
            "decision": self.belief.final_decision,
            "views": self.belief.view_count,
            "truth": self._defect.label,
            "done": bool(self._done),
        }

    def render(self) -> None:
        return None


__all__ = [
    "ActiveVisionProxyEnv",
    "DEFECT_LABELS",
    "RewardConfig",
    "TRUTH_LABELS",
    "TruthLabel",
]

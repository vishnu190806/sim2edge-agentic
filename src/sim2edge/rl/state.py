"""Shared 24-dimensional active-vision state, action mapping, and belief tracker.

The CPU training proxy and the MuJoCo/TensorRT closed-loop evaluator both use
these exact functions and data structures. Observations are deterministic,
finite, contiguous ``float32`` vectors with explicit per-dimension bounds:
unsigned telemetry is clipped to ``[0, 1]`` while the three signed dimensions
(``glare_delta``, ``prev_d_theta``, and ``prev_d_phi``) use ``[-1, 1]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from sim2edge.perception.pipeline import (
    ComplexityRouterConfig,
    DefectFeatures,
    decide_route,
)
from sim2edge.sim.ik import PHI_MAX, PHI_MIN, RADIUS_MAX_M, RADIUS_MIN_M

OBS_DIM = 24
OBSERVATION_DIM = OBS_DIM
MAX_STEPS = 5
SECTOR_COUNT = 8

# Per-step action scaling. Large enough to leave a specular glare lobe or an
# IC-package occlusion cone within one or two moves, while staying inside the
# spherical envelope and the Mink IK workspace.
MAX_D_THETA = 1.2
MAX_D_PHI = 0.40
MAX_D_R = 0.08

# Observation layout (indices are part of the shared agent contract).
POSE_SLICE = slice(0, 3)
ANOMALY_SLICE = slice(3, 9)
GLARE_SLICE = slice(9, 11)
HIST_SLICE = slice(11, 19)
DEFECT_SLICE = slice(19, 21)
BUDGET_INDEX = 21
PREV_ACTION_SLICE = slice(22, 24)
SIGNED_OBS_INDICES = (10, 22, 23)

CALIBRATED_ANOMALY_THRESHOLD = 0.14016848802566528
DEFAULT_ANOMALY_SCALE = 4.0 * CALIBRATED_ANOMALY_THRESHOLD

RouteDecision = Literal["FAST_PASS", "NBV_RESCAN", "ESCALATE_AGENT"]


class ObservationConfig(BaseModel):
    """Serializable normalization and routing contract shared by train and eval."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    anomaly_scale: float = Field(default=DEFAULT_ANOMALY_SCALE, gt=0.0)
    peak_scale: float = Field(default=DEFAULT_ANOMALY_SCALE, gt=0.0)
    map_mean_scale: float = Field(default=DEFAULT_ANOMALY_SCALE, gt=0.0)
    max_steps: int = Field(default=MAX_STEPS, ge=1)
    glare_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    router: ComplexityRouterConfig = Field(default_factory=ComplexityRouterConfig)

    def to_metadata(self) -> dict[str, object]:
        return {
            "anomaly_scale": self.anomaly_scale,
            "peak_scale": self.peak_scale,
            "map_mean_scale": self.map_mean_scale,
            "max_steps": self.max_steps,
            "glare_threshold": self.glare_threshold,
            "router": self.router.model_dump(),
        }


def observation_low() -> NDArray[np.float32]:
    low = np.zeros(OBS_DIM, dtype=np.float32)
    for index in SIGNED_OBS_INDICES:
        low[index] = -1.0
    return low


def observation_high() -> NDArray[np.float32]:
    return np.ones(OBS_DIM, dtype=np.float32)


@dataclass(frozen=True, slots=True)
class SphericalPoseState:
    theta: float
    phi: float
    r: float


@dataclass(frozen=True, slots=True)
class AnomalyEvidence:
    score: float
    peak_score: float
    peak_xy: tuple[float, float]
    map_mean: float
    high_anomaly_area_ratio: float
    threshold: float = CALIBRATED_ANOMALY_THRESHOLD


@dataclass(frozen=True, slots=True)
class DefectEvidence:
    confidence: float
    class_margin: float
    has_defect: bool = False

    @classmethod
    def from_features(cls, features: DefectFeatures) -> DefectEvidence:
        return cls(
            confidence=features.defect_confidence,
            class_margin=features.class_margin,
            has_defect=features.has_defect,
        )


@dataclass(frozen=True, slots=True)
class ViewEvidence:
    pose: SphericalPoseState
    anomaly: AnomalyEvidence
    glare_ratio: float
    defect: DefectEvidence
    prev_action: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class ObservationInputs:
    pose: SphericalPoseState
    anomaly: AnomalyEvidence
    glare_ratio: float
    prev_glare_ratio: float
    sector_visits: tuple[int, ...]
    defect: DefectEvidence
    steps_left: int
    prev_action: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _finite(name: str, value: float) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return parsed


def _clip_unit(value: float) -> float:
    return min(1.0, max(0.0, value))


def wrap_theta(theta: float) -> float:
    return float(theta) % (2.0 * math.pi)


def clamp_phi(phi: float) -> float:
    return min(PHI_MAX, max(PHI_MIN, float(phi)))


def clamp_radius(radius: float) -> float:
    return min(RADIUS_MAX_M, max(RADIUS_MIN_M, float(radius)))


def validate_pose(pose: SphericalPoseState) -> SphericalPoseState:
    theta = _finite("theta", pose.theta)
    phi = _finite("phi", pose.phi)
    radius = _finite("r", pose.r)
    if not 0.0 <= theta < 2.0 * math.pi:
        raise ValueError(f"theta must be in [0, 2*pi), got {theta}")
    if not PHI_MIN <= phi <= PHI_MAX:
        raise ValueError(f"phi must be in [{PHI_MIN}, {PHI_MAX}], got {phi}")
    if not RADIUS_MIN_M <= radius <= RADIUS_MAX_M:
        raise ValueError(
            f"r must be in [{RADIUS_MIN_M}, {RADIUS_MAX_M}], got {radius}"
        )
    return SphericalPoseState(theta=theta, phi=phi, r=radius)


def apply_spherical_action(
    pose: SphericalPoseState,
    action: tuple[float, float, float] | NDArray[np.floating] | list[float],
) -> SphericalPoseState:
    """Apply one normalized ``[-1, 1]^3`` action and enforce the envelope."""
    values = np.asarray(action, dtype=np.float64)
    if values.shape != (3,):
        raise ValueError(f"action must have shape (3,), got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("action must contain only finite values")
    values = np.clip(values, -1.0, 1.0)
    current = validate_pose(pose)
    return SphericalPoseState(
        theta=wrap_theta(current.theta + float(values[0]) * MAX_D_THETA),
        phi=clamp_phi(current.phi + float(values[1]) * MAX_D_PHI),
        r=clamp_radius(current.r + float(values[2]) * MAX_D_R),
    )


def spherical_to_cartesian(pose: SphericalPoseState) -> NDArray[np.float64]:
    """Unit direction from the ROI centroid toward the camera."""
    return np.array(
        [
            math.cos(pose.phi) * math.cos(pose.theta),
            math.cos(pose.phi) * math.sin(pose.theta),
            math.sin(pose.phi),
        ],
        dtype=np.float64,
    )


def angular_distance(first: SphericalPoseState, second: SphericalPoseState) -> float:
    dot = float(
        np.clip(
            np.dot(spherical_to_cartesian(first), spherical_to_cartesian(second)),
            -1.0,
            1.0,
        )
    )
    return math.acos(dot)


def sector_index(theta: float) -> int:
    wrapped = wrap_theta(theta)
    return min(SECTOR_COUNT - 1, int(wrapped / (2.0 * math.pi) * SECTOR_COUNT))


def normalized_pose(pose: SphericalPoseState) -> tuple[float, float, float]:
    return (
        wrap_theta(pose.theta) / (2.0 * math.pi),
        (pose.phi - PHI_MIN) / (PHI_MAX - PHI_MIN),
        (pose.r - RADIUS_MIN_M) / (RADIUS_MAX_M - RADIUS_MIN_M),
    )


class ObservationBuilder:
    """Deterministically encode one view into the shared 24-dim ``float32`` vector."""

    def __init__(self, config: ObservationConfig | None = None) -> None:
        self.config = config or ObservationConfig()
        self._low = observation_low()
        self._high = observation_high()

    def build(self, inputs: ObservationInputs) -> NDArray[np.float32]:
        cfg = self.config
        pose = validate_pose(inputs.pose)
        anomaly = inputs.anomaly
        score = _finite("anomaly_score", anomaly.score)
        peak = _finite("peak_score", anomaly.peak_score)
        peak_x = _finite("peak_x", anomaly.peak_xy[0])
        peak_y = _finite("peak_y", anomaly.peak_xy[1])
        map_mean = _finite("map_mean", anomaly.map_mean)
        area = _finite("high_anomaly_area_ratio", anomaly.high_anomaly_area_ratio)
        glare = _finite("glare_ratio", inputs.glare_ratio)
        prev_glare = _finite("prev_glare_ratio", inputs.prev_glare_ratio)
        conf = _finite("defect_confidence", inputs.defect.confidence)
        margin = _finite("class_margin", inputs.defect.class_margin)
        if len(inputs.sector_visits) != SECTOR_COUNT:
            raise ValueError(
                f"sector_visits must have {SECTOR_COUNT} entries, got {len(inputs.sector_visits)}"
            )
        visits = np.asarray(inputs.sector_visits, dtype=np.float64)
        if not np.all(np.isfinite(visits)) or np.any(visits < 0.0):
            raise ValueError("sector_visits must be finite and non-negative")
        total_visits = float(visits.sum())
        histogram = visits / total_visits if total_visits > 0.0 else np.zeros(SECTOR_COUNT)
        action = np.asarray(inputs.prev_action, dtype=np.float64)
        if action.shape != (3,) or not np.all(np.isfinite(action)):
            raise ValueError("prev_action must be a finite length-3 vector")

        theta_norm, phi_norm, radius_norm = normalized_pose(pose)
        values = np.array(
            [
                theta_norm,
                phi_norm,
                radius_norm,
                score / cfg.anomaly_scale,
                peak / cfg.peak_scale,
                peak_x,
                peak_y,
                map_mean / cfg.map_mean_scale,
                area,
                glare,
                prev_glare - glare,
                *histogram,
                conf,
                margin,
                inputs.steps_left / cfg.max_steps,
                action[0],
                action[1],
            ],
            dtype=np.float64,
        )
        if values.shape != (OBS_DIM,) or not np.all(np.isfinite(values)):
            raise ValueError("Observation encoding produced non-finite values")
        # Signed dimensions retain negative signs; unsigned dimensions clip to [0, 1].
        clipped = np.clip(values, self._low.astype(np.float64), self._high.astype(np.float64))
        return np.ascontiguousarray(clipped, dtype=np.float32)


class EpisodeBelief:
    """Multi-view accumulator using the live Complexity Router stopping rules."""

    def __init__(
        self,
        *,
        max_steps: int = MAX_STEPS,
        router_config: ComplexityRouterConfig | None = None,
        observation_config: ObservationConfig | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.observation_config = observation_config or ObservationConfig(max_steps=max_steps)
        self.max_steps = self.observation_config.max_steps
        self.router_config = router_config or self.observation_config.router
        self._reset_state(SphericalPoseState(theta=0.0, phi=PHI_MIN, r=RADIUS_MIN_M))

    def _reset_state(self, initial_pose: SphericalPoseState) -> None:
        del initial_pose
        self.views: list[ViewEvidence] = []
        self.routes: list[RouteDecision] = []
        self.sector_visits = [0] * SECTOR_COUNT
        self.visited_sectors = [False] * SECTOR_COUNT
        self.decision: RouteDecision | None = None
        self.done = False

    def reset(self, initial_pose: SphericalPoseState | None = None) -> None:
        pose = initial_pose or SphericalPoseState(theta=0.0, phi=PHI_MIN, r=RADIUS_MIN_M)
        self._reset_state(pose)

    @property
    def view_count(self) -> int:
        return len(self.views)

    @property
    def last_view(self) -> ViewEvidence | None:
        return self.views[-1] if self.views else None

    @property
    def last_route(self) -> RouteDecision | None:
        return self.routes[-1] if self.routes else None

    def add_view(self, view: ViewEvidence) -> tuple[RouteDecision, bool]:
        """Record a view and return ``(route, episode_done)``."""
        if self.done:
            raise RuntimeError("Cannot add a view to a finished episode")
        if len(self.views) >= self.max_steps:
            raise RuntimeError("Episode view budget is already exhausted")
        validate_pose(view.pose)
        if not 0.0 <= view.glare_ratio <= 1.0:
            raise ValueError(f"glare_ratio must be in [0, 1], got {view.glare_ratio}")
        sector = sector_index(view.pose.theta)
        self.sector_visits[sector] += 1
        self.visited_sectors[sector] = True
        self.views.append(view)
        defect = DefectFeatures(
            has_defect=view.defect.has_defect,
            defect_confidence=view.defect.confidence,
            class_margin=view.defect.class_margin,
        )
        route = decide_route(
            anomaly_score=view.anomaly.score,
            anomaly_threshold=view.anomaly.threshold,
            glare_ratio=view.glare_ratio,
            defect=defect,
            config=self.router_config,
        )
        self.routes.append(route)
        if route != "NBV_RESCAN":
            self.decision = route
            self.done = True
        elif len(self.views) >= self.max_steps:
            self.decision = self._finalize()
            self.done = True
        return route, self.done

    def _finalize(self) -> RouteDecision:
        """Resolve an unconcluded episode conservatively at budget exhaustion."""
        router = self.router_config
        if any(view.defect.has_defect for view in self.views):
            return "ESCALATE_AGENT"
        low_glare = [
            view for view in self.views if view.glare_ratio < router.glare_threshold
        ]
        if not low_glare:
            # No glare-free evidence exists; never fast-pass an unseen surface.
            return "ESCALATE_AGENT"
        # A mid-band score alone is not positive evidence of a defect; the
        # router only used it to request another view. At budget exhaustion,
        # escalate on any semantic or above-threshold anomaly evidence.
        best_score = max(view.anomaly.score for view in low_glare)
        threshold = low_glare[0].anomaly.threshold
        if best_score >= threshold:
            return "ESCALATE_AGENT"
        return "FAST_PASS"

    @property
    def final_decision(self) -> RouteDecision | None:
        return self.decision

    def finalize(self) -> RouteDecision:
        """Conclude an unfinished episode from the evidence collected so far."""
        if self.decision is None:
            self.decision = (
                self._finalize() if self.views else "ESCALATE_AGENT"
            )
        self.done = True
        return self.decision

    def selected_view(self) -> ViewEvidence | None:
        if not self.views:
            return None
        if self.decision == "FAST_PASS":
            low = [
                view
                for view in self.views
                if view.glare_ratio < self.router_config.glare_threshold
            ]
            candidates = low or self.views
            return min(candidates, key=lambda view: view.anomaly.score)
        if self.decision == "ESCALATE_AGENT":
            return max(
                self.views,
                key=lambda view: (
                    view.defect.has_defect,
                    view.defect.confidence,
                    view.defect.class_margin,
                    view.anomaly.score,
                ),
            )
        return self.views[-1]

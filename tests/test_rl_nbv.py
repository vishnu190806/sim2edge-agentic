"""Active-vision proxy, belief stopping, and conditional closed-loop tests."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import SAC

from sim2edge.rl.proxy_env import ActiveVisionProxyEnv
from sim2edge.rl.state import (
    MAX_D_PHI,
    MAX_D_R,
    MAX_D_THETA,
    OBS_DIM,
    AnomalyEvidence,
    DefectEvidence,
    EpisodeBelief,
    ObservationBuilder,
    ObservationInputs,
    SphericalPoseState,
    ViewEvidence,
    apply_spherical_action,
)
from sim2edge.sim.ik import PHI_MAX, PHI_MIN, RADIUS_MAX_M, RADIUS_MIN_M


def _view(
    *,
    theta: float = 0.4,
    score: float = 0.02,
    glare: float = 0.05,
    confidence: float = 0.0,
    margin: float = 0.0,
    has_defect: bool = False,
) -> ViewEvidence:
    return ViewEvidence(
        pose=SphericalPoseState(
            theta=theta,
            phi=math.radians(55.0),
            r=0.34,
        ),
        anomaly=AnomalyEvidence(
            score=score,
            peak_score=score,
            peak_xy=(0.4, 0.6),
            map_mean=0.02,
            high_anomaly_area_ratio=0.01,
            threshold=0.14016848802566528,
        ),
        glare_ratio=glare,
        defect=DefectEvidence(
            confidence=confidence,
            class_margin=margin,
            has_defect=has_defect,
        ),
    )


def test_proxy_env_check_env_and_deterministic_24_dim_observations() -> None:
    env = ActiveVisionProxyEnv()
    check_env(env, skip_render_check=True)

    assert env.observation_space.shape == (OBS_DIM,)
    assert env.observation_space.dtype == np.float32
    assert env.action_space.shape == (3,)

    first_obs, first_info = env.reset(seed=42)
    assert first_obs.shape == (OBS_DIM,)
    assert first_obs.dtype == np.float32
    assert np.all(np.isfinite(first_obs))
    assert np.all(first_obs >= env.observation_space.low)
    assert np.all(first_obs <= env.observation_space.high)
    assert first_info["route"] == "NBV_RESCAN"

    actions = [
        np.array([0.5, -0.25, 0.1], dtype=np.float32),
        np.array([-0.75, 0.4, -0.3], dtype=np.float32),
        np.array([0.2, 0.1, 0.0], dtype=np.float32),
    ]
    # Re-run the exact same seeded transition sequence twice.
    traces: list[list[tuple[np.ndarray, float, bool]]] = []
    for _ in range(2):
        obs, info = env.reset(seed=42)
        trace: list[tuple[np.ndarray, float, bool]] = []
        for action in actions:
            if info["done"]:
                break
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == (OBS_DIM,)
            assert np.all(np.isfinite(obs))
            assert np.all(obs <= env.observation_space.high)
            assert np.all(obs >= env.observation_space.low)
            assert math.isfinite(reward)
            trace.append((obs.copy(), float(reward), bool(terminated)))
            assert not truncated
        traces.append(trace)
    assert len(traces[0]) == len(traces[1])
    for (obs_a, reward_a, done_a), (obs_b, reward_b, done_b) in zip(
        traces[0], traces[1], strict=True
    ):
        assert np.array_equal(obs_a, obs_b)
        assert reward_a == reward_b
        assert done_a == done_b


def test_observation_bounds_keep_signed_dimensions_unclipped() -> None:
    builder = ObservationBuilder()
    inputs = ObservationInputs(
        pose=SphericalPoseState(theta=math.pi, phi=PHI_MIN, r=RADIUS_MIN_M),
        anomaly=AnomalyEvidence(
            score=0.14,
            peak_score=0.20,
            peak_xy=(0.25, 0.75),
            map_mean=0.03,
            high_anomaly_area_ratio=0.02,
        ),
        glare_ratio=0.8,
        prev_glare_ratio=0.1,
        sector_visits=(1, 0, 0, 1, 0, 0, 0, 0),
        defect=DefectEvidence(confidence=0.2, class_margin=0.1),
        steps_left=3,
        prev_action=(-0.8, 0.6, -0.4),
    )
    obs = builder.build(inputs)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    # Signed glare delta = prev - current = -0.7, not clipped to zero.
    assert obs[10] == pytest.approx(-0.7, abs=1e-6)
    assert obs[22] == pytest.approx(-0.8, abs=1e-6)
    assert obs[23] == pytest.approx(0.6, abs=1e-6)
    assert obs[21] == pytest.approx(3 / 5, abs=1e-6)
    assert np.all(np.isfinite(obs))


def test_spherical_action_scales_allow_escape_and_clip_to_envelope() -> None:
    pose = SphericalPoseState(
        theta=0.1,
        phi=math.radians(50.0),
        r=0.34,
    )
    clockwise = apply_spherical_action(pose, (1.0, 0.0, 0.0))
    assert clockwise.theta == pytest.approx(0.1 + MAX_D_THETA, abs=1e-9)
    high = apply_spherical_action(pose, (0.0, 1.0, 1.0))
    assert high.phi == pytest.approx(min(PHI_MAX, pose.phi + MAX_D_PHI))
    assert high.r == pytest.approx(min(RADIUS_MAX_M, pose.r + MAX_D_R))
    low = apply_spherical_action(pose, (0.0, -1.0, -1.0))
    assert low.phi == pytest.approx(max(PHI_MIN, pose.phi - MAX_D_PHI))
    assert low.r == pytest.approx(max(RADIUS_MIN_M, pose.r - MAX_D_R))
    wrapped = apply_spherical_action(
        SphericalPoseState(theta=2.0 * math.pi - 0.1, phi=pose.phi, r=pose.r),
        (1.0, 0.0, 0.0),
    )
    assert 0.0 <= wrapped.theta < 2.0 * math.pi


def test_episode_belief_deterministic_stopping_on_all_router_verdicts() -> None:
    # FAST_PASS stops immediately on a low-glare, low-score view.
    fast = EpisodeBelief(max_steps=5)
    route, done = fast.add_view(_view(score=0.02, glare=0.05))
    assert (route, done, fast.final_decision) == ("FAST_PASS", True, "FAST_PASS")
    with pytest.raises(RuntimeError):
        fast.add_view(_view())

    # NBV_RESCAN continues; a later confident semantic defect escalates early.
    nbv = EpisodeBelief(max_steps=5)
    route, done = nbv.add_view(_view(score=0.10, glare=0.05))
    assert (route, done) == ("NBV_RESCAN", False)
    route, done = nbv.add_view(_view(score=0.03, glare=0.05))
    assert (route, done, nbv.final_decision) == ("FAST_PASS", True, "FAST_PASS")
    assert nbv.view_count == 2

    semantic = EpisodeBelief(max_steps=5)
    route, done = semantic.add_view(
        _view(score=0.02, glare=0.80, confidence=0.92, margin=0.70, has_defect=True)
    )
    assert (route, done, semantic.final_decision) == (
        "ESCALATE_AGENT",
        True,
        "ESCALATE_AGENT",
    )

    anomaly = EpisodeBelief(max_steps=5)
    route, done = anomaly.add_view(_view(score=0.30, glare=0.05))
    assert (route, done, anomaly.final_decision) == (
        "ESCALATE_AGENT",
        True,
        "ESCALATE_AGENT",
    )


def test_episode_belief_budget_finalization_is_conservative_on_glare() -> None:
    clear = EpisodeBelief(max_steps=3)
    for _ in range(2):
        route, done = clear.add_view(_view(score=0.10, glare=0.05))
        assert (route, done) == ("NBV_RESCAN", False)
    route, done = clear.add_view(_view(score=0.09, glare=0.05))
    assert route == "NBV_RESCAN"
    assert done is True
    # Mid-band anomalies never crossed threshold and a clear view exists.
    assert clear.final_decision == "FAST_PASS"

    glaring = EpisodeBelief(max_steps=2)
    glaring.add_view(_view(score=0.02, glare=0.75))
    route, done = glaring.add_view(_view(score=0.02, glare=0.65))
    assert route == "NBV_RESCAN"
    assert done is True
    assert glaring.final_decision == "ESCALATE_AGENT"


def _closed_loop_artifacts(cold_dir: Path) -> tuple[Path, Path, Path, Path]:
    seg = cold_dir / "models" / "rfdetr_seg_nano" / "model_fp16.engine"
    anomaly = cold_dir / "models" / "efficient_ad_s" / "model_fp16.engine"
    sac = cold_dir / "models" / "nbv_sac" / "best_sac.zip"
    ur5e = cold_dir / "assets" / "ur5e" / "ur5e.xml"
    return seg, anomaly, sac, ur5e


def test_closed_loop_five_episode_rollout_when_real_artifacts_exist() -> None:
    import torch

    from sim2edge.config import Settings
    from sim2edge.perception.trt_runner import current_process_vram_mb
    from sim2edge.rl.eval_closed_loop import (
        ClosedLoopInspectionEnv,
        build_ablation_manifest,
    )

    cold_dir = Settings().cold_dir
    seg, anomaly, sac_path, ur5e = _closed_loop_artifacts(cold_dir)
    missing = [
        str(path)
        for path in (seg, anomaly, sac_path, ur5e)
        if not path.is_file()
    ]
    if missing:
        pytest.skip(f"Closed-loop artifacts unavailable: {', '.join(missing)}")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable for conditional closed-loop TensorRT test")

    model = SAC.load(sac_path, device="cpu")
    manifest = build_ablation_manifest(seed=1000, episodes=100)
    # One episode of each class plus one repeat keeps the conditional test small.
    selected = []
    seen: set[str] = set()
    for episode in manifest:
        if episode.defect_type not in seen:
            seen.add(episode.defect_type)
            selected.append(episode)
        if len(selected) == 4:
            break
    selected.append(manifest[-1])

    env = ClosedLoopInspectionEnv(cold_dir=cold_dir)
    peak_vram = 0.0
    try:
        for episode in selected:
            state = env.reset(episode)
            assert state.observation.shape == (OBS_DIM,)
            assert state.observation.dtype == np.float32
            assert np.all(np.isfinite(state.observation))
            peak_vram = max(peak_vram, current_process_vram_mb())
            while not state.done:
                action, _ = model.predict(state.observation, deterministic=True)
                result = env.step(action)
                assert result.observation.shape == (OBS_DIM,)
                assert result.observation.dtype == np.float32
                assert np.all(np.isfinite(result.observation))
                assert np.all(result.observation >= np.zeros(OBS_DIM, dtype=np.float32) - 1.0)
                assert np.all(result.observation <= np.ones(OBS_DIM, dtype=np.float32))
                peak_vram = max(peak_vram, current_process_vram_mb())
                state = type(state)(
                    observation=result.observation,
                    done=result.done,
                    route=result.route or "NBV_RESCAN",
                    decision=result.decision,
                    views=result.views,
                    glare_ratio=result.glare_ratio,
                    pose=result.pose,
                )
            assert env.collision_count == 0
            assert env.joint_violation_count == 0
            assert env.decision in ("FAST_PASS", "ESCALATE_AGENT")
    finally:
        env.close()
    assert peak_vram < 2048.0

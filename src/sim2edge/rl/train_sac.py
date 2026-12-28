"""Multi-seed CPU Stable-Baselines3 SAC training for next-best-view active vision."""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from sim2edge.config import Settings
from sim2edge.rl.proxy_env import ActiveVisionProxyEnv, RewardConfig
from sim2edge.rl.state import (
    MAX_D_PHI,
    MAX_D_R,
    MAX_D_THETA,
    OBS_DIM,
    ObservationConfig,
)

DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44)
DEFAULT_TIMESTEPS = 100_000
DEFAULT_N_ENVS = 4
DEFAULT_VALIDATION_EPISODES = 60
DEFAULT_VALIDATION_SEED_BASE = 20_000


@dataclass(frozen=True, slots=True)
class TrainingRunResult:
    seed: int
    timesteps: int
    elapsed_s: float
    model_path: str
    checkpoints: list[str]
    validation_accuracy: float
    validation_return: float
    validation_mean_views: float


@dataclass(frozen=True, slots=True)
class PolicyLatency:
    actor_p50_ms: float
    actor_p95_ms: float
    predict_p50_ms: float
    predict_p95_ms: float


class CheckpointCallback(BaseCallback):
    """Save a model snapshot at a fixed timestep interval."""

    def __init__(self, save_every: int, out_dir: Path, prefix: str = "checkpoint") -> None:
        super().__init__()
        self.save_every = int(save_every)
        self.out_dir = out_dir
        self.prefix = prefix
        self.paths: list[str] = []
        self._next = self.save_every

    def _on_step(self) -> bool:
        if self.save_every > 0 and self.num_timesteps >= self._next:
            path = self.out_dir / f"{self.prefix}_{self.num_timesteps}.zip"
            self.model.save(path)
            self.paths.append(str(path))
            self._next += self.save_every
        return True


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_env(
    seed: int,
    rank: int,
    observation_config: ObservationConfig,
    reward_config: RewardConfig,
) -> Any:
    def factory() -> Any:
        env = ActiveVisionProxyEnv(
            observation_config=observation_config,
            reward_config=reward_config,
        )
        env.action_space.seed(seed + rank)
        return env

    return factory


def make_training_vec_env(
    seed: int,
    *,
    n_envs: int,
    observation_config: ObservationConfig,
    reward_config: RewardConfig,
) -> VecMonitor:
    factories = [
        _make_env(seed, rank, observation_config, reward_config)
        for rank in range(n_envs)
    ]
    vec_env = DummyVecEnv(factories)
    vec_env.seed(seed)
    return VecMonitor(vec_env)


def _family_key(name: str) -> str | None:
    return name if name.startswith(("policy.", "actor.", "critic.")) else None


def export_deterministic_actor(source: Path, destination: Path) -> None:
    """Strip optimizer and target networks from a SAC checkpoint.

    SB3 still loads the result normally, while the saved file contains only the
    actor/critic networks required for deterministic inference and fine-tuning.
    """
    model = SAC.load(source, device="cpu")
    model.save(destination)


def policy_latency_ms(
    model: SAC,
    obs: np.ndarray,
    *,
    warmup: int = 100,
    runs: int = 1000,
) -> PolicyLatency:
    """Benchmark raw actor forward pass and SB3 deterministic ``predict``."""
    sample = np.asarray(obs, dtype=np.float32).reshape(1, OBS_DIM)
    tensor = torch.as_tensor(sample, dtype=torch.float32, device=model.device)
    actor = model.policy.actor
    actor.eval()
    with torch.no_grad():
        for _ in range(warmup):
            actor(tensor)
        actor_ms: list[float] = []
        for _ in range(runs):
            started = time.perf_counter()
            actor(tensor)
            actor_ms.append((time.perf_counter() - started) * 1000.0)
    for _ in range(warmup):
        model.predict(sample, deterministic=True)
    predict_ms: list[float] = []
    for _ in range(runs):
        started = time.perf_counter()
        model.predict(sample, deterministic=True)
        predict_ms.append((time.perf_counter() - started) * 1000.0)
    actor_array = np.asarray(actor_ms, dtype=np.float64)
    predict_array = np.asarray(predict_ms, dtype=np.float64)
    return PolicyLatency(
        actor_p50_ms=float(np.percentile(actor_array, 50)),
        actor_p95_ms=float(np.percentile(actor_array, 95)),
        predict_p50_ms=float(np.percentile(predict_array, 50)),
        predict_p95_ms=float(np.percentile(predict_array, 95)),
    )


def evaluate_policy(
    model: SAC,
    *,
    seed_base: int = DEFAULT_VALIDATION_SEED_BASE,
    episodes: int = DEFAULT_VALIDATION_EPISODES,
    observation_config: ObservationConfig | None = None,
    reward_config: RewardConfig | None = None,
) -> dict[str, float]:
    """Deterministic held-out proxy validation used only for model selection."""
    env = ActiveVisionProxyEnv(
        observation_config=observation_config or ObservationConfig(),
        reward_config=reward_config or RewardConfig(),
    )
    correct = 0
    returns: list[float] = []
    views: list[int] = []
    for index in range(episodes):
        obs, info = env.reset(seed=seed_base + index)
        total_reward = 0.0
        while not info["done"]:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            if terminated or truncated:
                break
        truth = str(info["truth"])
        decision = str(info["decision"])
        predicted_defect = decision == "ESCALATE_AGENT"
        correct += int(predicted_defect == (truth != "normal"))
        returns.append(total_reward)
        views.append(int(info["views"]))
    count = max(1, episodes)
    return {
        "accuracy": correct / count,
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "mean_views": float(np.mean(views)) if views else 0.0,
        "episodes": float(episodes),
    }


def train_single_seed(
    *,
    seed: int,
    timesteps: int,
    out_dir: Path,
    device: str = "cpu",
    n_envs: int = DEFAULT_N_ENVS,
    checkpoint_freq: int = 25_000,
    validation_episodes: int = DEFAULT_VALIDATION_EPISODES,
    observation_config: ObservationConfig | None = None,
    reward_config: RewardConfig | None = None,
) -> TrainingRunResult:
    """Train one SAC policy and persist model, checkpoints, and stats."""
    obs_config = observation_config or ObservationConfig()
    rew_config = reward_config or RewardConfig()
    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    _seed_everything(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    vec_env = make_training_vec_env(
        seed,
        n_envs=n_envs,
        observation_config=obs_config,
        reward_config=rew_config,
    )
    model = SAC(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        buffer_size=150_000,
        learning_starts=2_000,
        batch_size=256,
        tau=0.005,
        gamma=0.97,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        policy_kwargs={
            "net_arch": {"pi": [128, 128], "qf": [128, 128]},
            "activation_fn": torch.nn.ReLU,
        },
        seed=seed,
        device=device,
        verbose=0,
    )
    callback = CheckpointCallback(checkpoint_freq, seed_dir)
    started = time.perf_counter()
    model.learn(total_timesteps=timesteps, callback=callback, progress_bar=False)
    elapsed = time.perf_counter() - started
    model_path = seed_dir / "final_sac.zip"
    model.save(model_path)
    vec_env.close()

    validation = evaluate_policy(
        model,
        episodes=validation_episodes,
        observation_config=obs_config,
        reward_config=rew_config,
    )
    return TrainingRunResult(
        seed=seed,
        timesteps=timesteps,
        elapsed_s=float(elapsed),
        model_path=str(model_path),
        checkpoints=callback.paths,
        validation_accuracy=validation["accuracy"],
        validation_return=validation["mean_return"],
        validation_mean_views=validation["mean_views"],
    )


def train_multi_seed(
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    timesteps: int = DEFAULT_TIMESTEPS,
    out_dir: Path | None = None,
    device: str = "cpu",
    n_envs: int = DEFAULT_N_ENVS,
    checkpoint_freq: int = 25_000,
    validation_episodes: int = DEFAULT_VALIDATION_EPISODES,
    observation_config: ObservationConfig | None = None,
    reward_config: RewardConfig | None = None,
) -> dict[str, Any]:
    """Train all seeds, select on held-out proxy validation, and export best_sac.zip."""
    obs_config = observation_config or ObservationConfig()
    rew_config = reward_config or RewardConfig()
    destination = (
        Path(out_dir).expanduser().resolve()
        if out_dir is not None
        else (Settings().cold_dir / "models" / "nbv_sac").resolve()
    )
    destination.mkdir(parents=True, exist_ok=True)
    if device != "cpu":
        raise ValueError("Active-vision proxy training is CPU-only; pass --device cpu")
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    results: list[TrainingRunResult] = []
    for seed in seeds:
        result = train_single_seed(
            seed=seed,
            timesteps=timesteps,
            out_dir=destination,
            device=device,
            n_envs=n_envs,
            checkpoint_freq=checkpoint_freq,
            validation_episodes=validation_episodes,
            observation_config=obs_config,
            reward_config=rew_config,
        )
        results.append(result)
        print(
            f"[seed {seed}] {timesteps} steps in {result.elapsed_s:.1f}s | "
            f"val_acc={result.validation_accuracy:.3f} "
            f"val_return={result.validation_return:.3f} "
            f"views={result.validation_mean_views:.2f}",
            flush=True,
        )

    best = max(
        results,
        key=lambda item: (item.validation_accuracy, item.validation_return, -item.seed),
    )
    best_source = Path(best.model_path)
    best_path = destination / "best_sac.zip"
    shutil.copy2(best_source, best_path)
    model = SAC.load(best_path, device="cpu")
    sample_obs = np.zeros(OBS_DIM, dtype=np.float32)
    sample_obs[22] = 0.0
    latency = policy_latency_ms(model, sample_obs)
    summary = {
        "best_seed": best.seed,
        "seeds": list(seeds),
        "timesteps_per_seed": int(timesteps),
        "n_envs": int(n_envs),
        "device": "cpu",
        "selection": "held-out proxy validation accuracy, then mean return",
        "validation_seed_base": DEFAULT_VALIDATION_SEED_BASE,
        "validation_episodes_per_seed": int(validation_episodes),
        "runs": [asdict(item) for item in results],
        "best_model": str(best_path),
        "latency": asdict(latency),
        "observation_config": obs_config.to_metadata(),
        "reward_config": rew_config.to_metadata(),
        "action_limits": {
            "max_d_theta": MAX_D_THETA,
            "max_d_phi": MAX_D_PHI,
            "max_d_r": MAX_D_R,
        },
    }
    (destination / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (destination / "best_sac_meta.json").write_text(
        json.dumps(
            {
                "best_seed": best.seed,
                "source_model": str(best_source),
                "selection": summary["selection"],
                "observation_config": summary["observation_config"],
                "reward_config": summary["reward_config"],
                "action_limits": summary["action_limits"],
                "latency": summary["latency"],
                "validation": {
                    "accuracy": best.validation_accuracy,
                    "mean_return": best.validation_return,
                    "mean_views": best.validation_mean_views,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


__all__ = [
    "CheckpointCallback",
    "DEFAULT_SEEDS",
    "DEFAULT_TIMESTEPS",
    "DEFAULT_VALIDATION_SEED_BASE",
    "PolicyLatency",
    "TrainingRunResult",
    "evaluate_policy",
    "policy_latency_ms",
    "train_multi_seed",
    "train_single_seed",
]

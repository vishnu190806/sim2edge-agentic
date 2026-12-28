"""Train the CPU SAC next-best-view policy across multiple seeds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sim2edge.rl.train_sac import (
    DEFAULT_N_ENVS,
    DEFAULT_SEEDS,
    DEFAULT_TIMESTEPS,
    DEFAULT_VALIDATION_EPISODES,
    train_multi_seed,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TIMESTEPS)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-envs", type=int, default=DEFAULT_N_ENVS)
    parser.add_argument("--checkpoint-freq", type=int, default=25_000)
    parser.add_argument("--validation-episodes", type=int, default=DEFAULT_VALIDATION_EPISODES)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.timesteps <= 0:
        print("error: --timesteps must be positive", file=sys.stderr)
        return 1
    try:
        summary = train_multi_seed(
            seeds=tuple(args.seeds),
            timesteps=args.timesteps,
            out_dir=args.out_dir,
            device=args.device,
            n_envs=args.n_envs,
            checkpoint_freq=args.checkpoint_freq,
            validation_episodes=args.validation_episodes,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    latency = summary["latency"]
    print(
        f"Best seed: {summary['best_seed']} -> {summary['best_model']}\n"
        f"Policy forward latency: actor p50={latency['actor_p50_ms']:.4f} ms "
        f"p95={latency['actor_p95_ms']:.4f} ms; "
        f"predict p50={latency['predict_p50_ms']:.4f} ms "
        f"p95={latency['predict_p95_ms']:.4f} ms"
    )
    print(f"Summary: {Path(summary['best_model']).with_name('training_summary.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

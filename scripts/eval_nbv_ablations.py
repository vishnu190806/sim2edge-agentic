"""Run the single-process closed-loop 4-policy NBV ablation benchmark."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Select EGL before importing MuJoCo through the evaluation module.
os.environ.setdefault("MUJOCO_GL", "egl")

from sim2edge.rl.eval_closed_loop import (  # noqa: E402
    EVAL_EPISODES,
    EVAL_SEED,
    format_ablation_table,
    run_ablation,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--sac-model", type=Path, default=None)
    parser.add_argument("--cold-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.episodes < 4:
        print("error: --episodes must be at least 4", file=sys.stderr)
        return 1
    report_path = args.report
    if report_path is None and args.out_dir is not None:
        report_path = args.out_dir / "ablation_report.json"
    try:
        report = run_ablation(
            seed=args.seed,
            episodes=args.episodes,
            cold_dir=args.cold_dir,
            sac_model_path=args.sac_model,
            out_path=report_path,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print("\n".join(format_ablation_table(report)))
    print(f"\nReport saved to {report['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Generate the deterministic single-process EGL synthetic PCB dataset.

Outputs COCO instance segmentation, Anomalib ``normal``/``abnormal``/``mask``
folders, and ``manifest.jsonl`` under ``<SIM2EDGE_COLD_DIR>/datasets/synth_v1``
unless ``--out-dir`` is provided.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sim2edge.sim.dataset_gen import (
    default_synth_dataset_dir,
    generate_synthetic_dataset,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-normal", type=int, default=10, help="Clean normal parts.")
    parser.add_argument("--num-defective", type=int, default=15, help="Defective parts.")
    parser.add_argument("--views-per-part", type=int, default=2, help="Views per part.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: <SIM2EDGE_COLD_DIR>/datasets/synth_v1).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace an existing output directory after staging succeeds.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    out_dir = args.out_dir or default_synth_dataset_dir()
    try:
        summary = generate_synthetic_dataset(
            out_dir,
            num_normal=args.num_normal,
            num_defective=args.num_defective,
            views_per_part=args.views_per_part,
            seed=args.seed,
            overwrite=args.overwrite,
        )
    except (ValueError, FileExistsError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Synthetic dataset ready at {summary.out_dir}: "
        f"parts={summary.num_parts} "
        f"(normal={summary.num_normal_parts}, defective={summary.num_defective_parts}), "
        f"views/part={summary.views_per_part}, frames={summary.num_frames} "
        f"(train={summary.num_train_images}, val={summary.num_val_images})"
    )
    print(
        f"Timing: {summary.elapsed_s:.3f}s total, {summary.frames_per_second:.2f} frames/sec; "
        f"Anomalib normal={summary.num_normal_images}, "
        f"abnormal={summary.num_abnormal_images}"
    )
    print(
        "Glare ratio: "
        f"min={summary.glare_min:.6f}, median={summary.glare_median:.6f}, "
        f"max={summary.glare_max:.6f}, nonzero_frames={summary.glare_nonzero_frames}/"
        f"{summary.num_frames}"
    )
    print(
        f"Safety: collisions={summary.collision_frames}, "
        f"min_clearance_m={summary.min_clearance_m:.6f}; "
        f"defect pixels min={summary.min_defect_pixels}, "
        f"total={summary.total_defect_pixels}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

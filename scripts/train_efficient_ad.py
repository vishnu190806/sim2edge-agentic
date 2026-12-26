"""Train EfficientAd-S on synth_v1, export ONNX/TRT FP16, evaluate, and benchmark.

Example:
    uv run python scripts/train_efficient_ad.py \\
        --dataset-dir ~/.cache/sim2edge_cold/datasets/synth_v1 \\
        --max-epochs 20 --export-trt --seed 42
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel
from sklearn.metrics import roc_auc_score

from sim2edge.config import Settings
from sim2edge.perception.efficient_ad import (
    AnomalibSplitView,
    EfficientAdPredictor,
    _cleanup_cuda,
    calibrate_threshold,
    configure_cold_cache,
    resolve_anomalib_view,
    train_efficient_ad,
)
from sim2edge.perception.pipeline import System1PerceptionPipeline
from sim2edge.perception.rfdetr_seg import RFDETRSegPredictor


class AnomalyEvalMetrics(BaseModel):
    """Held-out anomaly detection metrics at a fixed score threshold."""

    backend: str
    split: str
    num_normal: int
    num_abnormal: int
    threshold: float
    image_auroc: float
    pixel_auroc: float
    pixel_auroc_protocol: str
    false_call_rate: float
    defect_escape_rate: float
    false_calls: int
    escapes: int
    mean_normal_score: float
    mean_abnormal_score: float


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    cold_dir = Settings().cold_dir
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=cold_dir / "datasets" / "synth_v1",
        help="Source synth_v1 dataset root (containing anomalib_pcb/).",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=20,
        help="Maximum EfficientAd training epochs.",
    )
    parser.add_argument(
        "--export-trt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compile the exported static ONNX graph into a TensorRT 10 FP16 engine.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=cold_dir / "models" / "efficient_ad_s",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--target-der", type=float, default=0.02)
    parser.add_argument("--benchmark-warmup", type=int, default=20)
    parser.add_argument("--benchmark-runs", type=int, default=100)
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Reuse checkpoint/ONNX/engine under --output-dir.",
    )
    parser.add_argument("--skip-post-eval", action="store_true")
    return parser.parse_args(argv)


def _sorted_frames(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.png"))


def _mask_to_bool(mask_path: Path) -> np.ndarray:
    with Image.open(mask_path) as opened:
        array = np.asarray(opened.convert("L"))
    return array > 0


def _evaluate_split(
    predictor: EfficientAdPredictor,
    view: AnomalibSplitView,
    *,
    threshold: float,
    backend: str,
) -> AnomalyEvalMetrics:
    normal_frames = _sorted_frames(view.test_normal_dir)
    abnormal_frames = _sorted_frames(view.test_abnormal_dir)
    normal_scores: list[float] = []
    abnormal_scores: list[float] = []
    pixel_scores: list[np.ndarray] = []
    pixel_masks: list[np.ndarray] = []
    for frame in normal_frames:
        result = predictor.predict(frame, threshold=threshold)
        normal_scores.append(result.anomaly_score)
    for frame in abnormal_frames:
        result = predictor.predict(frame, threshold=threshold, return_map=True)
        abnormal_scores.append(result.anomaly_score)
        if result.anomaly_map is None:
            raise RuntimeError("EfficientAd anomaly_map was not returned")
        mask_path = view.test_mask_dir / frame.name
        pixel_scores.append(result.anomaly_map.ravel())
        pixel_masks.append(_mask_to_bool(mask_path).ravel())

    scores = np.asarray(normal_scores + abnormal_scores, dtype=np.float64)
    labels = np.asarray(
        [0] * len(normal_scores) + [1] * len(abnormal_scores), dtype=np.int64
    )
    image_auroc = float(roc_auc_score(labels, scores))
    pixel_auroc = float(
        roc_auc_score(
            np.concatenate(pixel_masks),
            np.concatenate(pixel_scores),
        )
    )
    false_calls = int(sum(score >= threshold for score in normal_scores))
    escapes = int(sum(score < threshold for score in abnormal_scores))
    return AnomalyEvalMetrics(
        backend=backend,
        split="held_out_val",
        num_normal=len(normal_scores),
        num_abnormal=len(abnormal_scores),
        threshold=threshold,
        image_auroc=image_auroc,
        pixel_auroc=pixel_auroc,
        pixel_auroc_protocol="512x512 maps vs masks on abnormal held-out frames",
        false_call_rate=false_calls / max(len(normal_scores), 1),
        defect_escape_rate=escapes / max(len(abnormal_scores), 1),
        false_calls=false_calls,
        escapes=escapes,
        mean_normal_score=float(np.mean(normal_scores)),
        mean_abnormal_score=float(np.mean(abnormal_scores)),
    )


def _calibrate_predictor(
    predictor: EfficientAdPredictor,
    view: AnomalibSplitView,
    *,
    target_der: float,
) -> dict[str, Any]:
    abnormal_scores = [
        predictor.score(frame) for frame in _sorted_frames(view.calibration_abnormal_dir)
    ]
    normal_scores = [
        predictor.score(frame) for frame in _sorted_frames(view.calibration_normal_dir)
    ]
    calibration = calibrate_threshold(abnormal_scores, target_der=target_der)
    threshold = float(calibration["threshold"])
    false_calls = int(sum(score >= threshold for score in normal_scores))
    calibration.update(
        {
            "calibration_normal_count": len(normal_scores),
            "calibration_false_calls": false_calls,
            "calibration_fcr": false_calls / max(len(normal_scores), 1),
        }
    )
    return calibration


def _load_existing_run(
    args: argparse.Namespace,
) -> dict[str, Any]:
    out_dir = args.output_dir.expanduser().resolve()
    meta_path = out_dir / "model_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Model metadata not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    view = resolve_anomalib_view(args.dataset_dir, seed=args.seed)
    checkpoint_path = Path(meta["checkpoint"])
    onnx_path = Path(meta["onnx"])
    engine_value = meta.get("engine")
    engine_path = Path(engine_value) if engine_value else None
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX graph not found: {onnx_path}")
    if args.export_trt and (engine_path is None or not engine_path.is_file()):
        raise FileNotFoundError(f"TensorRT engine not found: {engine_path}")
    return {
        "view": view,
        "output_dir": out_dir,
        "checkpoint_path": checkpoint_path,
        "onnx_path": onnx_path,
        "engine_path": engine_path,
        "meta_path": meta_path,
    }


def _first_frame(directory: Path) -> np.ndarray:
    frames = _sorted_frames(directory)
    if not frames:
        raise FileNotFoundError(f"No PNG frames found under {directory}")
    with Image.open(frames[0]) as opened:
        return np.asarray(opened.convert("RGB"), dtype=np.uint8)


def _benchmark_entry(
    backend: str,
    precision: str,
    stats: Any,
) -> dict[str, Any]:
    payload = stats.model_dump() if hasattr(stats, "model_dump") else dict(stats)
    return {"backend": backend, "precision": precision, **payload}


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    started = time.monotonic()
    configure_cold_cache()
    if args.skip_train:
        run = _load_existing_run(args)
    else:
        run = train_efficient_ad(
            args.dataset_dir,
            args.output_dir,
            max_epochs=args.max_epochs,
            seed=args.seed,
            export_trt=args.export_trt,
            num_workers=args.num_workers,
        )
        print(f"Training/export finished in {time.monotonic() - started:.1f}s")

    view: AnomalibSplitView = run["view"]
    out_dir: Path = run["output_dir"]
    meta_path: Path = run["meta_path"]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    engine_path: Path | None = meta.get("engine")
    if engine_path is None or not Path(engine_path).is_file():
        raise FileNotFoundError("TensorRT engine is required for calibration/evaluation")
    engine_path = Path(engine_path)

    payload: dict[str, Any] = {
        "epochs": meta.get("max_epochs"),
        "seed": args.seed,
        "checkpoint_path": str(run["checkpoint_path"]),
        "onnx_path": str(run["onnx_path"]),
        "engine_path": str(engine_path),
        "view_dir": str(view.view_dir),
        "calibration": None,
        "test_metrics": None,
        "benchmarks": [],
        "dual_engine_benchmark": None,
    }

    if not args.skip_post_eval:
        sample_frame = _first_frame(view.test_normal_dir)
        # Phase 1: EfficientAd TensorRT FP16 threshold calibration.
        _cleanup_cuda()
        trt_predictor = EfficientAdPredictor(
            backend="tensorrt",
            engine_path=engine_path,
            threshold=float(meta.get("threshold", 0.5)),
        )
        calibration = _calibrate_predictor(
            trt_predictor,
            view,
            target_der=args.target_der,
        )
        threshold = float(calibration["threshold"])
        trt_predictor.threshold = threshold
        meta["threshold"] = threshold
        meta["target_der"] = args.target_der
        meta["threshold_calibrated"] = True
        meta["calibration"] = calibration
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        payload["calibration"] = calibration
        print(f"Calibration: {json.dumps(calibration)}")

        # Phase 2: held-out test metrics with the deployed TRT FP16 predictor.
        trt_metrics = _evaluate_split(
            trt_predictor,
            view,
            threshold=threshold,
            backend="tensorrt",
        )
        payload["test_metrics"] = trt_metrics.model_dump()
        print(f"Test metrics (TRT FP16): {json.dumps(trt_metrics.model_dump())}")

        # Phase 3: standalone EfficientAd TRT FP16 latency/VRAM.
        trt_stats = trt_predictor.benchmark(
            sample_frame,
            warmup=args.benchmark_warmup,
            runs=args.benchmark_runs,
        )
        payload["benchmarks"].append(
            _benchmark_entry("efficient_ad", "tensorrt_fp16", trt_stats)
        )
        trt_predictor.close()
        del trt_predictor
        _cleanup_cuda()

        # Phase 4: standalone EfficientAd PyTorch FP32 latency/VRAM.
        pt_predictor = EfficientAdPredictor(
            backend="pytorch",
            checkpoint_path=run["checkpoint_path"],
            threshold=threshold,
        )
        pt_stats = pt_predictor.benchmark(
            sample_frame,
            warmup=args.benchmark_warmup,
            runs=args.benchmark_runs,
        )
        payload["benchmarks"].append(
            _benchmark_entry("efficient_ad", "pytorch_fp32", pt_stats)
        )
        pt_predictor.close()
        del pt_predictor
        _cleanup_cuda()

        # Phase 5: combined dual-engine pipeline with both TensorRT engines resident.
        cold_dir = Settings().cold_dir
        seg_engine = cold_dir / "models" / "rfdetr_seg_nano" / "model_fp16.engine"
        seg_predictor = RFDETRSegPredictor(
            backend="tensorrt",
            engine_path=seg_engine,
            threshold=0.25,
            fast_preprocess=True,
        )
        seg_stats = seg_predictor.benchmark(
            sample_frame,
            warmup=args.benchmark_warmup,
            runs=args.benchmark_runs,
        )
        payload["benchmarks"].append(
            _benchmark_entry("rfdetr_seg", "tensorrt_fp16", seg_stats)
        )
        anomaly_predictor = EfficientAdPredictor(
            backend="tensorrt",
            engine_path=engine_path,
            threshold=threshold,
        )
        pipeline = System1PerceptionPipeline(
            seg_predictor=seg_predictor,
            anomaly_predictor=anomaly_predictor,
        )
        try:
            pipeline_output = pipeline.inspect_frame(sample_frame, glare_ratio=0.0)
            dual_stats = pipeline.benchmark_dual_engine(
                sample_frame,
                glare_ratio=0.0,
                warmup=args.benchmark_warmup,
                runs=args.benchmark_runs,
            )
            payload["dual_engine_benchmark"] = _benchmark_entry(
                "system1_dual_engine", "tensorrt_fp16", dual_stats
            )
            payload["dual_engine_benchmark"]["sample_route_decision"] = (
                pipeline_output.route_decision
            )
            payload["dual_engine_benchmark"]["sample_defect_confidence"] = (
                pipeline_output.defect_confidence
            )
            payload["dual_engine_benchmark"]["sample_class_margin"] = (
                pipeline_output.class_margin
            )
            payload["dual_engine_benchmark"]["sample_anomaly_score"] = (
                pipeline_output.anomaly.anomaly_score
            )
        finally:
            pipeline.close()

        print("Benchmark summary:")
        print(
            f"{'model':<20} {'backend':<18} {'p50_ms':>8} {'p95_ms':>8} "
            f"{'mean_ms':>8} {'peak_vram_mb':>13}"
        )
        for row in payload["benchmarks"]:
            print(
                f"{row['backend']:<20} {row['precision']:<18} "
                f"{row['p50_ms']:8.2f} {row['p95_ms']:8.2f} "
                f"{row['mean_ms']:8.2f} {row['peak_vram_mb']:13.1f}"
            )
        dual = payload["dual_engine_benchmark"]
        print(
            f"{dual['backend']:<20} {dual['precision']:<18} "
            f"{dual['p50_ms']:8.2f} {dual['p95_ms']:8.2f} "
            f"{dual['mean_ms']:8.2f} {dual['peak_vram_mb']:13.1f} "
            f"route={dual['sample_route_decision']}"
        )

    report_path = out_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote report: {report_path}")
    print(f"Total elapsed: {time.monotonic() - started:.1f}s")
    _cleanup_cuda()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

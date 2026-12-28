"""Train EfficientAd-S on synth_v1, export ONNX/TRT FP16, evaluate, and benchmark.

Example:
    uv run python scripts/train_efficient_ad.py \\
        --dataset-dir ~/.cache/sim2edge_cold/datasets/synth_v1 \\
        --max-epochs 60 --export-trt --seed 42
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel
from sklearn.metrics import roc_auc_score

from sim2edge.config import Settings
from sim2edge.perception.efficient_ad import (
    DEFAULT_ROI_AGGREGATOR,
    ROI_AGGREGATORS,
    AnomalibSplitView,
    EfficientAdPredictor,
    _cleanup_cuda,
    calibrate_operating_point,
    configure_cold_cache,
    resolve_anomalib_view,
    train_efficient_ad,
)
from sim2edge.perception.pipeline import System1PerceptionPipeline, build_pcb_roi_mask
from sim2edge.perception.rfdetr_seg import RFDETRSegPredictor

GLARE_THRESHOLD = 0.20
MAX_FCR = 0.10
DER_TARGETS: tuple[float, ...] = (0.05, 0.02)
DECISIONS: tuple[str, ...] = ("FAST_PASS", "NBV_RESCAN", "ESCALATE_AGENT")


class GlareSliceMetrics(BaseModel):
    """Held-out anomaly metrics restricted to one glare slice."""

    glare_label: str
    num_normal: int
    num_abnormal: int
    image_auroc: float | None
    pixel_auroc: float | None
    roi_pixel_auroc: float | None
    false_call_rate: float
    defect_escape_rate: float
    false_calls: int
    escapes: int
    mean_normal_score: float | None
    mean_abnormal_score: float | None


class AnomalyEvalMetrics(BaseModel):
    """Held-out anomaly detection metrics at a fixed score threshold."""

    backend: str
    split: str
    scoring: Literal["full_frame_raw", "roi_masked"]
    roi_aggregator: str | None
    glare_threshold: float
    num_normal: int
    num_abnormal: int
    threshold: float
    image_auroc: float | None
    pixel_auroc: float | None
    roi_pixel_auroc: float | None
    pixel_auroc_protocol: str
    false_call_rate: float
    defect_escape_rate: float
    false_calls: int
    escapes: int
    mean_normal_score: float
    mean_abnormal_score: float
    low_glare: GlareSliceMetrics
    high_glare: GlareSliceMetrics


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
        default=60,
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
        "--extra-train-normal-dir",
        type=Path,
        action="append",
        default=[],
        help=(
            "Extra normal-only dataset directory whose PNGs are symlinked into "
            "the training split only (never calibration/test). Repeatable."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=cold_dir / "models" / "efficient_ad_s",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--glare-threshold", type=float, default=GLARE_THRESHOLD)
    parser.add_argument("--max-fcr", type=float, default=MAX_FCR)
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


def _load_rgb(frame: Path) -> np.ndarray:
    with Image.open(frame) as opened:
        return np.asarray(opened.convert("RGB"), dtype=np.uint8)


def _load_manifest_glare(dataset_dir: Path, view: AnomalibSplitView) -> dict[str, float]:
    candidates = [
        dataset_dir.expanduser().resolve() / "manifest.jsonl",
        view.source_dir.parent / "manifest.jsonl",
    ]
    for manifest_path in candidates:
        if manifest_path.is_file():
            mapping: dict[str, float] = {}
            for line in manifest_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                mapping[str(row["frame_id"])] = float(row["glare_ratio"])
            return mapping
    raise FileNotFoundError(
        f"manifest.jsonl not found in: {', '.join(str(path) for path in candidates)}"
    )


def _glare_for(frame: Path, glare_map: dict[str, float]) -> float:
    try:
        return float(glare_map[frame.stem])
    except KeyError as exc:
        raise KeyError(f"Frame {frame.name} is missing from manifest.jsonl") from exc


def _build_seg_predictor() -> RFDETRSegPredictor:
    seg_engine = Settings().cold_dir / "models" / "rfdetr_seg_nano" / "model_fp16.engine"
    if not seg_engine.is_file():
        raise FileNotFoundError(f"RF-DETR TensorRT engine not found: {seg_engine}")
    return RFDETRSegPredictor(
        backend="tensorrt",
        engine_path=seg_engine,
        threshold=0.25,
        fast_preprocess=True,
    )


def _roi_mask_for_frame(seg_predictor: RFDETRSegPredictor, frame: Path) -> np.ndarray:
    return build_pcb_roi_mask(seg_predictor.predict(frame))


def _safe_roc_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if labels.size == 0 or scores.size == 0:
        return None
    if np.unique(labels).size < 2:
        return None
    return float(roc_auc_score(labels, scores))


def _evaluate_split(
    predictor: EfficientAdPredictor,
    seg_predictor: RFDETRSegPredictor,
    view: AnomalibSplitView,
    glare_map: dict[str, float],
    *,
    threshold: float,
    backend: str,
    scoring: Literal["full_frame_raw", "roi_masked"],
    roi_aggregator: str | None,
    glare_threshold: float = GLARE_THRESHOLD,
) -> AnomalyEvalMetrics:
    normal_frames = _sorted_frames(view.test_normal_dir)
    abnormal_frames = _sorted_frames(view.test_abnormal_dir)
    normal_roi_masks = [
        _roi_mask_for_frame(seg_predictor, frame) for frame in normal_frames
    ]
    abnormal_roi_masks = [
        _roi_mask_for_frame(seg_predictor, frame) for frame in abnormal_frames
    ]
    use_roi = scoring == "roi_masked"
    normal_scores: list[float] = []
    normal_glares: list[float] = []
    abnormal_scores: list[float] = []
    abnormal_glares: list[float] = []
    pixel_scores: list[np.ndarray] = []
    pixel_labels: list[np.ndarray] = []
    roi_pixel_scores: list[np.ndarray] = []
    roi_pixel_labels: list[np.ndarray] = []
    for frame, mask in zip(normal_frames, normal_roi_masks, strict=True):
        result = predictor.predict(
            frame,
            threshold=threshold,
            roi_mask=mask if use_roi else None,
            roi_aggregator=roi_aggregator if use_roi else None,
        )
        normal_scores.append(result.anomaly_score)
        normal_glares.append(_glare_for(frame, glare_map))
    for frame, mask in zip(abnormal_frames, abnormal_roi_masks, strict=True):
        result = predictor.predict(
            frame,
            threshold=threshold,
            return_map=True,
            roi_mask=mask if use_roi else None,
            roi_aggregator=roi_aggregator if use_roi else None,
        )
        if result.anomaly_map is None:
            raise RuntimeError("EfficientAd anomaly_map was not returned")
        abnormal_scores.append(result.anomaly_score)
        abnormal_glares.append(_glare_for(frame, glare_map))
        defect_mask = _mask_to_bool(view.test_mask_dir / frame.name)
        anomaly_map = result.anomaly_map
        pixel_scores.append(anomaly_map.ravel())
        pixel_labels.append(defect_mask.ravel())
        roi_pixel_scores.append(anomaly_map[mask])
        roi_pixel_labels.append(defect_mask[mask])

    def _slice(
        *,
        glare_label: str,
        predicate: Callable[[float], bool] | None,
    ) -> GlareSliceMetrics:
        n_idx = [
            idx
            for idx, glare in enumerate(normal_glares)
            if predicate is None or predicate(glare)
        ]
        a_idx = [
            idx
            for idx, glare in enumerate(abnormal_glares)
            if predicate is None or predicate(glare)
        ]
        normal = np.asarray([normal_scores[idx] for idx in n_idx], dtype=np.float64)
        abnormal = np.asarray([abnormal_scores[idx] for idx in a_idx], dtype=np.float64)
        labels = np.concatenate(
            [
                np.zeros(normal.size, dtype=np.int64),
                np.ones(abnormal.size, dtype=np.int64),
            ]
        )
        scores = np.concatenate([normal, abnormal])
        image_auroc = _safe_roc_auc(labels, scores)
        pixel_auroc_slice: float | None = None
        roi_pixel_auroc_slice: float | None = None
        if a_idx:
            pixel_auroc_slice = _safe_roc_auc(
                np.concatenate([pixel_labels[idx] for idx in a_idx]),
                np.concatenate([pixel_scores[idx] for idx in a_idx]),
            )
            roi_pixel_auroc_slice = _safe_roc_auc(
                np.concatenate([roi_pixel_labels[idx] for idx in a_idx]),
                np.concatenate([roi_pixel_scores[idx] for idx in a_idx]),
            )
        false_calls = int(np.count_nonzero(normal >= threshold))
        escapes = int(np.count_nonzero(abnormal < threshold))
        return GlareSliceMetrics(
            glare_label=glare_label,
            num_normal=int(normal.size),
            num_abnormal=int(abnormal.size),
            image_auroc=image_auroc,
            pixel_auroc=pixel_auroc_slice,
            roi_pixel_auroc=roi_pixel_auroc_slice,
            false_call_rate=float(false_calls / max(normal.size, 1)),
            defect_escape_rate=float(escapes / max(abnormal.size, 1)),
            false_calls=false_calls,
            escapes=escapes,
            mean_normal_score=float(normal.mean()) if normal.size else None,
            mean_abnormal_score=float(abnormal.mean()) if abnormal.size else None,
        )

    overall = _slice(glare_label="all", predicate=None)
    low_glare = _slice(
        glare_label="low_glare",
        predicate=lambda glare: glare < glare_threshold,
    )
    high_glare = _slice(
        glare_label="high_glare",
        predicate=lambda glare: glare >= glare_threshold,
    )
    return AnomalyEvalMetrics(
        backend=backend,
        split="held_out_val",
        scoring=scoring,
        roi_aggregator=roi_aggregator if use_roi else None,
        glare_threshold=float(glare_threshold),
        num_normal=overall.num_normal,
        num_abnormal=overall.num_abnormal,
        threshold=float(threshold),
        image_auroc=overall.image_auroc,
        pixel_auroc=overall.pixel_auroc,
        roi_pixel_auroc=overall.roi_pixel_auroc,
        pixel_auroc_protocol=(
            "512x512 maps vs defect masks on held-out abnormal frames; "
            "roi_pixel_auroc restricted to RF-DETR PCB+IC ROI pixels"
        ),
        false_call_rate=overall.false_call_rate,
        defect_escape_rate=overall.defect_escape_rate,
        false_calls=overall.false_calls,
        escapes=overall.escapes,
        mean_normal_score=float(
            np.mean(normal_scores) if normal_scores else 0.0
        ),
        mean_abnormal_score=float(
            np.mean(abnormal_scores) if abnormal_scores else 0.0
        ),
        low_glare=low_glare,
        high_glare=high_glare,
    )


def _calibrate_predictor(
    predictor: EfficientAdPredictor,
    seg_predictor: RFDETRSegPredictor,
    view: AnomalibSplitView,
    glare_map: dict[str, float],
    *,
    glare_threshold: float = GLARE_THRESHOLD,
    max_fcr: float = MAX_FCR,
    der_targets: Sequence[float] = DER_TARGETS,
) -> dict[str, Any]:
    all_abnormal = _sorted_frames(view.calibration_abnormal_dir)
    all_normal = _sorted_frames(view.calibration_normal_dir)
    low_abnormal = [
        frame for frame in all_abnormal if _glare_for(frame, glare_map) < glare_threshold
    ]
    low_normal = [
        frame for frame in all_normal if _glare_for(frame, glare_map) < glare_threshold
    ]
    if not low_abnormal or not low_normal:
        raise ValueError("Low-glare calibration normal and abnormal frames are required")
    abnormal_masks = {
        frame: _roi_mask_for_frame(seg_predictor, frame) for frame in low_abnormal
    }
    normal_masks = {
        frame: _roi_mask_for_frame(seg_predictor, frame) for frame in low_normal
    }
    aggregator_results: dict[str, dict[str, Any]] = {}
    aggregator_scores: dict[str, tuple[list[float], list[float]]] = {}
    for aggregator in ROI_AGGREGATORS:
        abnormal_scores = [
            predictor.score(
                frame,
                roi_mask=abnormal_masks[frame],
                roi_aggregator=aggregator,
            )
            for frame in low_abnormal
        ]
        normal_scores = [
            predictor.score(
                frame,
                roi_mask=normal_masks[frame],
                roi_aggregator=aggregator,
            )
            for frame in low_normal
        ]
        aggregator_scores[aggregator] = (abnormal_scores, normal_scores)
        labels = np.asarray(
            [0] * len(normal_scores) + [1] * len(abnormal_scores),
            dtype=np.int64,
        )
        scores = np.asarray(normal_scores + abnormal_scores, dtype=np.float64)
        auroc = _safe_roc_auc(labels, scores)
        operating = calibrate_operating_point(
            abnormal_scores,
            normal_scores,
            max_fcr=max_fcr,
            der_targets=der_targets,
        )
        aggregator_results[aggregator] = {
            "low_glare_image_auroc": float(auroc) if auroc is not None else 0.0,
            "threshold": float(operating["threshold"]),
            "calibration_der": float(operating["calibration_der"]),
            "calibration_fcr": float(operating["calibration_fcr"]),
            "youden_j": float(operating["youden_j"]),
            "f1": float(operating["f1"]),
        }
    chosen = min(
        ROI_AGGREGATORS,
        key=lambda aggregator: (
            -float(aggregator_results[aggregator]["low_glare_image_auroc"]),
            -float(aggregator_results[aggregator]["youden_j"]),
            float(aggregator_results[aggregator]["calibration_der"]),
            float(aggregator_results[aggregator]["calibration_fcr"]),
            aggregator,
        ),
    )
    predictor.roi_aggregator = chosen
    abnormal_scores, normal_scores = aggregator_scores[chosen]
    calibration = calibrate_operating_point(
        abnormal_scores,
        normal_scores,
        max_fcr=max_fcr,
        der_targets=der_targets,
    )
    calibration.update(
        {
            "roi_masked": True,
            "low_glare_only": True,
            "glare_threshold": float(glare_threshold),
            "roi_aggregator": chosen,
            "roi_aggregator_comparison": aggregator_results,
            "calibration_low_glare_abnormal": len(low_abnormal),
            "calibration_low_glare_normal": len(low_normal),
            "calibration_total_abnormal": len(all_abnormal),
            "calibration_total_normal": len(all_normal),
        }
    )
    return calibration


def _evaluate_pipeline_routing(
    pipeline: System1PerceptionPipeline,
    view: AnomalibSplitView,
    glare_map: dict[str, float],
    *,
    glare_threshold: float = GLARE_THRESHOLD,
) -> dict[str, Any]:
    def _run(frames: list[Path]) -> list[tuple[str, float]]:
        rows: list[tuple[str, float]] = []
        for frame in frames:
            glare = _glare_for(frame, glare_map)
            output = pipeline.inspect_frame(_load_rgb(frame), glare_ratio=glare)
            rows.append((output.route_decision, glare))
        return rows

    normal_rows = _run(_sorted_frames(view.test_normal_dir))
    abnormal_rows = _run(_sorted_frames(view.test_abnormal_dir))

    def _summary(
        rows: list[tuple[str, float]],
        predicate: Callable[[float], bool],
    ) -> dict[str, Any]:
        selected = [(decision, glare) for decision, glare in rows if predicate(glare)]
        total = len(selected)
        counts = {
            decision: sum(1 for item, _ in selected if item == decision)
            for decision in DECISIONS
        }
        return {
            "total": total,
            "counts": counts,
            "rates": {
                decision: (counts[decision] / total if total else 0.0)
                for decision in DECISIONS
            },
        }

    normal_summary = {
        "all": _summary(normal_rows, lambda glare: True),
        "low_glare": _summary(normal_rows, lambda glare: glare < glare_threshold),
        "high_glare": _summary(normal_rows, lambda glare: glare >= glare_threshold),
    }
    abnormal_summary = {
        "all": _summary(abnormal_rows, lambda glare: True),
        "low_glare": _summary(abnormal_rows, lambda glare: glare < glare_threshold),
        "high_glare": _summary(abnormal_rows, lambda glare: glare >= glare_threshold),
    }
    return {
        "glare_threshold": float(glare_threshold),
        "normal": normal_summary,
        "abnormal": abnormal_summary,
        "normal_fast_pass_rate": normal_summary["all"]["rates"]["FAST_PASS"],
        "low_glare_normal_fast_pass_rate": normal_summary["low_glare"]["rates"][
            "FAST_PASS"
        ],
        "low_glare_normal_escalate_rate": normal_summary["low_glare"]["rates"][
            "ESCALATE_AGENT"
        ],
    }


def _load_existing_run(
    args: argparse.Namespace,
) -> dict[str, Any]:
    out_dir = args.output_dir.expanduser().resolve()
    meta_path = out_dir / "model_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Model metadata not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    view = resolve_anomalib_view(
        args.dataset_dir,
        seed=args.seed,
        extra_train_normal_dirs=args.extra_train_normal_dir,
    )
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
    return _load_rgb(frames[0])


def _benchmark_entry(
    backend: str,
    precision: str,
    stats: Any,
) -> dict[str, Any]:
    payload = stats.model_dump() if hasattr(stats, "model_dump") else dict(stats)
    return {"backend": backend, "precision": precision, **payload}


def _print_metrics(label: str, metrics: AnomalyEvalMetrics) -> None:
    print(f"{label}: {json.dumps(metrics.model_dump())}")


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
            extra_train_normal_dirs=args.extra_train_normal_dir,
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
    glare_map = _load_manifest_glare(args.dataset_dir, view)

    payload: dict[str, Any] = {
        "epochs": meta.get("max_epochs"),
        "seed": args.seed,
        "checkpoint_path": str(run["checkpoint_path"]),
        "onnx_path": str(run["onnx_path"]),
        "engine_path": str(engine_path),
        "view_dir": str(view.view_dir),
        "extra_train_normal_dirs": view.extra_train_normal_dirs,
        "roi_aggregator": meta.get("roi_aggregator", DEFAULT_ROI_AGGREGATOR),
        "roi_masked": True,
        "glare_threshold": args.glare_threshold,
        "max_fcr": args.max_fcr,
        "der_targets": list(DER_TARGETS),
        "calibration": None,
        "roi_aggregator_comparison": None,
        "test_metrics": None,
        "raw_reference_metrics": None,
        "test_metrics_before_after": None,
        "pipeline_routing": None,
        "benchmarks": [],
        "dual_engine_benchmark": None,
    }

    if not args.skip_post_eval:
        sample_frame = _first_frame(view.test_normal_dir)
        # Phase 1: low-glare ROI-masked calibration and aggregator selection.
        _cleanup_cuda()
        trt_predictor = EfficientAdPredictor(
            backend="tensorrt",
            engine_path=engine_path,
            threshold=float(meta.get("threshold", 0.5)),
            roi_aggregator=str(meta.get("roi_aggregator", DEFAULT_ROI_AGGREGATOR)),
        )
        seg_predictor = _build_seg_predictor()
        calibration = _calibrate_predictor(
            trt_predictor,
            seg_predictor,
            view,
            glare_map,
            glare_threshold=args.glare_threshold,
            max_fcr=args.max_fcr,
            der_targets=DER_TARGETS,
        )
        threshold = float(calibration["threshold"])
        chosen_aggregator = str(calibration["roi_aggregator"])
        trt_predictor.threshold = threshold
        trt_predictor.roi_aggregator = chosen_aggregator
        meta["threshold"] = threshold
        meta["threshold_calibrated"] = True
        meta["roi_masked"] = True
        meta["roi_aggregator"] = chosen_aggregator
        meta["glare_threshold"] = args.glare_threshold
        meta["max_fcr"] = args.max_fcr
        meta["der_targets"] = list(DER_TARGETS)
        meta["calibration"] = calibration
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        payload["roi_aggregator"] = chosen_aggregator
        payload["calibration"] = calibration
        payload["roi_aggregator_comparison"] = calibration[
            "roi_aggregator_comparison"
        ]
        print(
            "Calibration: "
            f"threshold={threshold:.6f} aggregator={chosen_aggregator} "
            f"DER={calibration['calibration_der']:.4f} "
            f"FCR={calibration['calibration_fcr']:.4f}"
        )
        print(
            "Aggregator comparison: "
            f"{json.dumps(calibration['roi_aggregator_comparison'])}"
        )
        print(f"DER-bounded FCR: {json.dumps(calibration['der_bounded'])}")

        # Phase 2: held-out raw and ROI-masked metrics with the deployed TRT predictor.
        raw_metrics = _evaluate_split(
            trt_predictor,
            seg_predictor,
            view,
            glare_map,
            threshold=threshold,
            backend="tensorrt",
            scoring="full_frame_raw",
            roi_aggregator=None,
            glare_threshold=args.glare_threshold,
        )
        roi_metrics = _evaluate_split(
            trt_predictor,
            seg_predictor,
            view,
            glare_map,
            threshold=threshold,
            backend="tensorrt",
            scoring="roi_masked",
            roi_aggregator=chosen_aggregator,
            glare_threshold=args.glare_threshold,
        )
        payload["test_metrics"] = roi_metrics.model_dump()
        payload["raw_reference_metrics"] = raw_metrics.model_dump()
        payload["test_metrics_before_after"] = {
            "raw_full_frame": raw_metrics.model_dump(),
            "roi_masked": roi_metrics.model_dump(),
        }
        _print_metrics("Test metrics raw full-frame", raw_metrics)
        _print_metrics("Test metrics ROI-masked", roi_metrics)
        seg_predictor.close()
        trt_predictor.close()
        del seg_predictor, trt_predictor
        _cleanup_cuda()

        # Phase 3: standalone EfficientAd TRT FP16 latency/VRAM.
        trt_predictor = EfficientAdPredictor(
            backend="tensorrt",
            engine_path=engine_path,
            threshold=threshold,
            roi_aggregator=chosen_aggregator,
        )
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
            roi_aggregator=chosen_aggregator,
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
        seg_predictor = _build_seg_predictor()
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
            roi_aggregator=chosen_aggregator,
        )
        pipeline = System1PerceptionPipeline(
            seg_predictor=seg_predictor,
            anomaly_predictor=anomaly_predictor,
        )
        try:
            payload["pipeline_routing"] = _evaluate_pipeline_routing(
                pipeline,
                view,
                glare_map,
                glare_threshold=args.glare_threshold,
            )
            print(f"Pipeline routing: {json.dumps(payload['pipeline_routing'])}")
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

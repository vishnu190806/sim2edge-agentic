"""Fine-tune RF-DETR-Seg-Nano on synth_v1, export ONNX/TRT FP16, and benchmark.

Example:
    uv run python scripts/train_rfdetr_seg.py \\
        --dataset-dir ~/.cache/sim2edge_cold/datasets/synth_v1 \\
        --epochs 14 --batch-size 2 --grad-accum 4 --export-trt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from sim2edge.config import Settings
from sim2edge.perception.rfdetr_seg import (
    RFDETRSegPredictor,
    TrainingReport,
    cleanup_cuda,
    coco_segmentation_eval,
    predictions_to_coco,
    resolve_rfdetr_dataset_view,
    train_rfdetr_seg,
)


class BackendEvalReport(BaseModel):
    """Validation COCO metrics and latency for one inference backend."""

    backend: str
    precision: str
    num_images: int
    coco_metrics: dict[str, float]
    benchmark: dict[str, float] | None = None


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    cold_dir = Settings().cold_dir
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=cold_dir / "datasets" / "synth_v1",
        help="Source synth_v1 dataset root (containing coco_seg/) or a generated view.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=cold_dir / "models" / "rfdetr_seg_nano",
        help="Directory for checkpoints, ONNX, TensorRT engine, and reports.",
    )
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--resolution", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--export-trt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export ONNX with RF-DETR and compile a TensorRT 10 FP16 engine.",
    )
    parser.add_argument("--skip-post-eval", action="store_true")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Reuse existing checkpoint/ONNX/engine under --output-dir "
        "(re-run eval/benchmark only).",
    )
    parser.add_argument("--eval-threshold", type=float, default=0.05)
    parser.add_argument("--benchmark-warmup", type=int, default=20)
    parser.add_argument("--benchmark-runs", type=int, default=100)
    return parser.parse_args(argv)


def _evaluate_coco_with_predictor(
    predictor: RFDETRSegPredictor,
    valid_dir: Path,
    *,
    threshold: float,
    max_images: int | None = None,
) -> dict[str, float]:
    annotations_path = valid_dir / "_annotations.coco.json"
    payload = json.loads(annotations_path.read_text(encoding="utf-8"))
    predictions: list[dict[str, Any]] = []
    images = payload.get("images", [])
    if max_images is not None:
        images = images[:max_images]
    for image_info in images:
        image_path = valid_dir / str(image_info["file_name"])
        result = predictor.predict(image_path, threshold=threshold)
        predictions.extend(predictions_to_coco(int(image_info["id"]), result))
    return coco_segmentation_eval(predictions, annotations_path)


def _first_valid_image(valid_dir: Path) -> Path:
    payload = json.loads((valid_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
    image_info = payload["images"][0]
    return valid_dir / str(image_info["file_name"])


def _post_eval_and_benchmark(
    report: TrainingReport,
    *,
    threshold: float,
    warmup: int,
    runs: int,
) -> list[BackendEvalReport]:
    valid_dir = report.view.valid_dir
    sample_image = _first_valid_image(valid_dir)
    annotations_path = valid_dir / "_annotations.coco.json"
    num_images = len(json.loads(annotations_path.read_text(encoding="utf-8"))["images"])
    results: list[BackendEvalReport] = []

    # Phase 1: PyTorch FP32 only.
    cleanup_cuda()
    pt_predictor = RFDETRSegPredictor(
        backend="pytorch",
        checkpoint_path=report.checkpoint_path,
        class_names=report.class_names,
        resolution=report.resolution,
        threshold=threshold,
    )
    pt_coco = _evaluate_coco_with_predictor(pt_predictor, valid_dir, threshold=threshold)
    pt_bench = pt_predictor.benchmark(sample_image, warmup=warmup, runs=runs)
    results.append(
        BackendEvalReport(
            backend="pytorch",
            precision="fp32",
            num_images=num_images,
            coco_metrics=pt_coco,
            benchmark=pt_bench.model_dump(),
        )
    )
    pt_predictor.close()
    del pt_predictor
    cleanup_cuda()

    # Phase 2: TensorRT FP16 only (PyTorch weights released first).
    if report.engine_path is not None and report.engine_path.is_file():
        trt_predictor = RFDETRSegPredictor(
            backend="tensorrt",
            engine_path=report.engine_path,
            class_names=report.class_names,
            resolution=report.resolution,
            threshold=threshold,
        )
        trt_coco = _evaluate_coco_with_predictor(trt_predictor, valid_dir, threshold=threshold)
        trt_bench = trt_predictor.benchmark(sample_image, warmup=warmup, runs=runs)
        results.append(
            BackendEvalReport(
                backend="tensorrt",
                precision="fp16",
                num_images=num_images,
                coco_metrics=trt_coco,
                benchmark=trt_bench.model_dump(),
            )
        )
        trt_predictor.close()
        del trt_predictor
        cleanup_cuda()

    return results


def _load_existing_report(args: argparse.Namespace) -> TrainingReport:
    out_dir = args.output_dir.expanduser().resolve()
    meta_path = out_dir / "model_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Model metadata not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    view = resolve_rfdetr_dataset_view(args.dataset_dir)
    engine_value = meta.get("engine")
    engine_path = Path(engine_value) if engine_value else None
    if args.export_trt and engine_path is not None and not engine_path.is_file():
        engine_path = None
    previous_report_path = out_dir / "benchmark_report.json"
    validation_metrics: dict[str, float] = {}
    if previous_report_path.is_file():
        previous = json.loads(previous_report_path.read_text(encoding="utf-8"))
        validation_metrics = {
            str(key): float(value) for key, value in previous.get("validation_metrics", {}).items()
        }
    return TrainingReport(
        view=view,
        output_dir=out_dir,
        checkpoint_path=Path(meta["checkpoint"]),
        onnx_path=Path(meta["onnx"]),
        engine_path=engine_path,
        class_names=list(meta["classes"]),
        resolution=int(meta["resolution"]),
        epochs=int(args.epochs),
        validation_metrics=validation_metrics,
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    started = time.monotonic()
    if args.skip_train:
        report = _load_existing_report(args)
    else:
        report = train_rfdetr_seg(
            args.dataset_dir,
            args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            num_workers=args.num_workers,
            resolution=args.resolution,
            seed=args.seed,
            export_trt=args.export_trt,
        )
        print(f"Training finished in {time.monotonic() - started:.1f}s")
    print(f"Checkpoint: {report.checkpoint_path}")
    print(f"ONNX: {report.onnx_path}")
    print(f"Engine: {report.engine_path}")
    validation_json = json.dumps(report.validation_metrics, indent=2)
    print(f"Validation metrics (RF-DETR callback): {validation_json}")

    payload: dict[str, Any] = {
        "epochs": report.epochs,
        "resolution": report.resolution,
        "class_names": report.class_names,
        "checkpoint_path": str(report.checkpoint_path),
        "onnx_path": str(report.onnx_path),
        "engine_path": str(report.engine_path) if report.engine_path else None,
        "validation_metrics": report.validation_metrics,
        "backends": [],
    }

    if not args.skip_post_eval:
        backend_reports = _post_eval_and_benchmark(
            report,
            threshold=args.eval_threshold,
            warmup=args.benchmark_warmup,
            runs=args.benchmark_runs,
        )
        payload["backends"] = [item.model_dump() for item in backend_reports]
        benchmarks = {
            item.backend: item.benchmark for item in backend_reports if item.benchmark is not None
        }
        if "pytorch" in benchmarks and "tensorrt" in benchmarks:
            pt_p50 = benchmarks["pytorch"]["p50_ms"]
            trt_p50 = benchmarks["tensorrt"]["p50_ms"]
            pt_p95 = benchmarks["pytorch"]["p95_ms"]
            trt_p95 = benchmarks["tensorrt"]["p95_ms"]
            payload["speedup"] = {
                "p50": pt_p50 / trt_p50 if trt_p50 > 0 else 0.0,
                "p95": pt_p95 / trt_p95 if trt_p95 > 0 else 0.0,
            }
            print(
                "Benchmark: "
                f"PyTorch FP32 p50={pt_p50:.2f}ms p95={pt_p95:.2f}ms "
                f"peak={benchmarks['pytorch']['peak_vram_mb']:.1f}MiB | "
                f"TRT FP16 p50={trt_p50:.2f}ms p95={trt_p95:.2f}ms "
                f"peak={benchmarks['tensorrt']['peak_vram_mb']:.1f}MiB | "
                f"speedup p50={payload['speedup']['p50']:.2f}x "
                f"p95={payload['speedup']['p95']:.2f}x"
            )
        for item in backend_reports:
            print(
                f"Predictor {item.backend} ({item.precision}) COCO eval: "
                f"{json.dumps(item.coco_metrics)}"
            )

    report_path = Path(report.output_dir) / "benchmark_report.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote report: {report_path}")
    cleanup_cuda()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

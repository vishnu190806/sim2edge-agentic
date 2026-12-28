"""Unified System 1 dual-engine perception pipeline and deterministic Complexity Router."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from sim2edge.config import Settings
from sim2edge.perception.efficient_ad import (
    DEFAULT_ROI_AGGREGATOR,
    AnomalyResult,
    EfficientAdPredictor,
    _cleanup_cuda,
)
from sim2edge.perception.rfdetr_seg import RFDETRSegPredictor, SegmentationResult
from sim2edge.perception.trt_runner import LatencyStats, current_process_vram_mb

RouteDecision = Literal["FAST_PASS", "NBV_RESCAN", "ESCALATE_AGENT"]
DEFECT_CLASSES: tuple[str, ...] = ("solder_bridge", "lifted_lead", "surface_scratch")
PCB_ROI_LABELS: tuple[str, ...] = ("pcb_board", "ic_package")


class ComplexityRouterConfig(BaseModel):
    """Deterministic routing thresholds for the System 1/System 2 complexity split."""

    glare_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    mid_band_lower_fraction: float = Field(default=0.50, ge=0.0, le=1.0)
    noise_floor: float = Field(default=0.25, ge=0.0, le=1.0)
    escalate_confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    min_class_margin: float = Field(default=0.15, ge=0.0, le=1.0)


class DefectFeatures(BaseModel):
    """Filtered semantic-defect features extracted from RF-DETR segmentation output."""

    has_defect: bool
    defect_confidence: float = Field(ge=0.0, le=1.0)
    class_margin: float = Field(ge=0.0, le=1.0)
    per_class_confidence: dict[str, float] = Field(default_factory=dict)


class PerceptionOutput(BaseModel):
    """Combined segmentation, anomaly, and routing result for one 512x512 frame."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    segmentation: SegmentationResult
    anomaly: AnomalyResult
    defect_confidence: float = Field(ge=0.0, le=1.0)
    class_margin: float = Field(ge=0.0, le=1.0)
    route_decision: RouteDecision
    inference_ms: float = Field(ge=0.0)


def extract_defect_features(
    segmentation: SegmentationResult,
    *,
    defect_classes: Sequence[str] = DEFECT_CLASSES,
    noise_floor: float = 0.25,
) -> DefectFeatures:
    """Extract defect-class confidences above the live inference noise floor."""
    if not math.isfinite(noise_floor) or not 0.0 <= noise_floor <= 1.0:
        raise ValueError(f"noise_floor must be in [0, 1], got {noise_floor}")
    classes = set(defect_classes)
    per_class: dict[str, float] = {}
    for label, confidence in zip(
        segmentation.labels, segmentation.confidences, strict=True
    ):
        value = float(confidence)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite detection confidence: {value!r}")
        if label not in classes:
            continue
        if value < noise_floor:
            continue
        value = min(max(value, 0.0), 1.0)
        per_class[label] = max(per_class.get(label, 0.0), value)
    if not per_class:
        return DefectFeatures(
            has_defect=False,
            defect_confidence=0.0,
            class_margin=0.0,
            per_class_confidence={},
        )
    ranked = sorted(per_class.values(), reverse=True)
    confidence = min(max(ranked[0], 0.0), 1.0)
    runner_up = ranked[1] if len(ranked) > 1 else 0.0
    margin = min(max(confidence - runner_up, 0.0), 1.0)
    return DefectFeatures(
        has_defect=True,
        defect_confidence=float(confidence),
        class_margin=float(margin),
        per_class_confidence=per_class,
    )


def decide_route(
    *,
    anomaly_score: float,
    anomaly_threshold: float,
    glare_ratio: float,
    defect: DefectFeatures,
    config: ComplexityRouterConfig | None = None,
) -> RouteDecision:
    """Deterministically route one frame using glare, anomaly, and semantic evidence.

    Precedence:
    1. High-confidence, unambiguous semantic defect -> ``ESCALATE_AGENT`` even under glare.
    2. Glare at/above threshold without such a defect -> ``NBV_RESCAN`` before anomaly
       escalation so a specular false call repositions the camera first.
    3. Anomaly score at/above the calibrated threshold -> ``ESCALATE_AGENT``.
    4. Ambiguous semantic defect or mid-band anomaly score -> ``NBV_RESCAN``.
    5. Otherwise -> ``FAST_PASS``.
    """
    router = config or ComplexityRouterConfig()
    score = float(anomaly_score)
    threshold = float(anomaly_threshold)
    glare = float(glare_ratio)
    if not math.isfinite(score):
        raise ValueError(f"anomaly_score must be finite, got {anomaly_score!r}")
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(f"anomaly_threshold must be finite and >= 0, got {anomaly_threshold!r}")
    if not math.isfinite(glare) or not 0.0 <= glare <= 1.0:
        raise ValueError(f"glare_ratio must be finite and in [0, 1], got {glare_ratio!r}")

    high_confidence_defect = (
        defect.has_defect
        and defect.defect_confidence >= router.escalate_confidence
        and defect.class_margin >= router.min_class_margin
    )
    if high_confidence_defect:
        return "ESCALATE_AGENT"
    if glare >= router.glare_threshold:
        return "NBV_RESCAN"
    if score >= threshold:
        return "ESCALATE_AGENT"
    if defect.has_defect:
        return "NBV_RESCAN"
    mid_band_lower = router.mid_band_lower_fraction * threshold
    if threshold > 0.0 and score >= mid_band_lower:
        return "NBV_RESCAN"
    return "FAST_PASS"


def _validate_rgb_512(rgb_512: np.ndarray) -> np.ndarray:
    if not isinstance(rgb_512, np.ndarray):
        raise TypeError(f"rgb_512 must be a numpy.ndarray, got {type(rgb_512)!r}")
    if rgb_512.shape != (512, 512, 3):
        raise ValueError(f"rgb_512 must have shape (512, 512, 3), got {rgb_512.shape}")
    if rgb_512.dtype != np.uint8:
        raise ValueError(f"rgb_512 must have dtype uint8, got {rgb_512.dtype}")
    return rgb_512


def build_pcb_roi_mask(
    segmentation: SegmentationResult,
    *,
    roi_labels: Sequence[str] = PCB_ROI_LABELS,
) -> np.ndarray:
    """Build the exact ``pcb_board ∪ ic_package`` ROI mask.

    No outward dilation is applied so board/fixture border edges cannot leak
    into anomaly scoring. If the union is empty (e.g., no detection), fall back
    to the central 50% square of the frame.
    """
    if not isinstance(segmentation, SegmentationResult):
        raise TypeError("segmentation must be a SegmentationResult")
    image_size = int(segmentation.image_size)
    wanted = set(roi_labels)
    roi = np.zeros((image_size, image_size), dtype=np.bool_)
    for label, mask in zip(segmentation.labels, segmentation.masks, strict=True):
        if label in wanted:
            roi |= mask
    if not bool(roi.any()):
        margin = image_size // 4
        roi[margin : image_size - margin, margin : image_size - margin] = True
    return np.ascontiguousarray(roi, dtype=np.bool_)


class System1PerceptionPipeline:
    """Concurrent TensorRT FP16 RF-DETR-Seg and EfficientAd-S perception pipeline."""

    def __init__(
        self,
        *,
        seg_predictor: Any | None = None,
        anomaly_predictor: Any | None = None,
        router_config: ComplexityRouterConfig | None = None,
        seg_threshold: float = 0.25,
        anomaly_threshold: float | None = None,
        device: str | torch.device = "cuda:0",
        cold_dir: str | Path | None = None,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable; System1PerceptionPipeline requires CUDA")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
        self.router_config = router_config or ComplexityRouterConfig()
        self.seg_threshold = float(seg_threshold)
        self._owns_predictors = seg_predictor is None or anomaly_predictor is None

        cold_root = (
            Path(cold_dir).expanduser().resolve()
            if cold_dir is not None
            else Settings().cold_dir
        )
        if seg_predictor is None:
            seg_engine = cold_root / "models" / "rfdetr_seg_nano" / "model_fp16.engine"
            if not seg_engine.is_file():
                raise FileNotFoundError(f"RF-DETR TensorRT engine not found: {seg_engine}")
            seg_predictor = RFDETRSegPredictor(
                backend="tensorrt",
                engine_path=seg_engine,
                threshold=self.seg_threshold,
                device=self.device,
                fast_preprocess=True,
            )
        if anomaly_predictor is None:
            anomaly_dir = cold_root / "models" / "efficient_ad_s"
            anomaly_engine = anomaly_dir / "model_fp16.engine"
            if not anomaly_engine.is_file():
                raise FileNotFoundError(f"EfficientAd TensorRT engine not found: {anomaly_engine}")
            threshold = anomaly_threshold
            roi_aggregator = DEFAULT_ROI_AGGREGATOR
            meta_path = anomaly_dir / "model_meta.json"
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if threshold is None:
                    threshold = float(meta.get("threshold", 0.5))
                roi_aggregator = str(meta.get("roi_aggregator", DEFAULT_ROI_AGGREGATOR))
            anomaly_predictor = EfficientAdPredictor(
                backend="tensorrt",
                engine_path=anomaly_engine,
                threshold=0.5 if threshold is None else threshold,
                roi_aggregator=roi_aggregator,
                device=self.device,
            )
        self._seg_predictor = seg_predictor
        self._anomaly_predictor = anomaly_predictor

    def _synchronize(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def inspect_frame(
        self,
        rgb_512: np.ndarray,
        glare_ratio: float = 0.0,
    ) -> PerceptionOutput:
        """Run both TensorRT engines and deterministically route one 512x512 RGB frame."""
        _validate_rgb_512(rgb_512)
        glare = float(glare_ratio)
        if not math.isfinite(glare) or not 0.0 <= glare <= 1.0:
            raise ValueError(f"glare_ratio must be finite and in [0, 1], got {glare_ratio!r}")
        self._synchronize()
        started = time.perf_counter()
        segmentation = self._seg_predictor.predict(rgb_512)
        if not isinstance(segmentation, SegmentationResult):
            raise TypeError("seg_predictor.predict must return SegmentationResult")
        roi_mask = build_pcb_roi_mask(segmentation)
        anomaly = self._anomaly_predictor.predict(rgb_512, roi_mask=roi_mask)
        self._synchronize()
        inference_ms = (time.perf_counter() - started) * 1000.0
        if not isinstance(anomaly, AnomalyResult):
            raise TypeError("anomaly_predictor.predict must return AnomalyResult")
        defect = extract_defect_features(
            segmentation,
            noise_floor=self.router_config.noise_floor,
        )
        decision = decide_route(
            anomaly_score=anomaly.anomaly_score,
            anomaly_threshold=anomaly.threshold,
            glare_ratio=glare,
            defect=defect,
            config=self.router_config,
        )
        return PerceptionOutput(
            segmentation=segmentation,
            anomaly=anomaly,
            defect_confidence=defect.defect_confidence,
            class_margin=defect.class_margin,
            route_decision=decision,
            inference_ms=float(max(inference_ms, 0.0)),
        )

    def benchmark_dual_engine(
        self,
        sample_frame: np.ndarray,
        glare_ratio: float = 0.0,
        warmup: int = 20,
        runs: int = 100,
    ) -> LatencyStats:
        """Benchmark combined end-to-end pipeline latency and concurrent process VRAM."""
        if warmup < 0 or runs <= 0:
            raise ValueError("warmup must be >= 0 and runs must be > 0")
        _validate_rgb_512(sample_frame)
        if torch.cuda.is_available() and self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.reset_peak_memory_stats(self.device)
        for _ in range(warmup):
            self.inspect_frame(sample_frame, glare_ratio=glare_ratio)
        peak_vram = (
            current_process_vram_mb(self.device.index)
            if self.device.type == "cuda"
            else 0.0
        )
        samples_ms: list[float] = []
        for _ in range(runs):
            output = self.inspect_frame(sample_frame, glare_ratio=glare_ratio)
            samples_ms.append(output.inference_ms)
        if self.device.type == "cuda":
            peak_vram = max(peak_vram, current_process_vram_mb(self.device.index))
        if self.device.type == "cuda" and torch.cuda.is_available():
            peak_vram = max(
                peak_vram,
                float(torch.cuda.max_memory_allocated(self.device) / (1024.0**2)),
            )
        samples = np.asarray(samples_ms, dtype=np.float64)
        return LatencyStats(
            p50_ms=float(np.percentile(samples, 50)),
            p95_ms=float(np.percentile(samples, 95)),
            mean_ms=float(np.mean(samples)),
            peak_vram_mb=float(peak_vram),
        )

    def close(self) -> None:
        for predictor in (self._seg_predictor, self._anomaly_predictor):
            close = getattr(predictor, "close", None)
            if callable(close):
                close()
        _cleanup_cuda()

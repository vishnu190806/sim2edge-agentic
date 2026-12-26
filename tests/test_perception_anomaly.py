"""Complexity Router, Anomalib split view, calibration, and real-engine anomaly tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("tensorrt")
pytest.importorskip("rfdetr")
pytest.importorskip("anomalib")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from sim2edge.config import Settings  # noqa: E402
from sim2edge.perception.efficient_ad import (  # noqa: E402
    AnomalyResult,
    EfficientAdPredictor,
    _build_anomaly_result,
    build_anomalib_split_view,
    calibrate_threshold,
)
from sim2edge.perception.pipeline import (  # noqa: E402
    ComplexityRouterConfig,
    DefectFeatures,
    PerceptionOutput,
    System1PerceptionPipeline,
    decide_route,
    extract_defect_features,
)
from sim2edge.perception.rfdetr_seg import SegmentationResult, cleanup_cuda  # noqa: E402


def _segmentation(
    labels: list[str] | None = None,
    confidences: list[float] | None = None,
) -> SegmentationResult:
    labels = labels or []
    confidences = confidences or []
    count = len(labels)
    return SegmentationResult(
        labels=labels,
        class_ids=list(range(count)),
        confidences=confidences,
        boxes=[[0.0, 0.0, 16.0, 16.0] for _ in range(count)],
        masks=np.zeros((count, 512, 512), dtype=bool),
        image_size=512,
    )


def _anomaly_result(
    score: float = 0.1,
    threshold: float = 0.5,
) -> AnomalyResult:
    anomaly_map = np.zeros((512, 512), dtype=np.float32)
    anomaly_map[100, 200] = max(score, 0.0)
    return _build_anomaly_result(
        score,
        anomaly_map,
        threshold=threshold,
        include_map=False,
    )


def _write_split_source(root: Path) -> None:
    for directory in ("normal", "abnormal", "mask"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    for part in range(10):
        for view in range(4):
            name = f"train_p{part:04d}_v{view:02d}.png"
            Image.new("RGB", (8, 8), color=(part * 10, view * 20, 30)).save(
                root / "normal" / name
            )
    for part in range(100, 102):
        for view in range(4):
            name = f"val_p{part:04d}_v{view:02d}.png"
            Image.new("RGB", (8, 8), color=(10, 20, 30)).save(root / "normal" / name)
    for group_prefix, start in (("train", 200), ("val", 300)):
        for part in range(start, start + 3):
            for view in range(4):
                name = f"{group_prefix}_p{part:04d}_v{view:02d}.png"
                Image.new("RGB", (8, 8), color=(80, 20, 20)).save(
                    root / "abnormal" / name
                )
                Image.new("L", (8, 8), color=255).save(root / "mask" / name)


def test_anomaly_result_localization_stats_and_validation() -> None:
    anomaly_map = np.zeros((512, 512), dtype=np.float32)
    anomaly_map[100, 200] = 1.0
    anomaly_map[101, 200] = 0.75
    anomaly_map[100, 201] = 0.25

    result = _build_anomaly_result(
        0.9,
        anomaly_map,
        threshold=0.5,
        include_map=True,
    )

    assert result.anomaly_score == pytest.approx(0.9)
    assert result.threshold == pytest.approx(0.5)
    assert result.is_anomalous is True
    assert result.peak_score == pytest.approx(1.0)
    assert result.peak_xy_norm == pytest.approx((200 / 511, 100 / 511))
    assert result.map_mean == pytest.approx(2.0 / (512 * 512))
    assert result.map_std == pytest.approx(np.std(anomaly_map))
    assert result.high_anomaly_area_ratio == pytest.approx(2.0 / (512 * 512))
    assert result.anomaly_map is not None
    assert result.anomaly_map.shape == (512, 512)
    assert result.anomaly_map.dtype == np.float32

    low = _build_anomaly_result(0.2, anomaly_map, threshold=0.5, include_map=False)
    assert low.is_anomalous is False
    assert low.anomaly_map is None

    with pytest.raises(ValueError, match="finite"):
        AnomalyResult(
            anomaly_score=float("nan"),
            is_anomalous=False,
            threshold=0.5,
            peak_score=0.1,
            peak_xy_norm=(0.5, 0.5),
            map_mean=0.1,
            map_std=0.0,
            high_anomaly_area_ratio=0.0,
        )
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        AnomalyResult(
            anomaly_score=0.1,
            is_anomalous=False,
            threshold=0.5,
            peak_score=0.1,
            peak_xy_norm=(0.5, 1.5),
            map_mean=0.1,
            map_std=0.0,
            high_anomaly_area_ratio=0.0,
        )
    with pytest.raises(ValueError, match="float32"):
        AnomalyResult(
            anomaly_score=0.1,
            is_anomalous=False,
            threshold=0.5,
            peak_score=0.1,
            peak_xy_norm=(0.5, 0.5),
            map_mean=0.1,
            map_std=0.0,
            high_anomaly_area_ratio=0.0,
            anomaly_map=np.zeros((512, 512), dtype=np.float64),
        )


def test_calibrate_threshold_guarantees_target_der_and_is_deterministic() -> None:
    scores = np.linspace(0.0, 1.0, 500).tolist()

    first = calibrate_threshold(scores, target_der=0.02)
    second = calibrate_threshold(scores, target_der=0.02)

    assert first == second
    assert first["calibration_der"] <= 0.02
    assert first["calibration_escapes"] == 10
    assert first["threshold"] == pytest.approx(scores[10])
    assert first["calibration_count"] == 500

    with pytest.raises(ValueError, match="empty"):
        calibrate_threshold([])
    with pytest.raises(ValueError, match="finite"):
        calibrate_threshold([0.1, float("nan")])
    with pytest.raises(ValueError, match="target_der"):
        calibrate_threshold([0.1, 0.2], target_der=1.0)


def test_build_anomalib_split_view_is_symlink_only_and_part_disjoint(
    tmp_path: Path,
) -> None:
    source = tmp_path / "raw_anomalib_pcb"
    _write_split_source(source)
    view_dir = tmp_path / "anomalib_view"
    source_counts = {
        directory: len(list((source / directory).glob("*.png")))
        for directory in ("normal", "abnormal", "mask")
    }

    view = build_anomalib_split_view(
        source,
        view_dir,
        seed=42,
        calibration_normal_parts=2,
    )

    assert view.counts == {
        "train/normal": 32,
        "calibration/normal": 8,
        "calibration/abnormal": 12,
        "calibration/mask": 12,
        "test/normal": 8,
        "test/abnormal": 12,
        "test/mask": 12,
    }
    assert len(view.train_normal_parts) == 8
    assert len(view.calibration_normal_parts) == 2
    assert set(view.train_normal_parts).isdisjoint(view.calibration_normal_parts)
    assert set(view.test_normal_parts) == {"0100", "0101"}
    pngs = list(view_dir.rglob("*.png"))
    assert pngs
    assert all(path.is_symlink() for path in pngs)
    assert not any(path.is_file() and not path.is_symlink() for path in pngs)
    for path in pngs:
        original = source / ("normal" if "normal" in path.parts else path.parent.name) / path.name
        if path.parent.name == "mask":
            original = source / "mask" / path.name
        elif "abnormal" in path.parts:
            original = source / "abnormal" / path.name
        assert os.path.samefile(path, original)

    manifest = json.loads(view.manifest_path.read_text(encoding="utf-8"))
    assert manifest["symlink_only"] is True
    assert manifest["counts"] == view.counts
    assert manifest["train_normal_parts"] == view.train_normal_parts
    assert manifest["calibration_normal_parts_ids"] == view.calibration_normal_parts
    assert source_counts == {
        directory: len(list((source / directory).glob("*.png")))
        for directory in ("normal", "abnormal", "mask")
    }

    rebuilt = build_anomalib_split_view(
        source,
        view_dir,
        seed=42,
        calibration_normal_parts=2,
    )
    assert rebuilt.train_normal_parts == view.train_normal_parts
    assert rebuilt.calibration_normal_parts == view.calibration_normal_parts


def test_extract_defect_features_applies_noise_floor_and_margin() -> None:
    seg = _segmentation(
        ["pcb_board", "solder_bridge", "lifted_lead", "surface_scratch"],
        [0.99, 0.80, 0.70, 0.24],
    )
    features = extract_defect_features(seg, noise_floor=0.25)
    assert features.has_defect is True
    assert features.defect_confidence == pytest.approx(0.80)
    assert features.class_margin == pytest.approx(0.10)
    assert set(features.per_class_confidence) == {"solder_bridge", "lifted_lead"}

    ignored = extract_defect_features(
        _segmentation(["solder_bridge"], [0.24]),
        noise_floor=0.25,
    )
    assert ignored.has_defect is False
    assert ignored.defect_confidence == 0.0
    assert ignored.class_margin == 0.0

    boundary = extract_defect_features(
        _segmentation(["solder_bridge"], [0.25]),
        noise_floor=0.25,
    )
    assert boundary.has_defect is True
    assert boundary.defect_confidence == pytest.approx(0.25)
    assert boundary.class_margin == pytest.approx(0.25)

    single = extract_defect_features(
        _segmentation(["surface_scratch"], [0.9]),
        noise_floor=0.25,
    )
    assert single.class_margin == pytest.approx(0.9)


def test_complexity_router_fast_pass_and_mid_band_rescan() -> None:
    clean = DefectFeatures(has_defect=False, defect_confidence=0.0, class_margin=0.0)
    fast = decide_route(
        anomaly_score=0.04,
        anomaly_threshold=0.5,
        glare_ratio=0.0,
        defect=clean,
        config=ComplexityRouterConfig(),
    )
    mid_band = decide_route(
        anomaly_score=0.30,
        anomaly_threshold=0.5,
        glare_ratio=0.0,
        defect=clean,
    )
    just_above_band = decide_route(
        anomaly_score=0.24,
        anomaly_threshold=0.5,
        glare_ratio=0.0,
        defect=clean,
    )
    assert fast == "FAST_PASS"
    assert mid_band == "NBV_RESCAN"
    assert just_above_band == "FAST_PASS"


def test_complexity_router_glare_precedes_anomaly_escalation() -> None:
    clean = DefectFeatures(has_defect=False, defect_confidence=0.0, class_margin=0.0)
    glare_anomaly = decide_route(
        anomaly_score=0.9,
        anomaly_threshold=0.5,
        glare_ratio=0.25,
        defect=clean,
    )
    glare_ambiguous_defect = decide_route(
        anomaly_score=0.9,
        anomaly_threshold=0.5,
        glare_ratio=0.3,
        defect=DefectFeatures(has_defect=True, defect_confidence=0.5, class_margin=0.5),
    )
    assert glare_anomaly == "NBV_RESCAN"
    assert glare_ambiguous_defect == "NBV_RESCAN"


def test_complexity_router_escalates_semantic_defect_and_persistent_anomaly() -> None:
    clean = DefectFeatures(has_defect=False, defect_confidence=0.0, class_margin=0.0)
    persistent = decide_route(
        anomaly_score=0.6,
        anomaly_threshold=0.5,
        glare_ratio=0.1,
        defect=clean,
    )
    high_conf_defect_under_glare = decide_route(
        anomaly_score=0.1,
        anomaly_threshold=0.5,
        glare_ratio=0.8,
        defect=DefectFeatures(has_defect=True, defect_confidence=0.8, class_margin=0.8),
    )
    ambiguous_class = decide_route(
        anomaly_score=0.1,
        anomaly_threshold=0.5,
        glare_ratio=0.0,
        defect=DefectFeatures(has_defect=True, defect_confidence=0.9, class_margin=0.10),
    )
    mid_confidence = decide_route(
        anomaly_score=0.1,
        anomaly_threshold=0.5,
        glare_ratio=0.0,
        defect=DefectFeatures(has_defect=True, defect_confidence=0.74, class_margin=0.5),
    )
    assert persistent == "ESCALATE_AGENT"
    assert high_conf_defect_under_glare == "ESCALATE_AGENT"
    assert ambiguous_class == "NBV_RESCAN"
    assert mid_confidence == "NBV_RESCAN"


def test_complexity_router_validation_and_determinism() -> None:
    clean = DefectFeatures(has_defect=False, defect_confidence=0.0, class_margin=0.0)
    kwargs = {
        "anomaly_score": 0.3,
        "anomaly_threshold": 0.5,
        "glare_ratio": 0.05,
        "defect": clean,
    }
    outputs = {decide_route(**kwargs) for _ in range(5)}
    assert outputs == {"NBV_RESCAN"}

    with pytest.raises(ValueError, match="glare_ratio"):
        decide_route(**{**kwargs, "glare_ratio": 1.5})
    with pytest.raises(ValueError, match="anomaly_score"):
        decide_route(**{**kwargs, "anomaly_score": float("nan")})
    with pytest.raises(ValueError, match="anomaly_threshold"):
        decide_route(**{**kwargs, "anomaly_threshold": -0.1})


class _StubSegPredictor:
    def __init__(self, result: SegmentationResult) -> None:
        self.result = result
        self.closed = False

    def predict(self, image: np.ndarray) -> SegmentationResult:
        del image
        return self.result

    def close(self) -> None:
        self.closed = True


class _StubAnomalyPredictor:
    def __init__(self, result: AnomalyResult) -> None:
        self.result = result
        self.closed = False

    def predict(self, image: np.ndarray) -> AnomalyResult:
        del image
        return self.result

    def close(self) -> None:
        self.closed = True


def test_pipeline_inspect_frame_routes_with_injected_predictors() -> None:
    frame = np.zeros((512, 512, 3), dtype=np.uint8)
    clean_seg = _StubSegPredictor(_segmentation(["pcb_board"], [0.99]))
    fast_anomaly = _StubAnomalyPredictor(_anomaly_result(score=0.05, threshold=0.5))
    pipeline = System1PerceptionPipeline(
        seg_predictor=clean_seg,
        anomaly_predictor=fast_anomaly,
        device="cpu",
    )
    try:
        output = pipeline.inspect_frame(frame, glare_ratio=0.0)
        assert isinstance(output, PerceptionOutput)
        assert output.route_decision == "FAST_PASS"
        assert output.defect_confidence == 0.0
        assert output.class_margin == 0.0
        assert output.inference_ms >= 0.0
        glare_output = pipeline.inspect_frame(frame, glare_ratio=0.25)
        assert glare_output.route_decision == "NBV_RESCAN"
    finally:
        pipeline.close()
    assert clean_seg.closed is True
    assert fast_anomaly.closed is True

    defect_seg = _StubSegPredictor(
        _segmentation(["solder_bridge", "lifted_lead"], [0.9, 0.7])
    )
    anomaly_seg = _StubAnomalyPredictor(_anomaly_result(score=0.1, threshold=0.5))
    pipeline = System1PerceptionPipeline(
        seg_predictor=defect_seg,
        anomaly_predictor=anomaly_seg,
        device="cpu",
    )
    try:
        output = pipeline.inspect_frame(frame, glare_ratio=0.0)
        assert output.route_decision == "ESCALATE_AGENT"
        assert output.defect_confidence == pytest.approx(0.9)
        assert output.class_margin == pytest.approx(0.2)
        with pytest.raises(ValueError, match="shape"):
            pipeline.inspect_frame(np.zeros((256, 256, 3), dtype=np.uint8))
        with pytest.raises(ValueError, match="dtype"):
            pipeline.inspect_frame(np.zeros((512, 512, 3), dtype=np.float32))
        with pytest.raises(ValueError, match="glare_ratio"):
            pipeline.inspect_frame(frame, glare_ratio=float("nan"))
    finally:
        pipeline.close()


def _held_out_anomaly_frame() -> Path | None:
    settings = Settings()
    anomaly_dir = settings.cold_dir / "datasets" / "synth_v1" / "anomalib_view" / "test"
    abnormal = sorted((anomaly_dir / "abnormal").glob("*.png"))
    if not abnormal:
        return None
    normal = sorted((anomaly_dir / "normal").glob("*.png"))
    # Use an abnormal held-out frame so localization stats are non-trivial.
    del normal
    return abnormal[0]


def test_real_efficient_ad_pytorch_trt_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required for TensorRT execution")
    settings = Settings()
    model_dir = settings.cold_dir / "models" / "efficient_ad_s"
    meta_path = model_dir / "model_meta.json"
    if not meta_path.is_file():
        pytest.skip(f"EfficientAd metadata not present at {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    checkpoint = Path(meta["checkpoint"])
    engine = Path(meta["engine"])
    frame = _held_out_anomaly_frame()
    if not checkpoint.is_file() or not engine.is_file() or frame is None:
        pytest.skip("EfficientAd checkpoint/engine or held-out frame is missing")

    threshold = float(meta["threshold"])
    cleanup_cuda()
    pt_predictor = EfficientAdPredictor(
        backend="pytorch",
        checkpoint_path=checkpoint,
        threshold=threshold,
    )
    trt_predictor = EfficientAdPredictor(
        backend="tensorrt",
        engine_path=engine,
        threshold=threshold,
    )
    try:
        pt_result = pt_predictor.predict(frame, return_map=True)
        trt_result = trt_predictor.predict(frame, return_map=True)
        assert abs(pt_result.anomaly_score - trt_result.anomaly_score) <= 0.02
        assert abs(pt_result.peak_score - trt_result.peak_score) <= 0.02
        assert pt_result.is_anomalous == trt_result.is_anomalous
        assert pt_result.anomaly_map is not None
        assert trt_result.anomaly_map is not None
        assert pt_result.anomaly_map.shape == (512, 512)
        assert trt_result.anomaly_map.shape == (512, 512)
        correlation = float(
            np.corrcoef(
                pt_result.anomaly_map.ravel(),
                trt_result.anomaly_map.ravel(),
            )[0, 1]
        )
        assert correlation > 0.995
        assert abs(pt_result.peak_xy_norm[0] - trt_result.peak_xy_norm[0]) <= 2 / 511
        assert abs(pt_result.peak_xy_norm[1] - trt_result.peak_xy_norm[1]) <= 2 / 511
    finally:
        pt_predictor.close()
        trt_predictor.close()
        cleanup_cuda()


def test_real_dual_engine_pipeline_under_two_gb_vram() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required for TensorRT execution")
    settings = Settings()
    seg_engine = settings.cold_dir / "models" / "rfdetr_seg_nano" / "model_fp16.engine"
    anomaly_engine = settings.cold_dir / "models" / "efficient_ad_s" / "model_fp16.engine"
    view_dir = settings.cold_dir / "datasets" / "synth_v1" / "anomalib_view"
    normal_frames = sorted((view_dir / "test" / "normal").glob("*.png"))
    if (
        not seg_engine.is_file()
        or not anomaly_engine.is_file()
        or not normal_frames
    ):
        pytest.skip("Dual-engine artifacts or held-out frame are missing")

    with Image.open(normal_frames[0]) as opened:
        frame = np.asarray(opened.convert("RGB"), dtype=np.uint8)
    assert frame.shape == (512, 512, 3)
    cleanup_cuda()
    pipeline = System1PerceptionPipeline()
    try:
        output = pipeline.inspect_frame(frame, glare_ratio=0.0)
        assert isinstance(output, PerceptionOutput)
        assert output.route_decision in ("FAST_PASS", "NBV_RESCAN", "ESCALATE_AGENT")
        assert output.segmentation.masks.shape == (
            len(output.segmentation.labels),
            512,
            512,
        )
        assert output.anomaly.anomaly_map is None
        assert 0.0 <= output.defect_confidence <= 1.0
        assert 0.0 <= output.class_margin <= 1.0
        assert output.inference_ms > 0.0
        stats = pipeline.benchmark_dual_engine(
            frame,
            glare_ratio=0.0,
            warmup=20,
            runs=100,
        )
        print(
            "Dual-engine benchmark: "
            f"p50={stats.p50_ms:.2f}ms p95={stats.p95_ms:.2f}ms "
            f"peak_vram={stats.peak_vram_mb:.1f}MiB "
            f"route={output.route_decision}"
        )
        assert stats.peak_vram_mb < 2048.0
        assert stats.p50_ms > 0.0
        assert stats.p95_ms >= stats.p50_ms
        assert stats.p50_ms < 6.5
        assert stats.p95_ms < 6.5
    finally:
        pipeline.close()
        cleanup_cuda()


def test_router_config_defaults_and_feature_type_guards() -> None:
    config = ComplexityRouterConfig()
    assert config.glare_threshold == pytest.approx(0.20)
    assert config.noise_floor == pytest.approx(0.25)
    assert config.escalate_confidence == pytest.approx(0.75)
    assert config.min_class_margin == pytest.approx(0.15)
    bad_features: dict[str, Any] = {
        "has_defect": True,
        "defect_confidence": 0.8,
        "class_margin": 0.2,
    }
    with pytest.raises(ValueError):
        DefectFeatures(**{**bad_features, "defect_confidence": 1.2})

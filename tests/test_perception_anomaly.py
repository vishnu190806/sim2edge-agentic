"""Complexity Router, Anomalib split view, calibration, and real-engine anomaly tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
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
    calibrate_operating_point,
    calibrate_threshold,
)
from sim2edge.perception.pipeline import (  # noqa: E402
    ComplexityRouterConfig,
    DefectFeatures,
    PerceptionOutput,
    System1PerceptionPipeline,
    build_pcb_roi_mask,
    decide_route,
    extract_defect_features,
)
from sim2edge.perception.rfdetr_seg import (  # noqa: E402
    RFDETRSegPredictor,
    SegmentationResult,
    cleanup_cuda,
)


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


class _FixedAnomalyModel(torch.nn.Module):
    def __init__(self, anomaly_map: np.ndarray, pred_score: float = 5.0) -> None:
        super().__init__()
        self.register_buffer(
            "fixed_map",
            torch.from_numpy(np.asarray(anomaly_map, dtype=np.float32))
            .unsqueeze(0)
            .unsqueeze(0),
        )
        self.fixed_score = float(pred_score)

    def forward(self, batch: torch.Tensor) -> Any:
        batch_size = int(batch.shape[0])
        anomaly_map = self.fixed_map.expand(batch_size, -1, -1, -1)
        pred_score = torch.full(
            (batch_size, 1),
            self.fixed_score,
            dtype=torch.float32,
            device=anomaly_map.device,
        )
        return SimpleNamespace(pred_score=pred_score, anomaly_map=anomaly_map)


def test_roi_masked_scoring_suppresses_out_of_board_spike() -> None:
    anomaly_map = np.zeros((512, 512), dtype=np.float32)
    anomaly_map[0, 0] = 5.0
    anomaly_map[128:384, 128:384] = 0.1
    anomaly_map[250, 250] = 0.3
    roi = np.zeros((512, 512), dtype=np.bool_)
    roi[128:384, 128:384] = True
    model = _FixedAnomalyModel(anomaly_map, pred_score=5.0)
    predictor = EfficientAdPredictor(
        backend="pytorch",
        model=model,
        threshold=0.5,
        image_size=512,
        roi_aggregator="max",
        device="cpu",
    )
    frame = np.zeros((512, 512, 3), dtype=np.uint8)
    try:
        raw = predictor.predict(frame)
        masked_default = predictor.predict(frame, roi_mask=roi)
        masked = predictor.predict(frame, threshold=0.2, roi_mask=roi)

        assert raw.anomaly_score == pytest.approx(5.0)
        assert raw.is_anomalous is True
        assert raw.peak_xy_norm == pytest.approx((0.0, 0.0))
        assert masked_default.anomaly_score == pytest.approx(0.3)
        assert masked_default.is_anomalous is False
        assert masked.anomaly_score == pytest.approx(0.3)
        assert masked.is_anomalous is True
        assert masked.peak_score == pytest.approx(0.3)
        assert masked.peak_xy_norm == pytest.approx((250 / 511, 250 / 511))

        roi_values = anomaly_map[roi]
        assert masked.map_mean == pytest.approx(float(roi_values.mean()))
        assert masked.map_std == pytest.approx(float(roi_values.std()))
        assert masked.high_anomaly_area_ratio == pytest.approx(
            float(np.mean(roi_values >= 0.2))
        )
        assert masked.high_anomaly_area_ratio < 0.01

        top32 = predictor.predict(
            frame,
            threshold=0.2,
            roi_mask=roi,
            roi_aggregator="top32_mean",
        )
        p99_8 = predictor.predict(
            frame,
            threshold=0.2,
            roi_mask=roi,
            roi_aggregator="p99_8",
        )
        assert top32.anomaly_score == pytest.approx((0.3 + 31 * 0.1) / 32)
        assert p99_8.anomaly_score == pytest.approx(
            float(np.quantile(roi_values, 0.998))
        )
        assert predictor.score(frame) == pytest.approx(5.0)
        assert predictor.score(frame, roi_mask=roi) == pytest.approx(0.3)

        with pytest.raises(ValueError, match="shape"):
            predictor.predict(
                frame,
                roi_mask=np.ones((256, 256), dtype=np.bool_),
            )
        with pytest.raises(ValueError, match="dtype"):
            predictor.predict(
                frame,
                roi_mask=np.ones((512, 512), dtype=np.uint8),
            )
        with pytest.raises(ValueError, match="at least one"):
            predictor.predict(
                frame,
                roi_mask=np.zeros((512, 512), dtype=np.bool_),
            )
        with pytest.raises(TypeError, match="numpy"):
            predictor.predict(frame, roi_mask=[[True]])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="aggregator"):
            predictor.predict(frame, roi_mask=roi, roi_aggregator="bogus")
        with pytest.raises(ValueError, match="aggregator"):
            EfficientAdPredictor(
                backend="pytorch",
                model=model,
                roi_aggregator="bogus",
                device="cpu",
            )
    finally:
        predictor.close()


def test_calibrate_operating_point_bounded_fcr_and_der_bounds() -> None:
    abnormal = [0.8] * 200 + [0.2] * 24
    normal = [0.1] * 18 + [0.5] * 3

    first = calibrate_operating_point(abnormal, normal, max_fcr=0.10)
    second = calibrate_operating_point(abnormal, normal, max_fcr=0.10)

    assert first == second
    assert first["threshold"] == pytest.approx(0.8)
    assert first["criterion"] == "bounded_fcr_youden_j"
    assert first["calibration_fcr"] == pytest.approx(0.0)
    assert first["calibration_false_calls"] == 0
    assert first["calibration_der"] == pytest.approx(24 / 224)
    assert first["calibration_escapes"] == 24
    assert first["calibration_count"] == 224
    assert first["calibration_normal_count"] == 21
    assert first["youden_j"] == pytest.approx(1.0 - 24 / 224)
    assert set(first["der_bounded"]) == {"der_le_0.05", "der_le_0.02"}
    for key, target in (("der_le_0.05", 0.05), ("der_le_0.02", 0.02)):
        entry = first["der_bounded"][key]
        assert entry["target_der"] == pytest.approx(target)
        assert entry["calibration_der"] <= target + 1e-12
        assert entry["threshold"] >= 0.0
        assert "calibration_fcr" in entry

    reversed_op = calibrate_operating_point([0.1] * 100, [0.9] * 20, max_fcr=1.0)
    assert reversed_op["criterion"] == "bounded_fcr_f1"
    assert reversed_op["threshold"] == pytest.approx(0.1)

    with pytest.raises(ValueError, match="empty"):
        calibrate_operating_point([], [0.1])
    with pytest.raises(ValueError, match="empty"):
        calibrate_operating_point([0.1], [])
    with pytest.raises(ValueError, match="finite"):
        calibrate_operating_point([float("nan")], [0.1])
    with pytest.raises(ValueError, match="finite"):
        calibrate_operating_point([0.1], [float("inf")])
    with pytest.raises(ValueError, match="max_fcr"):
        calibrate_operating_point([0.1], [0.1], max_fcr=1.5)
    with pytest.raises(ValueError, match="der_targets"):
        calibrate_operating_point([0.1], [0.1], der_targets=(1.0,))


def test_build_pcb_roi_mask_uses_exact_union_with_central_fallback() -> None:
    masks = np.zeros((3, 512, 512), dtype=np.bool_)
    masks[0, 50:150, 60:160] = True
    masks[1, 200:260, 210:270] = True
    masks[2, 400:450, 400:450] = True
    seg = SegmentationResult(
        labels=["pcb_board", "ic_package", "surface_scratch"],
        class_ids=[0, 1, 2],
        confidences=[0.99, 0.95, 0.9],
        boxes=[[60, 50, 100, 100], [210, 200, 60, 60], [400, 400, 50, 50]],
        masks=masks,
        image_size=512,
    )
    roi = build_pcb_roi_mask(seg)
    assert roi.dtype == np.bool_
    assert roi.shape == (512, 512)
    assert np.array_equal(roi, masks[0] | masks[1])
    assert not bool(roi[masks[2]].any())

    central = np.zeros((512, 512), dtype=np.bool_)
    central[128:384, 128:384] = True
    assert np.array_equal(build_pcb_roi_mask(_segmentation([], [])), central)
    assert np.array_equal(
        build_pcb_roi_mask(_segmentation(["pcb_board", "ic_package"], [0.9, 0.8])),
        central,
    )
    with pytest.raises(TypeError, match="SegmentationResult"):
        build_pcb_roi_mask("not-a-segmentation")  # type: ignore[arg-type]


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


def test_build_anomalib_split_view_extra_normals_are_training_only(
    tmp_path: Path,
) -> None:
    source = tmp_path / "raw_anomalib_pcb"
    _write_split_source(source)
    extra_root = tmp_path / "extra_normal"
    extra_normal = extra_root / "anomalib_pcb" / "normal"
    extra_normal.mkdir(parents=True)
    for index in range(3):
        (extra_normal / f"train_p{index:04d}_v00.png").write_bytes(b"extra")

    view = build_anomalib_split_view(
        source,
        tmp_path / "anomalib_view",
        seed=42,
        calibration_normal_parts=2,
        extra_train_normal_dirs=[extra_root],
    )

    assert view.counts == {
        "train/normal": 35,
        "calibration/normal": 8,
        "calibration/abnormal": 12,
        "calibration/mask": 12,
        "test/normal": 8,
        "test/abnormal": 12,
        "test/mask": 12,
    }
    extra_links = sorted(view.train_normal_dir.glob("extra0_*.png"))
    assert len(extra_links) == 3
    assert all(link.is_symlink() for link in extra_links)
    assert all(
        link.resolve().is_relative_to(extra_normal.resolve()) for link in extra_links
    )
    source_normal = (source / "normal").resolve()
    for split_dir in (view.calibration_normal_dir, view.test_normal_dir):
        split_links = list(split_dir.glob("*.png"))
        assert split_links
        assert all(link.resolve().is_relative_to(source_normal) for link in split_links)
        assert not any(link.name.startswith("extra") for link in split_links)
    assert view.extra_train_normal_dirs == [str(extra_normal.resolve())]
    manifest = json.loads(view.manifest_path.read_text(encoding="utf-8"))
    assert manifest["extra_train_normal_frames"] == 3
    assert manifest["extra_train_normal_dirs"] == [str(extra_normal.resolve())]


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
        self.roi_masks: list[np.ndarray | None] = []

    def predict(
        self,
        image: np.ndarray,
        *,
        threshold: float | None = None,
        return_map: bool = False,
        roi_mask: np.ndarray | None = None,
        roi_aggregator: str | None = None,
    ) -> AnomalyResult:
        del image, threshold, return_map, roi_aggregator
        self.roi_masks.append(roi_mask)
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
        assert fast_anomaly.roi_masks
        assert fast_anomaly.roi_masks[-1] is not None
        fallback_roi = fast_anomaly.roi_masks[-1]
        assert fallback_roi is not None
        assert int(fallback_roi.sum()) == 256 * 256
        assert fallback_roi[128:384, 128:384].all()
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


def test_pipeline_passes_exact_roi_and_routes_calibrated_low_glare_fast_pass() -> None:
    frame = np.zeros((512, 512, 3), dtype=np.uint8)
    masks = np.zeros((2, 512, 512), dtype=np.bool_)
    masks[0, 160:350, 170:360] = True
    masks[1, 220:280, 230:290] = True
    seg_result = SegmentationResult(
        labels=["pcb_board", "ic_package"],
        class_ids=[0, 1],
        confidences=[0.99, 0.95],
        boxes=[[170.0, 160.0, 190.0, 190.0], [230.0, 220.0, 60.0, 60.0]],
        masks=masks,
        image_size=512,
    )
    seg_predictor = _StubSegPredictor(seg_result)
    anomaly_predictor = _StubAnomalyPredictor(
        _anomaly_result(score=0.05, threshold=0.5)
    )
    pipeline = System1PerceptionPipeline(
        seg_predictor=seg_predictor,
        anomaly_predictor=anomaly_predictor,
        router_config=ComplexityRouterConfig(glare_threshold=0.20),
        device="cpu",
    )
    try:
        output = pipeline.inspect_frame(frame, glare_ratio=0.10)
        assert output.route_decision == "FAST_PASS"
        assert anomaly_predictor.roi_masks
        passed_mask = anomaly_predictor.roi_masks[-1]
        assert passed_mask is not None
        assert np.array_equal(passed_mask, masks[0] | masks[1])

        anomaly_predictor.result = _anomaly_result(score=0.30, threshold=0.5)
        assert pipeline.inspect_frame(frame, glare_ratio=0.10).route_decision == "NBV_RESCAN"
        assert pipeline.inspect_frame(frame, glare_ratio=0.25).route_decision == "NBV_RESCAN"
        anomaly_predictor.result = _anomaly_result(score=0.80, threshold=0.5)
        assert pipeline.inspect_frame(frame, glare_ratio=0.10).route_decision == "ESCALATE_AGENT"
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
    seg_engine = settings.cold_dir / "models" / "rfdetr_seg_nano" / "model_fp16.engine"
    frame = _held_out_anomaly_frame()
    if (
        not checkpoint.is_file()
        or not engine.is_file()
        or not seg_engine.is_file()
        or frame is None
    ):
        pytest.skip("EfficientAd checkpoint/engine, seg engine, or held-out frame is missing")

    threshold = float(meta["threshold"])
    roi_aggregator = str(meta.get("roi_aggregator", "max"))
    cleanup_cuda()
    pt_predictor = EfficientAdPredictor(
        backend="pytorch",
        checkpoint_path=checkpoint,
        threshold=threshold,
        roi_aggregator=roi_aggregator,
    )
    trt_predictor = EfficientAdPredictor(
        backend="tensorrt",
        engine_path=engine,
        threshold=threshold,
        roi_aggregator=roi_aggregator,
    )
    seg_predictor = RFDETRSegPredictor(
        backend="tensorrt",
        engine_path=seg_engine,
        threshold=0.25,
        fast_preprocess=True,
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

        with Image.open(frame) as opened:
            rgb = np.asarray(opened.convert("RGB"), dtype=np.uint8)
        roi_mask = build_pcb_roi_mask(seg_predictor.predict(rgb))
        assert roi_mask.any()
        pt_roi = pt_predictor.predict(
            frame,
            return_map=True,
            roi_mask=roi_mask,
            roi_aggregator=roi_aggregator,
        )
        trt_roi = trt_predictor.predict(
            frame,
            return_map=True,
            roi_mask=roi_mask,
            roi_aggregator=roi_aggregator,
        )
        assert abs(pt_roi.anomaly_score - trt_roi.anomaly_score) <= 0.02
        assert abs(pt_roi.peak_score - trt_roi.peak_score) <= 0.02
        assert pt_roi.is_anomalous == trt_roi.is_anomalous
        assert pt_roi.anomaly_score <= pt_result.peak_score + 1e-5
        assert trt_roi.anomaly_score <= trt_result.peak_score + 1e-5
        assert pt_roi.anomaly_map is not None
        assert trt_roi.anomaly_map is not None
        assert pt_roi.anomaly_map.shape == (512, 512)
        assert trt_roi.anomaly_map.shape == (512, 512)
        roi_correlation = float(
            np.corrcoef(
                pt_roi.anomaly_map.ravel(),
                trt_roi.anomaly_map.ravel(),
            )[0, 1]
        )
        assert roi_correlation > 0.995
        assert 0.0 <= pt_roi.peak_xy_norm[0] <= 1.0
        assert 0.0 <= pt_roi.peak_xy_norm[1] <= 1.0
    finally:
        seg_predictor.close()
        pt_predictor.close()
        trt_predictor.close()
        cleanup_cuda()


def test_real_pipeline_routes_low_glare_normals_without_full_false_escalation() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required for TensorRT execution")
    settings = Settings()
    seg_engine = settings.cold_dir / "models" / "rfdetr_seg_nano" / "model_fp16.engine"
    anomaly_dir = settings.cold_dir / "models" / "efficient_ad_s"
    meta_path = anomaly_dir / "model_meta.json"
    manifest_path = settings.cold_dir / "datasets" / "synth_v1" / "manifest.jsonl"
    normal_dir = (
        settings.cold_dir / "datasets" / "synth_v1" / "anomalib_view" / "test" / "normal"
    )
    if (
        not seg_engine.is_file()
        or not meta_path.is_file()
        or not manifest_path.is_file()
        or not normal_dir.is_dir()
    ):
        pytest.skip("Perception artifacts, manifest, or held-out normal frames are missing")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not meta.get("threshold_calibrated", False):
        pytest.skip("EfficientAd threshold is not calibrated")
    assert meta.get("roi_masked") is True
    assert meta.get("roi_aggregator") in ("max", "top32_mean", "p99_8")
    glare_map: dict[str, float] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            glare_map[str(row["frame_id"])] = float(row["glare_ratio"])
    normal_frames = sorted(normal_dir.glob("*.png"))
    low_glare_frames = [
        frame for frame in normal_frames if glare_map.get(frame.stem, 1.0) < 0.20
    ]
    assert low_glare_frames

    cleanup_cuda()
    pipeline = System1PerceptionPipeline()
    try:
        decisions: list[str] = []
        for frame in low_glare_frames:
            with Image.open(frame) as opened:
                rgb = np.asarray(opened.convert("RGB"), dtype=np.uint8)
            output = pipeline.inspect_frame(rgb, glare_ratio=glare_map[frame.stem])
            assert output.anomaly.threshold == pytest.approx(
                float(meta["threshold"]),
                rel=1e-6,
                abs=1e-9,
            )
            decisions.append(output.route_decision)
        fast_pass_rate = decisions.count("FAST_PASS") / len(decisions)
        escalate_rate = decisions.count("ESCALATE_AGENT") / len(decisions)
        print(
            "Low-glare normal routing: "
            f"n={len(decisions)} FAST_PASS={fast_pass_rate:.3f} "
            f"ESCALATE={escalate_rate:.3f}"
        )
        assert fast_pass_rate > 0.0
        assert escalate_rate < 1.0
    finally:
        pipeline.close()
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
        assert output.anomaly.anomaly_score <= output.anomaly.peak_score + 1e-5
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

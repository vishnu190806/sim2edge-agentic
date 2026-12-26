"""TensorRT FP16 parity, RF-DETR-Seg adapter, decoder, and real-engine tests."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("tensorrt")
pytest.importorskip("rfdetr")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from sim2edge.config import Settings  # noqa: E402
from sim2edge.perception.rfdetr_seg import (  # noqa: E402
    RFDETRSegPredictor,
    SegmentationResult,
    _decode_rfdetr_outputs,
    build_rfdetr_dataset_view,
    cleanup_cuda,
)
from sim2edge.perception.trt_runner import (  # noqa: E402
    TRTEngineRunner,
    build_trt_fp16_engine,
)


def _write_split(root: Path, split: str, category_ids: list[int]) -> None:
    source_split = root / "coco_seg" / split
    images_dir = source_split / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=(40, 80, 120)).save(images_dir / f"{split}_0.png")
    payload = {
        "images": [{"id": 1, "file_name": f"{split}_0.png", "width": 16, "height": 16}],
        "categories": [
            {"id": category_ids[0], "name": "alpha", "supercategory": "part"},
            {"id": category_ids[1], "name": "beta", "supercategory": "part"},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": category_ids[0],
                "bbox": [1, 1, 5, 5],
                "area": 25,
                "segmentation": {"size": [16, 16], "counts": [17, 5, 234]},
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": category_ids[1],
                "bbox": [8, 8, 4, 4],
                "area": 16,
                "segmentation": {"size": [16, 16], "counts": [145, 4, 107]},
                "iscrowd": 0,
            },
        ],
    }
    (source_split / "_annotations.coco.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def test_dataset_adapter_builds_symlinked_zero_based_view(tmp_path: Path) -> None:
    source = tmp_path / "source"
    # Non-contiguous source categories and `val/` instead of `valid/`.
    _write_split(source, "train", [10, 20])
    _write_split(source, "val", [10, 20])
    train_dir = source / "coco_seg" / "train"
    val_dir = source / "coco_seg" / "val"
    for split_dir in (train_dir, val_dir):
        payload = json.loads((split_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
        payload["categories"] = [
            {"id": 20, "name": "beta", "supercategory": "part"},
            {"id": 10, "name": "alpha", "supercategory": "part"},
        ]
        (split_dir / "_annotations.coco.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    view = build_rfdetr_dataset_view(source, tmp_path / "view")

    assert view.class_names == ["alpha", "beta"]
    assert view.name_to_index == {"alpha": 0, "beta": 1}
    assert view.test_dir is None
    assert (view.train_dir / "images").is_symlink()
    assert (view.valid_dir / "images").is_symlink()
    assert not list(view.train_dir.glob("*.png"))
    assert os.path.samefile(
        view.train_dir / "images" / "train_0.png",
        train_dir / "images" / "train_0.png",
    )

    train_payload = json.loads(
        (view.train_dir / "_annotations.coco.json").read_text(encoding="utf-8")
    )
    assert [cat["id"] for cat in train_payload["categories"]] == [0, 1]
    assert train_payload["categories"][0]["name"] == "alpha"
    assert train_payload["images"][0]["file_name"] == "images/train_0.png"
    assert (view.train_dir / train_payload["images"][0]["file_name"]).is_file()
    assert {ann["category_id"] for ann in train_payload["annotations"]} == {0, 1}

    class_map = json.loads((view.view_dir / "class_map.json").read_text(encoding="utf-8"))
    assert class_map["classes"] == ["alpha", "beta"]
    assert class_map["source_index_to_name"] == {"10": "alpha", "20": "beta"}
    assert (view.valid_dir / "images" / "val_0.png").is_file()


def test_decode_rfdetr_outputs_aligns_masks_and_boxes() -> None:
    boxes = torch.tensor(
        [[[0.5, 0.5, 0.5, 0.5], [0.25, 0.25, 0.5, 0.5]]],
        dtype=torch.float32,
    )
    logits = torch.tensor(
        [[[5.0, -5.0, 0.0], [-5.0, 5.0, 0.0]]],
        dtype=torch.float32,
    )
    mask_logits = torch.full((1, 2, 4, 4), -4.0, dtype=torch.float32)
    mask_logits[0, 0, 1:3, 1:3] = 4.0
    mask_logits[0, 1, 0:2, 0:2] = 4.0

    result = _decode_rfdetr_outputs(
        boxes,
        logits,
        mask_logits,
        image_size=512,
        threshold=0.5,
        class_names=["alpha", "beta"],
        num_select=100,
    )

    assert isinstance(result, SegmentationResult)
    assert result.labels == ["alpha", "beta"]
    assert result.class_ids == [0, 1]
    assert result.masks.shape == (2, 512, 512)
    assert result.masks.dtype == np.bool_
    assert result.masks[0, 256, 256]
    assert not result.masks[0, 16, 16]
    assert result.masks[1, 64, 64]
    assert not result.masks[1, 400, 400]
    assert all(conf > 0.9 for conf in result.confidences)
    assert result.boxes[0] == pytest.approx([128.0, 128.0, 384.0, 384.0])
    assert result.boxes[1] == pytest.approx([0.0, 0.0, 256.0, 256.0])


def test_tensorrt_fp16_conv_matches_pytorch_fp32(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required for TensorRT execution")

    torch.manual_seed(42)

    class TinyConv(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x)

    model = TinyConv().eval().cuda()
    dummy = torch.randn(1, 3, 8, 8, device="cuda")
    onnx_path = tmp_path / "tiny_conv.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (dummy,),
            onnx_path,
            input_names=["input"],
            output_names=["output"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    assert onnx_path.is_file()

    engine_path = build_trt_fp16_engine(
        onnx_path,
        tmp_path / "tiny_conv.engine",
        workspace_gb=0.5,
    )
    assert engine_path.is_file()

    runner = TRTEngineRunner(engine_path)
    assert runner.input_names == ["input"]
    assert runner.output_names == ["output"]

    sample = torch.randn(1, 3, 8, 8, device="cuda")
    with torch.inference_mode():
        expected = model(sample)
    actual = runner.infer({"input": sample})["output"]
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)

    stats = runner.benchmark({"input": sample}, warmup=2, runs=5)
    assert stats.p50_ms >= 0.0
    assert stats.p95_ms >= stats.p50_ms
    assert stats.mean_ms >= 0.0
    assert stats.peak_vram_mb >= 0.0

    with pytest.raises(ValueError, match="zero-copy"):
        runner.infer({"input": sample.cpu()})


def test_real_rfdetr_trt_engine_on_synth_v1_validation_frame() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required for TensorRT execution")

    settings = Settings()
    model_dir = settings.cold_dir / "models" / "rfdetr_seg_nano"
    engine_path = model_dir / "model_fp16.engine"
    if not engine_path.is_file():
        pytest.skip(f"Trained TensorRT engine not present at {engine_path}")

    view_dir = settings.cold_dir / "datasets" / "rfdetr_view" / "synth_v1"
    valid_dir = view_dir / "valid"
    annotations_path = valid_dir / "_annotations.coco.json"
    if not annotations_path.is_file():
        pytest.skip(f"Generated RF-DETR validation view not present at {valid_dir}")

    payload = json.loads(annotations_path.read_text(encoding="utf-8"))
    first_image = valid_dir / str(payload["images"][0]["file_name"])
    assert first_image.is_file()

    cleanup_cuda()
    predictor = RFDETRSegPredictor(
        backend="tensorrt",
        engine_path=engine_path,
        threshold=0.3,
    )
    try:
        result = predictor.predict(first_image)
        assert isinstance(result, SegmentationResult)
        assert len(result.labels) >= 1, "Expected at least one detection on a synth_v1 frame"
        assert result.masks.shape == (len(result.labels), 512, 512)
        assert result.masks.dtype == np.bool_
        assert len(result.boxes) == len(result.labels)
        assert all(
            np.isfinite(box).all() and 0.0 <= box[0] <= 512.0 and 0.0 <= box[2] <= 512.0
            for box in (np.asarray(entry) for entry in result.boxes)
        )
        assert all(0.3 < score <= 1.0 for score in result.confidences)
        assert all(label in predictor.class_names for label in result.labels)

        stats = predictor.benchmark(first_image, warmup=5, runs=20)
        assert stats.peak_vram_mb < 1536.0
        assert stats.p50_ms > 0.0
    finally:
        predictor.close()
        cleanup_cuda()

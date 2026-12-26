"""RF-DETR-Seg-Nano dataset adapter, training, export, inference, and COCO eval."""

from __future__ import annotations

import gc
import json
import os
import random
import shutil
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from torchvision.transforms import functional as TF

from sim2edge.config import Settings
from sim2edge.perception.trt_runner import (
    LatencyStats,
    TRTEngineRunner,
    build_trt_fp16_engine,
    current_process_vram_mb,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RFDETRDatasetView(BaseModel):
    """Generated symlink-based Roboflow COCO view of a segmentation dataset."""

    source_dir: Path
    view_dir: Path
    train_dir: Path
    valid_dir: Path
    test_dir: Path | None = None
    class_names: list[str]
    name_to_index: dict[str, int]


class TrainingReport(BaseModel):
    """Artifacts and validation metrics from an RF-DETR-Seg-Nano run."""

    view: RFDETRDatasetView
    output_dir: Path
    checkpoint_path: Path
    onnx_path: Path | None = None
    engine_path: Path | None = None
    class_names: list[str]
    resolution: int
    epochs: int
    validation_metrics: dict[str, float] = Field(default_factory=dict)


class SegmentationResult(BaseModel):
    """Typed segmentation output with boxes in 512x512 pixel coordinates."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    labels: list[str]
    class_ids: list[int]
    confidences: list[float]
    boxes: list[list[float]]
    masks: np.ndarray
    image_size: int = 512

    @field_validator("masks")
    @classmethod
    def _validate_masks(cls, value: np.ndarray) -> np.ndarray:
        if not isinstance(value, np.ndarray):
            raise TypeError("masks must be a numpy.ndarray")
        if value.ndim != 3 or value.dtype != np.bool_:
            raise ValueError(
                f"masks must have shape (N, H, W) and bool dtype; got {value.shape} {value.dtype}"
            )
        return value

    @model_validator(mode="after")
    def _validate_alignment(self) -> SegmentationResult:
        count = len(self.labels)
        aligned = (
            len(self.class_ids) == count
            and len(self.confidences) == count
            and len(self.boxes) == count
        )
        if not aligned:
            raise ValueError("labels, class_ids, confidences, and boxes must have equal length")
        if self.masks.shape != (count, self.image_size, self.image_size):
            raise ValueError(
                f"masks must have shape {(count, self.image_size, self.image_size)}; "
                f"got {self.masks.shape}"
            )
        for box in self.boxes:
            if len(box) != 4:
                raise ValueError(f"Each box must contain 4 xyxy coordinates; got {box}")
        return self


def _ensure_symlink(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    target = target.resolve()
    if link.is_symlink():
        if link.resolve() == target:
            return
        link.unlink()
    elif link.exists():
        raise FileExistsError(f"Refusing to replace non-symlink path with symlink: {link}")
    link.symlink_to(target, target_is_directory=target.is_dir())


def _split_sources(source_root: Path) -> dict[str, Path]:
    candidates = {
        "train": ("train",),
        "valid": ("valid", "val"),
        "test": ("test",),
    }
    found: dict[str, Path] = {}
    for view_split, names in candidates.items():
        for name in names:
            candidate = source_root / name
            if (candidate / "_annotations.coco.json").is_file():
                found[view_split] = candidate
                break
    if "train" not in found:
        raise FileNotFoundError(
            f"Could not find train/_annotations.coco.json under {source_root}"
        )
    if "valid" not in found:
        raise FileNotFoundError(
            f"Could not find valid/ or val/ COCO annotations under {source_root}"
        )
    return found


def build_rfdetr_dataset_view(
    source_dir: str | Path,
    view_dir: str | Path,
) -> RFDETRDatasetView:
    """Build a Roboflow-compatible view with symlinked images and 0-based categories.

    The source may either be a split directory itself or contain a ``coco_seg/``
    subdirectory with ``train/``, ``val/`` (mapped to ``valid/``), and optional
    ``test/`` COCO folds. Images are symlinked, never copied.
    """
    source = Path(source_dir).expanduser().resolve()
    if (source / "coco_seg").is_dir():
        source_root = source / "coco_seg"
    else:
        source_root = source
    splits = _split_sources(source_root)

    view_root = Path(view_dir).expanduser().resolve()
    if view_root == source_root:
        raise ValueError("view_dir must differ from the source dataset root")

    # Derive one contiguous category mapping from train, reused by all splits when names match.
    train_payload = json.loads(
        (splits["train"] / "_annotations.coco.json").read_text(encoding="utf-8")
    )
    train_categories = sorted(
        train_payload.get("categories", []), key=lambda cat: int(cat["id"])
    )
    class_names = [str(cat["name"]) for cat in train_categories]
    name_to_index = {name: idx for idx, name in enumerate(class_names)}
    train_orig_id_to_name = {int(cat["id"]): str(cat["name"]) for cat in train_categories}

    view_split_dirs: dict[str, Path] = {}
    for split_name, source_split in splits.items():
        payload = json.loads(
            (source_split / "_annotations.coco.json").read_text(encoding="utf-8")
        )
        split_categories = sorted(
            payload.get("categories", []), key=lambda cat: int(cat["id"])
        )
        split_names = [str(cat["name"]) for cat in split_categories]
        split_id_to_name = {int(cat["id"]): str(cat["name"]) for cat in split_categories}
        if set(split_names) == set(class_names):
            # Reuse train index mapping so label ids are stable across splits.
            mapped_index = {
                orig_id: name_to_index[name] for orig_id, name in split_id_to_name.items()
            }
            ordered_names = class_names
        elif split_name == "train":
            mapped_index = {orig_id: idx for idx, orig_id in enumerate(sorted(split_id_to_name))}
            ordered_names = [split_id_to_name[orig_id] for orig_id in sorted(split_id_to_name)]
        else:
            # Unexpected split-only classes: map deterministically from train names then extras.
            extras = sorted(name for name in split_names if name not in name_to_index)
            ordered_names = [*class_names, *extras]
            merged = {name: idx for idx, name in enumerate(ordered_names)}
            mapped_index = {
                orig_id: merged[name] for orig_id, name in split_id_to_name.items()
            }

        view_split_dir = view_root / split_name
        view_split_dir.mkdir(parents=True, exist_ok=True)

        # Symlink images directory when present, and normalize file_name to match view layout.
        source_images_dir = source_split / "images"
        if source_images_dir.is_dir():
            _ensure_symlink(view_split_dir / "images", source_images_dir)

        for image_info in payload.get("images", []):
            file_name = str(image_info["file_name"])
            relative = Path(file_name)
            candidate = source_split / relative
            if candidate.is_file():
                if relative.parent != Path("."):
                    _ensure_symlink(
                        view_split_dir / relative.parent,
                        source_split / relative.parent,
                    )
                else:
                    _ensure_symlink(view_split_dir / relative.name, candidate)
            elif (source_images_dir / relative.name).is_file():
                image_info["file_name"] = f"images/{relative.name}"
            else:
                raise FileNotFoundError(
                    f"Image {file_name!r} referenced by {source_split} was not found"
                )

        remapped_annotations = []
        for annotation in payload.get("annotations", []):
            orig_cat_id = int(annotation["category_id"])
            if orig_cat_id not in mapped_index:
                raise ValueError(
                    f"Annotation {annotation.get('id')} references unknown category {orig_cat_id}"
                )
            annotation = dict(annotation)
            annotation["category_id"] = mapped_index[orig_cat_id]
            remapped_annotations.append(annotation)

        payload["categories"] = [
            {
                "id": idx,
                "name": name,
                "supercategory": next(
                    (
                        str(cat.get("supercategory", "object"))
                        for cat in split_categories
                        if str(cat["name"]) == name
                    ),
                    "object",
                ),
            }
            for idx, name in enumerate(ordered_names)
        ]
        payload["annotations"] = remapped_annotations
        (view_split_dir / "_annotations.coco.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        view_split_dirs[split_name] = view_split_dir

    # Preserve the train-derived class map when a split adds extra names.
    extra_names = sorted(
        {
            name
            for split_name in ("valid", "test")
            if split_name in splits
            for name in (
                str(cat["name"])
                for cat in json.loads(
                    (splits[split_name] / "_annotations.coco.json").read_text(encoding="utf-8")
                ).get("categories", [])
            )
            if name not in name_to_index
        }
    )
    if extra_names:
        for name in extra_names:
            name_to_index[name] = len(name_to_index)

    (view_root / "class_map.json").write_text(
        json.dumps(
            {
                "classes": class_names,
                "name_to_index": name_to_index,
                "index_to_name": {str(idx): name for name, idx in name_to_index.items()},
                "source_index_to_name": {
                    str(orig_id): name for orig_id, name in train_orig_id_to_name.items()
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return RFDETRDatasetView(
        source_dir=source,
        view_dir=view_root,
        train_dir=view_split_dirs["train"],
        valid_dir=view_split_dirs["valid"],
        test_dir=view_split_dirs.get("test"),
        class_names=class_names,
        name_to_index=name_to_index,
    )


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_rfdetr_dataset_view(
    dataset_dir: str | Path,
    view_dir: str | Path | None = None,
) -> RFDETRDatasetView:
    source = Path(dataset_dir).expanduser().resolve()
    cold_dir = Settings().cold_dir
    if view_dir is None:
        view_root = cold_dir / "datasets" / "rfdetr_view" / source.name
    else:
        view_root = Path(view_dir).expanduser().resolve()

    if source == view_root:
        # Already a generated view; read its class map directly.
        class_map = json.loads((source / "class_map.json").read_text(encoding="utf-8"))
        valid_dir = source / "valid" if (source / "valid").is_dir() else source / "val"
        return RFDETRDatasetView(
            source_dir=source,
            view_dir=source,
            train_dir=source / "train",
            valid_dir=valid_dir,
            test_dir=source / "test" if (source / "test").is_dir() else None,
            class_names=list(class_map["classes"]),
            name_to_index=dict(class_map["name_to_index"]),
        )
    return build_rfdetr_dataset_view(source, view_root)


def _extract_val_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {str(key): float(value) for key, value in metrics.items()}


def _ensure_cold_rf_home(cold_dir: Path) -> Path:
    cache_dir = cold_dir / "models" / "rfdetr_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("RF_HOME", str(cache_dir))
    return cache_dir


def train_rfdetr_seg(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    epochs: int = 12,
    batch_size: int = 2,
    grad_accum: int = 4,
    num_workers: int = 2,
    resolution: int = 384,
    seed: int = 42,
    export_trt: bool = True,
    view_dir: str | Path | None = None,
    device: str = "cuda",
) -> TrainingReport:
    """Fine-tune RF-DETR-Seg-Nano and save checkpoints, ONNX, and TRT FP16 engine."""
    if num_workers > 2:
        raise ValueError("num_workers must be <= 2 for the 8 GB VRAM target host")
    if resolution % 12 != 0:
        raise ValueError("resolution must be divisible by 12 for RFDETRSegNano")
    if epochs < 1 or batch_size < 1 or grad_accum < 1:
        raise ValueError("epochs, batch_size, and grad_accum must be positive")

    from rfdetr import RFDETRSegNano

    settings = Settings()
    cold_dir = settings.cold_dir
    _ensure_cold_rf_home(cold_dir)
    _seed_everything(seed)

    view = resolve_rfdetr_dataset_view(dataset_dir, view_dir)
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model = RFDETRSegNano()
    model.train(
        dataset_dir=str(view.view_dir),
        output_dir=str(out_dir),
        epochs=epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum,
        eval_batch_size=max(1, min(4, batch_size * 2)),
        num_workers=num_workers,
        resolution=resolution,
        seed=seed,
        device=device,
        class_names=view.class_names,
        checkpoint_interval=min(5, epochs),
        eval_interval=1,
        save_dataset_grids=False,
        tensorboard=False,
    )

    validation_metrics = _extract_val_metrics(
        model.evaluate(
            split="val",
            dataset_dir=str(view.view_dir),
            output_dir=str(out_dir),
            resolution=resolution,
            batch_size=2,
            eval_batch_size=2,
            num_workers=num_workers,
            device=device,
        )
    )

    checkpoint_path = out_dir / "checkpoint_best_total.pth"
    if not checkpoint_path.is_file():
        candidates = sorted(out_dir.glob("checkpoint_best*.pth"))
        if not candidates:
            raise FileNotFoundError(f"No best checkpoint written under {out_dir}")
        checkpoint_path = candidates[0]

    onnx_path = Path(
        model.export(
            output_dir=str(out_dir),
            format="onnx",
            shape=(resolution, resolution),
            batch_size=1,
            opset_version=17,
            output_name="model_fp32",
            verbose=False,
            notes={"classes": view.class_names, "task": "segment"},
        )
    )
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX export did not produce {onnx_path}")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    engine_path: Path | None = None
    if export_trt:
        engine_path = build_trt_fp16_engine(
            onnx_path,
            out_dir / "model_fp16.engine",
            workspace_gb=2.0,
        )

    (out_dir / "model_meta.json").write_text(
        json.dumps(
            {
                "classes": view.class_names,
                "name_to_index": view.name_to_index,
                "resolution": resolution,
                "image_size": 512,
                "checkpoint": str(checkpoint_path),
                "onnx": str(onnx_path),
                "engine": str(engine_path) if engine_path is not None else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    gc.collect()
    torch.cuda.empty_cache()

    return TrainingReport(
        view=view,
        output_dir=out_dir,
        checkpoint_path=checkpoint_path,
        onnx_path=onnx_path,
        engine_path=engine_path,
        class_names=view.class_names,
        resolution=resolution,
        epochs=epochs,
        validation_metrics=validation_metrics,
    )


def _benchmark_pytorch_module(
    module: Any,
    sample_input: torch.Tensor,
    warmup: int = 20,
    runs: int = 100,
) -> LatencyStats:
    if warmup < 0 or runs <= 0:
        raise ValueError("warmup must be >= 0 and runs must be > 0")
    device = sample_input.device
    with torch.cuda.device(device):
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            for _ in range(warmup):
                module(sample_input)
        torch.cuda.synchronize(device)
    peak_vram = current_process_vram_mb(device.index)
    starts = [
        torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
        for _ in range(runs)
    ]
    ends = [
        torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
        for _ in range(runs)
    ]
    with torch.inference_mode():
        for idx in range(runs):
            starts[idx].record()
            module(sample_input)
            ends[idx].record()
    torch.cuda.synchronize(device)
    peak_vram = max(peak_vram, current_process_vram_mb(device.index))
    if torch.cuda.is_available():
        peak_vram = max(
            peak_vram,
            float(torch.cuda.max_memory_allocated(device) / (1024.0**2)),
        )
    samples_ms = np.array(
        [starts[idx].elapsed_time(ends[idx]) for idx in range(runs)],
        dtype=np.float64,
    )
    return LatencyStats(
        p50_ms=float(np.percentile(samples_ms, 50)),
        p95_ms=float(np.percentile(samples_ms, 95)),
        mean_ms=float(np.mean(samples_ms)),
        peak_vram_mb=float(peak_vram),
    )


def _decode_rfdetr_outputs(
    boxes_cwh: torch.Tensor,
    logits: torch.Tensor,
    mask_logits: torch.Tensor | None,
    *,
    image_size: int,
    threshold: float,
    class_names: list[str],
    num_select: int | None,
) -> SegmentationResult:
    from rfdetr.export._runtime.decode import decode_detections

    boxes_np = boxes_cwh[0].detach().to(device="cpu", dtype=torch.float32).numpy()
    logits_np = logits[0].detach().to(device="cpu", dtype=torch.float32).numpy()
    decoded = decode_detections(
        boxes_np,
        logits_np,
        (image_size, image_size),
        threshold=threshold,
        num_select=num_select,
        background_class_id=-1,
    )
    count = int(decoded.confidence.shape[0])
    if mask_logits is not None and count > 0:
        query_index = torch.as_tensor(
            decoded.query_index, dtype=torch.long, device=mask_logits.device
        )
        selected = mask_logits[0].index_select(0, query_index).to(torch.float32).unsqueeze(1)
        resized = torch.nn.functional.interpolate(
            selected,
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        )
        masks = (resized[:, 0] > 0.0).to(device="cpu").numpy().astype(bool)
    else:
        masks = np.zeros((count, image_size, image_size), dtype=bool)

    labels: list[str] = []
    class_ids: list[int] = []
    for raw_id in decoded.class_id.tolist():
        class_id = int(raw_id)
        class_ids.append(class_id)
        if 0 <= class_id < len(class_names):
            labels.append(class_names[class_id])
        else:
            labels.append(f"class_{class_id}")

    boxes = [[float(coord) for coord in row] for row in decoded.xyxy.tolist()]
    confidences = [float(conf) for conf in decoded.confidence.tolist()]
    return SegmentationResult(
        labels=labels,
        class_ids=class_ids,
        confidences=confidences,
        boxes=boxes,
        masks=masks,
        image_size=image_size,
    )


def _load_image_rgb(image: str | Path | Image.Image | np.ndarray) -> Image.Image:
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return opened.convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected HWC RGB numpy image, got {image.shape}")
        return Image.fromarray(image.astype(np.uint8), mode="RGB")
    raise TypeError(f"Unsupported image input type: {type(image)!r}")


def preprocess_image(
    image: str | Path | Image.Image | np.ndarray,
    resolution: int,
) -> torch.Tensor:
    """Resize/normalize one image to a batch-1 NCHW float32 tensor on CPU."""
    pil_image = _load_image_rgb(image)
    tensor = TF.to_tensor(pil_image)
    tensor = TF.resize(tensor, [resolution, resolution], antialias=False)
    tensor = TF.normalize(tensor, list(IMAGENET_MEAN), list(IMAGENET_STD))
    return tensor.unsqueeze(0).contiguous()


def _load_rgb_numpy(image: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            array = np.asarray(opened.convert("RGB"), dtype=np.uint8)
    elif isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    elif isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected HWC RGB numpy image, got {image.shape}")
        array = image.astype(np.uint8, copy=False)
    else:
        raise TypeError(f"Unsupported image input type: {type(image)!r}")
    if not array.flags.writeable:
        array = array.copy()
    return np.ascontiguousarray(array)


def preprocess_image_gpu(
    image: str | Path | Image.Image | np.ndarray,
    resolution: int,
    device: str | torch.device,
) -> torch.Tensor:
    """GPU-side RF-DETR resize/normalize matching CPU torchvision numerics."""
    array = _load_rgb_numpy(image)
    target = torch.device(device)
    tensor = torch.from_numpy(array).to(target, non_blocking=True)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    tensor = torch.nn.functional.interpolate(
        tensor,
        size=(resolution, resolution),
        mode="bilinear",
        align_corners=False,
        antialias=False,
    )
    tensor = TF.normalize(tensor, list(IMAGENET_MEAN), list(IMAGENET_STD))
    return tensor.contiguous()


def _load_best_checkpoint_class_names(checkpoint_path: Path) -> list[str] | None:
    meta_path = checkpoint_path.parent / "model_meta.json"
    if meta_path.is_file():
        try:
            return list(json.loads(meta_path.read_text(encoding="utf-8"))["classes"])
        except (KeyError, json.JSONDecodeError, OSError):
            return None
    return None


class RFDETRSegPredictor:
    """Unified PyTorch FP32 and TensorRT FP16 RF-DETR-Seg-Nano predictor."""

    def __init__(
        self,
        *,
        backend: Literal["pytorch", "tensorrt"] = "pytorch",
        checkpoint_path: str | Path | None = None,
        model: Any | None = None,
        engine_path: str | Path | None = None,
        class_names: list[str] | None = None,
        resolution: int | None = None,
        image_size: int = 512,
        threshold: float = 0.5,
        device: str | torch.device = "cuda:0",
        num_select: int | None = None,
        runner: TRTEngineRunner | None = None,
        fast_preprocess: bool = False,
    ) -> None:
        self.backend = backend
        self.image_size = int(image_size)
        self.threshold = float(threshold)
        self.num_select = num_select
        self.fast_preprocess = fast_preprocess
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())

        self._model: Any | None = None
        self._module: Any | None = None
        self._runner: TRTEngineRunner | None = None
        self._input_name: str | None = None
        self._input_names: list[str] = []

        if backend == "pytorch":
            if model is None:
                if checkpoint_path is None:
                    raise ValueError("PyTorch backend requires model or checkpoint_path")
                from rfdetr import RFDETR

                model = RFDETR.from_checkpoint(str(checkpoint_path), device=str(self.device))
            self._model = model
            self._module = model.model.model
            self._module.to(self.device)
            self._module.float()
            self._module.eval()
            if resolution is None:
                model_resolution = getattr(model.model, "resolution", 384)
                if isinstance(model_resolution, (tuple, list)):
                    model_resolution = model_resolution[0]
                resolution = int(model_resolution)
            if class_names is None:
                class_names = list(getattr(model, "class_names", []) or [])
                if not class_names and checkpoint_path is not None:
                    class_names = _load_best_checkpoint_class_names(Path(checkpoint_path)) or []
        elif backend == "tensorrt":
            if engine_path is None:
                raise ValueError("TensorRT backend requires engine_path")
            if runner is None:
                runner = TRTEngineRunner(engine_path, device=self.device)
            self._runner = runner
            self._input_names = list(runner.input_names)
            if len(self._input_names) != 1:
                raise ValueError(f"Expected one TensorRT input, got {self._input_names}")
            self._input_name = self._input_names[0]
            input_shape = runner._shapes[self._input_name]
            if resolution is None:
                resolution = int(input_shape[2])
                if int(input_shape[3]) != resolution:
                    raise ValueError(f"Only square model inputs are supported; got {input_shape}")
            if class_names is None:
                class_names = _load_best_checkpoint_class_names(Path(engine_path))
                if class_names is None:
                    class_map = Path(engine_path).parent / "class_map.json"
                    if class_map.is_file():
                        class_names = list(
                            json.loads(class_map.read_text(encoding="utf-8"))["classes"]
                        )
            if not class_names:
                raise ValueError("class_names are required for the TensorRT backend")
            self.device = runner.device
        else:
            raise ValueError(f"Unsupported backend: {backend!r}")

        if resolution is None:
            raise ValueError("Could not infer model resolution")
        self.resolution = int(resolution)
        self.class_names = list(class_names or [])

    def _prepare_tensor(self, image: Any) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            if image.ndim == 3:
                image = image.unsqueeze(0)
            if image.ndim != 4:
                raise ValueError(f"Expected a 4-D NCHW tensor, got {tuple(image.shape)}")
            tensor = image
        elif self.fast_preprocess and self.device.type == "cuda":
            tensor = preprocess_image_gpu(image, self.resolution, self.device)
        else:
            tensor = preprocess_image(image, self.resolution)
        if tensor.device != self.device:
            tensor = tensor.to(self.device)
        if tensor.dtype != torch.float32:
            tensor = tensor.float()
        return tensor.contiguous()

    def _forward_raw(
        self,
        batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self.backend == "pytorch":
            with torch.inference_mode():
                raw = self._module(batch)
            if isinstance(raw, tuple):
                boxes, logits = raw[0], raw[1]
                masks = raw[2] if len(raw) > 2 else None
                return boxes, logits, masks
            return raw["pred_boxes"], raw["pred_logits"], raw.get("pred_masks")

        if self._runner is None or self._input_name is None:
            raise RuntimeError("TensorRT runner is not initialized")
        raw = self._runner.infer({self._input_name: batch})
        boxes = next((raw[name] for name in raw if "dets" in name.lower()), None)
        logits = next((raw[name] for name in raw if "label" in name.lower()), None)
        masks = next((raw[name] for name in raw if "mask" in name.lower()), None)
        if boxes is None or logits is None:
            ordered = [raw[name] for name in self._runner.output_names]
            if len(ordered) < 2:
                raise RuntimeError(f"Unexpected TensorRT outputs: {list(raw)}")
            boxes, logits = ordered[0], ordered[1]
            masks = ordered[2] if len(ordered) > 2 else masks
        return boxes, logits, masks

    def predict(self, image: Any, threshold: float | None = None) -> SegmentationResult:
        """Run inference and return detections with 512x512 binary masks."""
        batch = self._prepare_tensor(image)
        boxes, logits, masks = self._forward_raw(batch)
        return _decode_rfdetr_outputs(
            boxes,
            logits,
            masks,
            image_size=self.image_size,
            threshold=self.threshold if threshold is None else float(threshold),
            class_names=self.class_names,
            num_select=self.num_select,
        )

    def benchmark(
        self,
        sample_image: Any,
        warmup: int = 20,
        runs: int = 100,
    ) -> LatencyStats:
        """Benchmark raw model forward latency and process peak VRAM."""
        batch = self._prepare_tensor(sample_image)
        if self.backend == "pytorch":
            return _benchmark_pytorch_module(self._module, batch, warmup=warmup, runs=runs)
        if self._runner is None or self._input_name is None:
            raise RuntimeError("TensorRT runner is not initialized")
        return self._runner.benchmark({self._input_name: batch}, warmup=warmup, runs=runs)

    def close(self) -> None:
        self._runner = None
        self._module = None
        self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def coco_segmentation_eval(
    predictions: list[dict[str, Any]],
    ground_truth_coco_path: str | Path,
) -> dict[str, float]:
    """Evaluate COCO predictions (bbox + compressed-RLE segm) and return AP metrics."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(ground_truth_coco_path))
    results: dict[str, float] = {}
    if not predictions:
        return {"bbox_mAP_50_95": 0.0, "segm_mAP_50_95": 0.0}
    for iou_type in ("bbox", "segm"):
        subset = []
        for pred in predictions:
            entry = dict(pred)
            if iou_type == "bbox":
                if "bbox" not in entry:
                    continue
            elif "segmentation" not in entry:
                continue
            subset.append(entry)
        if not subset:
            results[f"{iou_type}_mAP_50_95"] = 0.0
            continue
        coco_dt = gt.loadRes(subset)
        evaluator = COCOeval(gt, coco_dt, iou_type)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        results[f"{iou_type}_mAP_50_95"] = float(evaluator.stats[0])
        results[f"{iou_type}_mAP_50"] = float(evaluator.stats[1])
    return results


def predictions_to_coco(
    image_id: int,
    result: SegmentationResult,
    *,
    score_threshold: float = 0.0,
) -> list[dict[str, Any]]:
    """Convert one SegmentationResult to COCO bbox and compressed-RLE predictions."""
    from pycocotools import mask as mask_utils

    entries: list[dict[str, Any]] = []
    for idx, (class_id, score, box) in enumerate(
        zip(result.class_ids, result.confidences, result.boxes, strict=True)
    ):
        if score < score_threshold:
            continue
        x1, y1, x2, y2 = box
        mask = np.asfortranarray(result.masks[idx].astype(np.uint8))
        rle = mask_utils.encode(mask)
        rle["counts"] = rle["counts"].decode("utf-8")
        entries.append(
            {
                "image_id": int(image_id),
                "category_id": int(class_id),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "area": float(mask.sum()),
                "score": float(score),
                "segmentation": rle,
            }
        )
    return entries


def cleanup_cuda() -> None:
    """Release Python references and empty the PyTorch CUDA cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def remove_path_safely(path: str | Path) -> None:
    """Remove a generated temporary path without touching missing paths."""
    target = Path(path)
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)

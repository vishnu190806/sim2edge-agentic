"""Anomalib v2.9 EfficientAd-S split view, training, ONNX/TRT export, and inference."""

from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator
from torchvision.transforms import functional as TF

from sim2edge.config import Settings
from sim2edge.perception.trt_runner import (
    LatencyStats,
    TRTEngineRunner,
    build_trt_fp16_engine,
    current_process_vram_mb,
)

_FILENAME_PATTERN = re.compile(r"^(?P<split>train|val)_p(?P<part>\d+)_v(?P<view>\d+)\.png$")

ROI_AGGREGATORS: tuple[str, ...] = ("max", "top32_mean", "p99_8")
DEFAULT_ROI_AGGREGATOR = "max"
ROI_TOP_K = 32
ROI_PERCENTILE = 0.998


class AnomalibSplitView(BaseModel):
    """Symlink-only, part-disjoint Anomalib split view of ``anomalib_pcb``."""

    source_dir: Path
    view_dir: Path
    train_normal_dir: Path
    calibration_normal_dir: Path
    calibration_abnormal_dir: Path
    calibration_mask_dir: Path
    test_normal_dir: Path
    test_abnormal_dir: Path
    test_mask_dir: Path
    train_normal_parts: list[str]
    calibration_normal_parts: list[str]
    test_normal_parts: list[str]
    counts: dict[str, int]
    manifest_path: Path
    extra_train_normal_dirs: list[str] = Field(default_factory=list)


class AnomalyResult(BaseModel):
    """Typed EfficientAd prediction with 512x512 normalized localization statistics."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    anomaly_score: float
    is_anomalous: bool
    threshold: float
    peak_score: float
    peak_xy_norm: tuple[float, float]
    map_mean: float
    map_std: float
    high_anomaly_area_ratio: float
    anomaly_map: np.ndarray | None = None

    @field_validator(
        "anomaly_score",
        "threshold",
        "peak_score",
        "map_mean",
        "map_std",
        mode="before",
    )
    @classmethod
    def _finite_scalar(cls, value: Any, info: Any) -> float:  # noqa: ANN401
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(f"{info.field_name} must be finite, got {value!r}")
        return parsed

    @field_validator("high_anomaly_area_ratio")
    @classmethod
    def _unit_ratio(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"high_anomaly_area_ratio must be in [0, 1], got {value}")
        return float(value)

    @field_validator("peak_xy_norm")
    @classmethod
    def _valid_peak(cls, value: tuple[float, float]) -> tuple[float, float]:
        if len(value) != 2 or not all(math.isfinite(float(coord)) for coord in value):
            raise ValueError(f"peak_xy_norm must contain two finite coordinates, got {value!r}")
        x, y = (float(value[0]), float(value[1]))
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(f"peak_xy_norm must be in [0, 1], got {(x, y)}")
        return (x, y)

    @field_validator("anomaly_map")
    @classmethod
    def _valid_map(cls, value: np.ndarray | None) -> np.ndarray | None:
        if value is None:
            return None
        if not isinstance(value, np.ndarray):
            raise TypeError("anomaly_map must be a numpy.ndarray or None")
        if value.shape != (512, 512) or value.dtype != np.float32:
            raise ValueError(
                f"anomaly_map must have shape (512, 512) and dtype float32; "
                f"got {value.shape} {value.dtype}"
            )
        if not np.isfinite(value).all():
            raise ValueError("anomaly_map must contain only finite values")
        return value


def configure_cold_cache(cold_dir: str | Path | None = None) -> Path:
    """Route Anomalib, Hugging Face, Torch, and timm caches under cold storage."""
    root = (
        Path(cold_dir).expanduser().resolve()
        if cold_dir is not None
        else Settings().cold_dir
    )
    cache_root = root / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["XDG_CACHE_HOME"] = str(cache_root)
    os.environ["HF_HOME"] = str(cache_root / "huggingface")
    os.environ["TORCH_HOME"] = str(cache_root / "torch")
    os.environ["TIMM_CACHE_DIR"] = str(cache_root / "timm")
    return cache_root


def _ensure_symlink(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    resolved = target.resolve()
    if link.is_symlink():
        if link.resolve() == resolved:
            return
        link.unlink()
    elif link.exists():
        raise FileExistsError(f"Refusing to replace non-symlink with symlink: {link}")
    link.symlink_to(resolved, target_is_directory=resolved.is_dir())


def _part_key(filename: str) -> tuple[str, str, str]:
    match = _FILENAME_PATTERN.match(filename)
    if match is None:
        raise ValueError(f"Unexpected anomaly dataset filename: {filename!r}")
    return (match.group("split"), match.group("part"), match.group("view"))


def build_anomalib_split_view(
    source_dir: str | Path,
    view_dir: str | Path,
    *,
    seed: int = 42,
    calibration_normal_parts: int = 8,
    extra_train_normal_dirs: Sequence[str | Path] = (),
) -> AnomalibSplitView:
    """Create a symlink-only, part-disjoint ``train/calibration/test`` view.

    Raw ``train_`` normals are split by part ID into training and calibration
    normal subsets. All ``train_`` abnormal/mask pairs calibrate the anomaly
    threshold; all ``val_`` normals, abnormals, and masks form the held-out test
    split. No PNG is ever copied.
    """
    source = Path(source_dir).expanduser().resolve()
    view_root = Path(view_dir).expanduser().resolve()
    if source == view_root:
        raise ValueError("view_dir must differ from the anomalib source dataset")
    normal_src = source / "normal"
    abnormal_src = source / "abnormal"
    mask_src = source / "mask"
    for required in (normal_src, abnormal_src, mask_src):
        if not required.is_dir():
            raise FileNotFoundError(f"Missing anomalib directory: {required}")

    normal_groups: dict[str, list[Path]] = {"train": [], "val": []}
    for path in sorted(normal_src.glob("*.png")):
        split_name, _part, _view = _part_key(path.name)
        normal_groups[split_name].append(path)
    abnormal_groups: dict[str, list[Path]] = {"train": [], "val": []}
    for path in sorted(abnormal_src.glob("*.png")):
        split_name, _part, _view = _part_key(path.name)
        if not (mask_src / path.name).is_file():
            raise FileNotFoundError(f"Missing mask for abnormal frame: {path.name}")
        abnormal_groups[split_name].append(path)
    mask_files = sorted(mask_src.glob("*.png"))
    for mask_file in mask_files:
        _part_key(mask_file.name)

    train_parts = sorted(
        {
            _part_key(path.name)[1]
            for path in normal_groups["train"]
        }
    )
    if calibration_normal_parts <= 0 or calibration_normal_parts >= len(train_parts):
        raise ValueError(
            "calibration_normal_parts must leave at least one training normal part; "
            f"got {calibration_normal_parts} of {len(train_parts)}"
        )
    rng = random.Random(seed)
    shuffled_parts = list(train_parts)
    rng.shuffle(shuffled_parts)
    calibration_parts = sorted(shuffled_parts[:calibration_normal_parts])
    training_parts = sorted(shuffled_parts[calibration_normal_parts:])
    calibration_part_set = set(calibration_parts)
    training_part_set = set(training_parts)

    if view_root.exists():
        manifest_candidate = view_root / "manifest.json"
        if not manifest_candidate.is_file() and any(view_root.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite non-generated view directory: {view_root}"
            )
        shutil.rmtree(view_root)
    view_root.mkdir(parents=True, exist_ok=True)

    dirs = {
        "train/normal": view_root / "train" / "normal",
        "calibration/normal": view_root / "calibration" / "normal",
        "calibration/abnormal": view_root / "calibration" / "abnormal",
        "calibration/mask": view_root / "calibration" / "mask",
        "test/normal": view_root / "test" / "normal",
        "test/abnormal": view_root / "test" / "abnormal",
        "test/mask": view_root / "test" / "mask",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    counts = {key: 0 for key in dirs}
    test_normal_parts: set[str] = set()
    extra_dirs = [
        Path(extra_dir).expanduser().resolve() for extra_dir in extra_train_normal_dirs
    ]
    extra_normal_files: list[tuple[str, Path]] = []
    extra_resolved_dirs: list[str] = []
    for index, extra_dir in enumerate(extra_dirs):
        if not extra_dir.is_dir():
            raise FileNotFoundError(f"Extra normal directory not found: {extra_dir}")
        extra_normal_dir = next(
            (
                candidate
                for candidate in (
                    extra_dir / "anomalib_pcb" / "normal",
                    extra_dir / "normal",
                    extra_dir,
                )
                if candidate.is_dir()
            ),
            None,
        )
        if extra_normal_dir is None:
            raise FileNotFoundError(
                f"Extra normal directory has no normal/ folder: {extra_dir}"
            )
        extra_files = sorted(extra_normal_dir.glob("*.png"))
        if not extra_files:
            raise FileNotFoundError(
                f"Extra normal directory contains no PNGs: {extra_normal_dir}"
            )
        for path in extra_files:
            extra_normal_files.append((f"extra{index}_{path.name}", path))
        extra_resolved_dirs.append(str(extra_normal_dir))

    # Derive one contiguous category mapping from train, reused by all splits when names match.
    for path in normal_groups["train"]:
        _split, part, _view_id = _part_key(path.name)
        if part in training_part_set:
            _ensure_symlink(dirs["train/normal"] / path.name, path)
            counts["train/normal"] += 1
        elif part in calibration_part_set:
            _ensure_symlink(dirs["calibration/normal"] / path.name, path)
            counts["calibration/normal"] += 1
    # Extra normal-only viewpoints are training-only; never calibration or test.
    for link_name, path in extra_normal_files:
        _ensure_symlink(dirs["train/normal"] / link_name, path)
        counts["train/normal"] += 1
    for path in normal_groups["val"]:
        _split, part, _view_id = _part_key(path.name)
        test_normal_parts.add(part)
        _ensure_symlink(dirs["test/normal"] / path.name, path)
        counts["test/normal"] += 1
    for group_name, directory_suffix in (
        ("train", "calibration"),
        ("val", "test"),
    ):
        for path in abnormal_groups[group_name]:
            _ensure_symlink(dirs[f"{directory_suffix}/abnormal"] / path.name, path)
            _ensure_symlink(dirs[f"{directory_suffix}/mask"] / path.name, mask_src / path.name)
            counts[f"{directory_suffix}/abnormal"] += 1
            counts[f"{directory_suffix}/mask"] += 1

    manifest = {
        "source_dir": str(source),
        "view_dir": str(view_root),
        "seed": seed,
        "calibration_normal_parts": calibration_normal_parts,
        "train_normal_parts": training_parts,
        "calibration_normal_parts_ids": calibration_parts,
        "test_normal_parts": sorted(test_normal_parts),
        "counts": counts,
        "extra_train_normal_dirs": extra_resolved_dirs,
        "extra_train_normal_frames": len(extra_normal_files),
        "symlink_only": True,
    }
    manifest_path = view_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return AnomalibSplitView(
        source_dir=source,
        view_dir=view_root,
        train_normal_dir=dirs["train/normal"],
        calibration_normal_dir=dirs["calibration/normal"],
        calibration_abnormal_dir=dirs["calibration/abnormal"],
        calibration_mask_dir=dirs["calibration/mask"],
        test_normal_dir=dirs["test/normal"],
        test_abnormal_dir=dirs["test/abnormal"],
        test_mask_dir=dirs["test/mask"],
        train_normal_parts=training_parts,
        calibration_normal_parts=calibration_parts,
        test_normal_parts=sorted(test_normal_parts),
        counts=counts,
        manifest_path=manifest_path,
        extra_train_normal_dirs=extra_resolved_dirs,
    )


def resolve_anomalib_view(
    dataset_dir: str | Path,
    view_dir: str | Path | None = None,
    *,
    seed: int = 42,
    extra_train_normal_dirs: Sequence[str | Path] = (),
) -> AnomalibSplitView:
    """Resolve or deterministically rebuild the cold-storage Anomalib view."""
    dataset_root = Path(dataset_dir).expanduser().resolve()
    if (dataset_root / "anomalib_pcb").is_dir():
        source = dataset_root / "anomalib_pcb"
        default_view = Settings().cold_dir / "datasets" / "synth_v1" / "anomalib_view"
    else:
        source = dataset_root
        default_view = source.parent / "anomalib_view"
    target = (
        Path(view_dir).expanduser().resolve()
        if view_dir is not None
        else default_view
    )
    return build_anomalib_split_view(
        source,
        target,
        seed=seed,
        extra_train_normal_dirs=extra_train_normal_dirs,
    )


def build_anomalib_folder(
    view: AnomalibSplitView,
    *,
    num_workers: int = 2,
):
    """Build the Anomalib v2.9 ``Folder`` datamodule with batch size 1."""
    if num_workers > 2:
        raise ValueError("num_workers must be <= 2 for the 8 GB VRAM target host")
    from anomalib.data import Folder
    from anomalib.data.datasets.image.folder import FolderDataset
    from anomalib.data.utils.split import Split

    class _EfficientAdFolder(Folder):
        """Folder whose validation split is the normal-only calibration subset."""

        def _setup(self, _stage: str | None = None) -> None:
            super()._setup(_stage)
            self.val_data = FolderDataset(
                name=self.name,
                split=Split.TEST,
                root=self.root,
                normal_dir="calibration/normal",
                normal_test_dir="calibration/normal",
                abnormal_dir=None,
                mask_dir=None,
            )

    return _EfficientAdFolder(
        name="synth_v1_anomalib_pcb",
        root=view.view_dir,
        normal_dir="train/normal",
        normal_test_dir="calibration/normal",
        abnormal_dir="calibration/abnormal",
        mask_dir="calibration/mask",
        train_batch_size=1,
        eval_batch_size=1,
        num_workers=max(0, num_workers),
        extensions=(".png",),
        test_split_mode="from_dir",
        test_split_ratio=0.0,
        val_split_mode="none",
        val_split_ratio=0.0,
        seed=42,
    )


def prepare_imagenette_cache(cache_root: str | Path) -> Path:
    """Ensure ImageNette is extracted under ``<cold>/cache/imagenette2``."""
    cache_dir = Path(cache_root).expanduser().resolve()
    target = cache_dir / "imagenette2"
    if (target / "train").is_dir() and (target / "val").is_dir():
        return target
    from anomalib.data.utils.download import download_and_extract
    from anomalib.models.image.efficient_ad.lightning_model import (
        IMAGENETTE_DOWNLOAD_INFO,
    )

    extract_root = cache_dir / "imagenette2_extract"
    nested = extract_root / "imagenette2"
    if not (nested / "train").is_dir():
        download_and_extract(extract_root, IMAGENETTE_DOWNLOAD_INFO)
    if not (nested / "train").is_dir():
        raise FileNotFoundError(f"ImageNette archive did not extract under {nested}")
    target.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val"):
        _ensure_symlink(target / split_name, nested / split_name)
    return target


def _seed_everything(seed: int) -> None:
    import lightning.pytorch as pl

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    pl.seed_everything(seed, workers=True)


def _build_efficient_ad_module(imagenet_dir: Path, *, for_training: bool) -> Any:
    from anomalib.models import EfficientAd
    from anomalib.models.image.efficient_ad.torch_model import EfficientAdModelSize

    return EfficientAd(
        imagenet_dir=imagenet_dir,
        teacher_out_channels=384,
        model_size=EfficientAdModelSize.S,
        padding=False,
        pad_maps=True,
        pre_processor=for_training,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    )


def _inspect_onnx_model(onnx_path: Path) -> dict[str, Any]:
    import onnx

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    inputs = [
        {
            "name": tensor.name,
            "shape": [
                int(dim.dim_value) if dim.dim_value > 0 else None
                for dim in tensor.type.tensor_type.shape.dim
            ],
        }
        for tensor in model.graph.input
    ]
    outputs = [
        {
            "name": tensor.name,
            "shape": [
                int(dim.dim_value) if dim.dim_value > 0 else None
                for dim in tensor.type.tensor_type.shape.dim
            ],
        }
        for tensor in model.graph.output
    ]
    return {"inputs": inputs, "outputs": outputs}


def _find_checkpoint(out_dir: Path) -> Path:
    preferred = out_dir / "efficient_ad_s.ckpt"
    if preferred.is_file():
        return preferred
    for name in ("last.ckpt", "model.ckpt"):
        candidate = out_dir / name
        if candidate.is_file():
            return candidate
    candidates = sorted(out_dir.glob("*.ckpt"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No Lightning checkpoint written under {out_dir}")
    return candidates[-1]


def _load_module_state_dict(module: Any, checkpoint_path: Path) -> None:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    module.load_state_dict(state_dict, strict=True)


def train_efficient_ad(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    max_epochs: int = 60,
    seed: int = 42,
    export_trt: bool = True,
    num_workers: int = 2,
    device: str = "cuda",
    extra_train_normal_dirs: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Train Anomalib v2.9 EfficientAd-S, export ONNX, and build a TRT FP16 engine."""
    if max_epochs < 1:
        raise ValueError("max_epochs must be positive")
    if num_workers > 2:
        raise ValueError("num_workers must be <= 2 for the 8 GB VRAM target host")

    settings = Settings()
    cache_root = configure_cold_cache(settings.cold_dir)
    prepare_imagenette_cache(cache_root)
    view = resolve_anomalib_view(
        dataset_dir,
        seed=seed,
        extra_train_normal_dirs=extra_train_normal_dirs,
    )
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _seed_everything(seed)

    from anomalib.callbacks import ModelCheckpoint
    from anomalib.engine import Engine

    datamodule = build_anomalib_folder(view, num_workers=num_workers)
    model = _build_efficient_ad_module(cache_root / "imagenette2", for_training=True)
    checkpoint_callback = ModelCheckpoint(
        dirpath=out_dir,
        filename="efficient_ad_s",
        monitor=None,
        save_top_k=1,
        save_last=False,
        save_on_train_epoch_end=True,
        enable_version_counter=False,
    )
    engine = Engine(
        model=model,
        callbacks=[checkpoint_callback],
        default_root_dir=out_dir,
        max_epochs=max_epochs,
        accelerator="gpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        deterministic=True,
        precision="32-true",
    )
    engine.fit(model=model, datamodule=datamodule)
    checkpoint_path = _find_checkpoint(out_dir)

    del engine, model, datamodule
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    export_model = _build_efficient_ad_module(cache_root / "imagenette2", for_training=False)
    _load_module_state_dict(export_model, checkpoint_path)
    export_model.to(device).eval()
    export_tmp = out_dir / "onnx_export"
    if export_tmp.exists():
        shutil.rmtree(export_tmp)
    exported_onnx = export_model.to_onnx(
        export_root=export_tmp,
        model_file_name="model_fp32",
        input_size=(256, 256),
        dynamic_axes={},
        opset_version=18,
        input_names=["input"],
        external_data=False,
        do_constant_folding=True,
    )
    onnx_path = out_dir / "model_fp32.onnx"
    shutil.move(str(exported_onnx), onnx_path)
    for sidecar in exported_onnx.parent.glob(f"{exported_onnx.name}*"):
        shutil.move(str(sidecar), out_dir / sidecar.name)
    shutil.rmtree(export_tmp, ignore_errors=True)

    onnx_info = _inspect_onnx_model(onnx_path)
    inputs = onnx_info["inputs"]
    if len(inputs) != 1 or inputs[0]["shape"] != [1, 3, 256, 256]:
        raise RuntimeError(f"Unexpected EfficientAd ONNX input signature: {inputs}")

    del export_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    engine_path: Path | None = None
    if export_trt:
        engine_path = build_trt_fp16_engine(
            onnx_path,
            out_dir / "model_fp16.engine",
            workspace_gb=2.0,
        )

    meta: dict[str, Any] = {
        "model": "EfficientAd-S",
        "model_size": "S",
        "teacher_out_channels": 384,
        "input_size": [256, 256],
        "image_size": 512,
        "checkpoint": str(checkpoint_path),
        "onnx": str(onnx_path),
        "engine": str(engine_path) if engine_path is not None else None,
        "threshold": 0.5,
        "threshold_calibrated": False,
        "roi_masked": True,
        "roi_aggregator": DEFAULT_ROI_AGGREGATOR,
        "target_der": 0.02,
        "seed": seed,
        "max_epochs": max_epochs,
        "view_dir": str(view.view_dir),
        "view_manifest": str(view.manifest_path),
        "extra_train_normal_dirs": view.extra_train_normal_dirs,
        "imagenet_dir": str(cache_root / "imagenette2"),
        "onnx_info": onnx_info,
    }
    (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "view": view,
        "output_dir": out_dir,
        "checkpoint_path": checkpoint_path,
        "onnx_path": onnx_path,
        "engine_path": engine_path,
        "meta_path": out_dir / "model_meta.json",
    }


def calibrate_threshold(
    calibration_scores: Sequence[float],
    *,
    target_der: float = 0.02,
) -> dict[str, float | int]:
    """Pick the largest threshold whose calibration defect escape rate is <= target."""
    scores = np.asarray([float(value) for value in calibration_scores], dtype=np.float64)
    if scores.size == 0:
        raise ValueError("calibration_scores must not be empty")
    if not np.isfinite(scores).all():
        raise ValueError("calibration_scores must contain only finite values")
    if not 0.0 <= target_der < 1.0:
        raise ValueError(f"target_der must be in [0, 1), got {target_der}")
    ordered = np.sort(scores)
    max_escapes = int(math.floor(target_der * scores.size + 1e-12))
    max_escapes = min(max_escapes, scores.size - 1)
    threshold = float(ordered[max_escapes])
    escapes = int(np.count_nonzero(scores < threshold))
    return {
        "threshold": threshold,
        "target_der": float(target_der),
        "calibration_der": float(escapes / scores.size),
        "calibration_escapes": escapes,
        "calibration_count": int(scores.size),
        "max_allowed_escapes": max_escapes,
    }


def calibrate_operating_point(
    abnormal_scores: Sequence[float],
    normal_scores: Sequence[float],
    *,
    max_fcr: float = 0.10,
    der_targets: Sequence[float] = (0.05, 0.02),
) -> dict[str, Any]:
    """Select a low-glare ROI operating point with bounded false-call rate.

    Candidates are unique non-negative scores. Among thresholds whose calibration
    FCR is ``<= max_fcr``, the threshold maximizing Youden ``J = TPR - FCR`` is
    selected deterministically; ties prefer lower FCR, higher TPR, then higher
    threshold. If no feasible candidate has positive ``J``, the best feasible F1
    point is selected instead. Reference FCR values at DER-bounded thresholds
    are always returned for logging.
    """
    abn = np.asarray([float(value) for value in abnormal_scores], dtype=np.float64)
    norm = np.asarray([float(value) for value in normal_scores], dtype=np.float64)
    if abn.size == 0:
        raise ValueError("abnormal_scores must not be empty")
    if norm.size == 0:
        raise ValueError("normal_scores must not be empty")
    if not np.isfinite(abn).all():
        raise ValueError("abnormal_scores must contain only finite values")
    if not np.isfinite(norm).all():
        raise ValueError("normal_scores must contain only finite values")
    if not math.isfinite(max_fcr) or not 0.0 <= max_fcr <= 1.0:
        raise ValueError(f"max_fcr must be in [0, 1], got {max_fcr}")
    targets = [float(target) for target in der_targets]
    for target in targets:
        if not math.isfinite(target) or not 0.0 <= target < 1.0:
            raise ValueError(f"der_targets must be in [0, 1), got {target}")
    abn = np.sort(abn)
    norm = np.sort(norm)

    combined = np.concatenate([abn, norm])
    candidates = np.unique(
        np.concatenate(
            [
                abn,
                norm,
                np.array(
                    [0.0, np.nextafter(float(combined.max()), np.inf)],
                    dtype=np.float64,
                ),
            ]
        )
    )
    candidates = np.clip(candidates, 0.0, None)
    abn_ge = abn.size - np.searchsorted(abn, candidates, side="left")
    norm_ge = norm.size - np.searchsorted(norm, candidates, side="left")
    tpr = abn_ge / abn.size
    fcr = norm_ge / norm.size
    youden_j = tpr - fcr
    tp = abn_ge.astype(np.float64)
    fp = norm_ge.astype(np.float64)
    fn = abn.size - tp
    f1_denom = 2.0 * tp + fp + fn
    f1 = np.divide(
        2.0 * tp,
        f1_denom,
        out=np.zeros_like(tp),
        where=f1_denom > 0.0,
    )

    feasible = np.flatnonzero(fcr <= max_fcr + 1e-12)
    if feasible.size == 0:
        raise RuntimeError("No threshold satisfies the bounded false-call rate")
    best = min(
        feasible.tolist(),
        key=lambda idx: (
            -float(youden_j[idx]),
            float(fcr[idx]),
            -float(tpr[idx]),
            -float(candidates[idx]),
        ),
    )
    criterion = "bounded_fcr_youden_j"
    if float(youden_j[best]) <= 0.0:
        best = min(
            feasible.tolist(),
            key=lambda idx: (
                -float(f1[idx]),
                float(fcr[idx]),
                -float(tpr[idx]),
                -float(candidates[idx]),
            ),
        )
        criterion = "bounded_fcr_f1"

    threshold = float(candidates[best])
    escapes = int(abn.size - int(abn_ge[best]))
    false_calls = int(norm_ge[best])
    der_bounded: dict[str, dict[str, float | int]] = {}
    for target in targets:
        base = calibrate_threshold(abn, target_der=target)
        bounded_threshold = max(float(base["threshold"]), 0.0)
        bounded_escapes = int(np.count_nonzero(abn < bounded_threshold))
        bounded_false_calls = int(np.count_nonzero(norm >= bounded_threshold))
        der_bounded[f"der_le_{target:.2f}"] = {
            "target_der": target,
            "threshold": bounded_threshold,
            "calibration_der": float(bounded_escapes / abn.size),
            "calibration_escapes": bounded_escapes,
            "calibration_fcr": float(bounded_false_calls / norm.size),
            "calibration_false_calls": bounded_false_calls,
        }

    return {
        "threshold": threshold,
        "criterion": criterion,
        "max_fcr": float(max_fcr),
        "calibration_der": float(escapes / abn.size),
        "calibration_escapes": escapes,
        "calibration_count": int(abn.size),
        "calibration_fcr": float(false_calls / norm.size),
        "calibration_false_calls": false_calls,
        "calibration_normal_count": int(norm.size),
        "tpr": float(tpr[best]),
        "youden_j": float(youden_j[best]),
        "f1": float(f1[best]),
        "der_bounded": der_bounded,
    }


def validate_roi_mask(
    roi_mask: np.ndarray,
    *,
    image_size: int = 512,
) -> np.ndarray:
    """Validate an exact 2-D boolean ROI mask with at least one selected pixel."""
    if not isinstance(roi_mask, np.ndarray):
        raise TypeError(f"roi_mask must be a numpy.ndarray, got {type(roi_mask)!r}")
    if roi_mask.dtype != np.bool_:
        raise ValueError(f"roi_mask must have dtype bool, got {roi_mask.dtype}")
    if roi_mask.shape != (image_size, image_size):
        raise ValueError(
            f"roi_mask must have shape {(image_size, image_size)}, got {roi_mask.shape}"
        )
    if not bool(roi_mask.any()):
        raise ValueError("roi_mask must contain at least one True pixel")
    return np.ascontiguousarray(roi_mask, dtype=np.bool_)


def _roi_aggregate_values(values: torch.Tensor, aggregator: str) -> torch.Tensor:
    """Aggregate masked anomaly-map values on-device without host transfer."""
    if values.numel() == 0:
        raise ValueError("ROI aggregation requires at least one value")
    if aggregator == "max":
        return values.max()
    if aggregator == "top32_mean":
        k = min(ROI_TOP_K, int(values.numel()))
        return torch.topk(values, k=k, largest=True, sorted=False).values.mean()
    if aggregator == "p99_8":
        return torch.quantile(values, ROI_PERCENTILE)
    raise ValueError(
        f"Unsupported ROI aggregator: {aggregator!r}; expected one of {ROI_AGGREGATORS}"
    )


def _build_anomaly_result(
    anomaly_score: float,
    anomaly_map: np.ndarray,
    *,
    threshold: float,
    include_map: bool = True,
) -> AnomalyResult:
    """Build a validated AnomalyResult from a 512x512 float32 anomaly map."""
    if anomaly_map.shape != (512, 512):
        raise ValueError(f"anomaly_map must be 512x512, got {anomaly_map.shape}")
    as_float = np.asarray(anomaly_map, dtype=np.float32)
    flat_index = int(np.argmax(as_float))
    peak_y, peak_x = divmod(flat_index, as_float.shape[1])
    peak_xy = (peak_x / (as_float.shape[1] - 1), peak_y / (as_float.shape[0] - 1))
    return AnomalyResult(
        anomaly_score=float(anomaly_score),
        is_anomalous=float(anomaly_score) >= float(threshold),
        threshold=float(threshold),
        peak_score=float(as_float.max()),
        peak_xy_norm=peak_xy,
        map_mean=float(as_float.mean()),
        map_std=float(as_float.std()),
        high_anomaly_area_ratio=float(np.mean(as_float >= float(threshold))),
        anomaly_map=as_float if include_map else None,
    )


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_image_tensor(image: str | Path | Image.Image | np.ndarray) -> torch.Tensor:
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            pil_image = opened.convert("RGB")
        return TF.to_tensor(pil_image)
    if isinstance(image, Image.Image):
        return TF.to_tensor(image.convert("RGB"))
    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected HWC RGB numpy image, got {image.shape}")
        array = np.ascontiguousarray(image)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        return torch.from_numpy(array).permute(2, 0, 1).float().div(255.0)
    raise TypeError(f"Unsupported image input type: {type(image)!r}")


def _load_rgb_numpy(image: Any) -> np.ndarray:  # noqa: ANN401
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            array = np.asarray(opened.convert("RGB"), dtype=np.uint8)
    elif isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    elif isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected HWC RGB numpy image, got {image.shape}")
        array = np.clip(image, 0, 255).astype(np.uint8, copy=False)
    else:
        raise TypeError(f"Unsupported image input type: {type(image)!r}")
    if not array.flags.writeable:
        array = array.copy()
    return np.ascontiguousarray(array)


def preprocess_efficient_ad_image(
    image: Any,  # noqa: ANN401
    *,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Resize one image to the EfficientAd 256x256 [0, 1] float32 input."""
    if device is not None and torch.device(device).type == "cuda":
        array = _load_rgb_numpy(image)
        target = torch.device(device)
        tensor = torch.from_numpy(array).to(target, non_blocking=True)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        tensor = F.interpolate(
            tensor,
            size=(256, 256),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        return tensor.contiguous()
    tensor = _load_image_tensor(image)
    tensor = TF.resize(tensor, [256, 256], antialias=True)
    return tensor.unsqueeze(0).float().contiguous()



class EfficientAdPredictor:
    """EfficientAd-S predictor supporting PyTorch FP32 and TensorRT FP16 backends."""

    def __init__(
        self,
        *,
        backend: Literal["pytorch", "tensorrt"] = "pytorch",
        checkpoint_path: str | Path | None = None,
        engine_path: str | Path | None = None,
        threshold: float = 0.5,
        image_size: int = 512,
        roi_aggregator: str = DEFAULT_ROI_AGGREGATOR,
        device: str | torch.device = "cuda:0",
        model: Any | None = None,
        runner: TRTEngineRunner | None = None,
    ) -> None:
        if backend not in ("pytorch", "tensorrt"):
            raise ValueError(f"Unsupported backend: {backend!r}")
        if roi_aggregator not in ROI_AGGREGATORS:
            raise ValueError(
                f"Unsupported ROI aggregator: {roi_aggregator!r}; "
                f"expected one of {ROI_AGGREGATORS}"
            )
        self.backend = backend
        self.threshold = float(threshold)
        self.image_size = int(image_size)
        self.roi_aggregator = roi_aggregator
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable; EfficientAd requires CUDA")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
        self._module: Any | None = None
        self._runner: TRTEngineRunner | None = None
        self._input_name: str | None = None
        self._map_output: str | None = None
        self._score_output: str | None = None

        if backend == "pytorch":
            if model is None:
                if checkpoint_path is None:
                    raise ValueError("PyTorch backend requires model or checkpoint_path")
                cache_root = configure_cold_cache()
                prepare_imagenette_cache(cache_root)
                model = _build_efficient_ad_module(
                    cache_root / "imagenette2", for_training=False
                )
                _load_module_state_dict(model, Path(checkpoint_path).expanduser().resolve())
            self._module = model.to(self.device).float().eval()
        else:
            if runner is None:
                if engine_path is None:
                    raise ValueError("TensorRT backend requires engine_path or runner")
                runner = TRTEngineRunner(engine_path, device=self.device)
            self._runner = runner
            self.device = runner.device
            if len(runner.input_names) != 1:
                raise ValueError(f"Expected one engine input, got {runner.input_names}")
            self._input_name = runner.input_names[0]
            self._map_output = next(
                (name for name in runner.output_names if "anomaly_map" in name.lower()),
                None,
            )
            self._score_output = next(
                (name for name in runner.output_names if "pred_score" in name.lower()),
                None,
            )
            if self._map_output is None:
                map_candidates = [
                    name
                    for name in runner.output_names
                    if len(runner._shapes[name]) == 4 and int(np.prod(runner._shapes[name])) > 1
                ]
                if not map_candidates:
                    raise RuntimeError(
                        f"Could not locate anomaly_map output in {runner.output_names}"
                    )
                self._map_output = map_candidates[0]
            map_shape = runner._shapes[self._map_output]
            if len(map_shape) != 4 or map_shape[0] != 1 or map_shape[1] != 1:
                raise ValueError(f"Unexpected anomaly map shape: {map_shape}")

    def _prepare_input(self, image: Any) -> torch.Tensor:  # noqa: ANN401
        tensor = preprocess_efficient_ad_image(image, device=self.device).to(self.device)
        if tensor.dtype != torch.float32:
            tensor = tensor.float()
        return tensor.contiguous()

    def _forward_tensor(
        self, batch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.backend == "pytorch":
            if self._module is None:
                raise RuntimeError("PyTorch module is not initialized")
            with torch.inference_mode():
                output = self._module(batch)
            pred_score = output.pred_score
            anomaly_map = output.anomaly_map
        else:
            if self._runner is None or self._input_name is None or self._map_output is None:
                raise RuntimeError("TensorRT runner is not initialized")
            raw = self._runner.infer({self._input_name: batch})
            anomaly_map = raw[self._map_output]
            if self._score_output is not None:
                pred_score = raw[self._score_output]
            else:
                pred_score = torch.amax(anomaly_map, dim=(-2, -1))
        return pred_score, anomaly_map

    def _resize_anomaly_map(self, anomaly_map: torch.Tensor) -> torch.Tensor:
        target_size = (self.image_size, self.image_size)
        if tuple(anomaly_map.shape[-2:]) != target_size:
            resized = F.interpolate(
                anomaly_map.float(),
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
        else:
            resized = anomaly_map.float()
        return resized.reshape(target_size)

    def _prepare_roi_mask(self, roi_mask: np.ndarray | None) -> torch.Tensor | None:
        if roi_mask is None:
            return None
        validated = validate_roi_mask(roi_mask, image_size=self.image_size)
        return torch.from_numpy(validated).to(self.device)

    def _result_from_outputs(
        self,
        pred_score: torch.Tensor,
        anomaly_map: torch.Tensor,
        *,
        threshold: float,
        include_map: bool,
        roi_mask: torch.Tensor | None = None,
        roi_aggregator: str | None = None,
    ) -> AnomalyResult:
        map_2d = self._resize_anomaly_map(anomaly_map)
        if roi_mask is None:
            peak_index = torch.argmax(map_2d)
            area_ratio = (map_2d >= float(threshold)).float().mean()
            stats = torch.stack(
                [
                    map_2d.max(),
                    map_2d.mean(),
                    map_2d.std(unbiased=False),
                    area_ratio,
                    peak_index.to(map_2d.dtype),
                    pred_score.reshape(-1)[0].float(),
                ]
            ).detach().cpu().tolist()
            peak_score, map_mean, map_std, area, peak_flat, score = (
                float(v) for v in stats
            )
        else:
            if roi_mask.shape != map_2d.shape or roi_mask.dtype != torch.bool:
                raise ValueError(
                    f"roi_mask tensor must be bool with shape {tuple(map_2d.shape)}, "
                    f"got {tuple(roi_mask.shape)} {roi_mask.dtype}"
                )
            if not bool(roi_mask.any().item()):
                raise ValueError("roi_mask must contain at least one True pixel")
            roi_values = map_2d[roi_mask]
            aggregator = self.roi_aggregator if roi_aggregator is None else roi_aggregator
            score_tensor = _roi_aggregate_values(roi_values, aggregator)
            masked_for_peak = map_2d.masked_fill(~roi_mask, float("-inf"))
            peak_index = torch.argmax(masked_for_peak)
            stats = torch.stack(
                [
                    roi_values.max(),
                    roi_values.mean(),
                    roi_values.std(unbiased=False),
                    (roi_values >= float(threshold)).float().mean(),
                    peak_index.to(map_2d.dtype),
                    score_tensor,
                ]
            ).detach().cpu().tolist()
            peak_score, map_mean, map_std, area, peak_flat, score = (
                float(v) for v in stats
            )
        peak_y, peak_x = divmod(int(peak_flat), self.image_size)
        result = AnomalyResult(
            anomaly_score=score,
            is_anomalous=score >= float(threshold),
            threshold=float(threshold),
            peak_score=peak_score,
            peak_xy_norm=(
                peak_x / (self.image_size - 1),
                peak_y / (self.image_size - 1),
            ),
            map_mean=map_mean,
            map_std=map_std,
            high_anomaly_area_ratio=area,
            anomaly_map=(
                map_2d.detach().to(device="cpu", dtype=torch.float32).numpy().astype(np.float32)
                if include_map
                else None
            ),
        )
        del map_2d
        return result

    def predict(
        self,
        image: Any,  # noqa: ANN401
        *,
        threshold: float | None = None,
        return_map: bool = False,
        roi_mask: np.ndarray | None = None,
        roi_aggregator: str | None = None,
    ) -> AnomalyResult:
        """Predict anomaly score, localization stats, and optional 512x512 map.

        When ``roi_mask`` is supplied, the anomaly score, peak localization,
        mean/std, and high-anomaly area ratio are all computed strictly inside
        that exact mask. Without it, legacy full-frame scoring is unchanged.
        """
        active_threshold = self.threshold if threshold is None else float(threshold)
        if roi_aggregator is not None and roi_aggregator not in ROI_AGGREGATORS:
            raise ValueError(
                f"Unsupported ROI aggregator: {roi_aggregator!r}; "
                f"expected one of {ROI_AGGREGATORS}"
            )
        roi_tensor = self._prepare_roi_mask(roi_mask)
        batch = self._prepare_input(image)
        pred_score, anomaly_map = self._forward_tensor(batch)
        return self._result_from_outputs(
            pred_score,
            anomaly_map,
            threshold=active_threshold,
            include_map=return_map,
            roi_mask=roi_tensor,
            roi_aggregator=roi_aggregator,
        )

    def score(
        self,
        image: Any,  # noqa: ANN401
        *,
        roi_mask: np.ndarray | None = None,
        roi_aggregator: str | None = None,
    ) -> float:
        """Return just the anomaly score for calibration/evaluation loops."""
        if roi_aggregator is not None and roi_aggregator not in ROI_AGGREGATORS:
            raise ValueError(
                f"Unsupported ROI aggregator: {roi_aggregator!r}; "
                f"expected one of {ROI_AGGREGATORS}"
            )
        roi_tensor = self._prepare_roi_mask(roi_mask)
        batch = self._prepare_input(image)
        pred_score, anomaly_map = self._forward_tensor(batch)
        if roi_tensor is None:
            return float(pred_score.reshape(-1)[0].detach().cpu().item())
        map_2d = self._resize_anomaly_map(anomaly_map)
        roi_values = map_2d[roi_tensor]
        aggregator = self.roi_aggregator if roi_aggregator is None else roi_aggregator
        score_tensor = _roi_aggregate_values(roi_values, aggregator)
        return float(score_tensor.detach().cpu().item())

    def benchmark(
        self,
        sample_image: Any,  # noqa: ANN401
        warmup: int = 20,
        runs: int = 100,
    ) -> LatencyStats:
        """Benchmark raw model forward latency and process peak VRAM."""
        if warmup < 0 or runs <= 0:
            raise ValueError("warmup must be >= 0 and runs must be > 0")
        batch = self._prepare_input(sample_image)
        with torch.cuda.device(self.device):
            torch.cuda.reset_peak_memory_stats(self.device)
            with torch.inference_mode():
                for _ in range(warmup):
                    self._forward_tensor(batch)
            torch.cuda.synchronize(self.device)
            peak_vram = current_process_vram_mb(self.device.index)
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
                    self._forward_tensor(batch)
                    ends[idx].record()
            torch.cuda.synchronize(self.device)
            peak_vram = max(peak_vram, current_process_vram_mb(self.device.index))
            peak_vram = max(
                peak_vram,
                float(torch.cuda.max_memory_allocated(self.device) / (1024.0**2)),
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

    def close(self) -> None:
        self._runner = None
        self._module = None
        _cleanup_cuda()

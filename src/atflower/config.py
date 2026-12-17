"""Strict Pydantic configuration & authoritative `configs/classes.txt` loader."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

PREFIX_RE = re.compile(r"^\s*\d+\s*:\s*")


def normalize_class_slug(raw_label: str) -> str:
    """Strip numeric prefix like '10: pansy_bad' or '0: marigold_good' -> 'pansy_bad'."""
    cleaned = PREFIX_RE.sub("", raw_label.strip())
    cleaned = re.sub(r"\s+", "_", cleaned.strip().lower())
    return cleaned


@dataclass(frozen=True)
class ClassRegistry:
    """Authoritative 0-based YOLO class schema loaded strictly from `configs/classes.txt`."""

    source_path: Path
    names: tuple[str, ...]
    slug_to_id: dict[str, int]
    raw_to_id: dict[str, int]

    @property
    def num_classes(self) -> int:
        return len(self.names)

    def id_to_name(self, class_id: int) -> str:
        return self.names[class_id]

    def as_yolo_names_dict(self) -> dict[int, str]:
        return {idx: name for idx, name in enumerate(self.names)}

    def is_background_class(self, class_id: int) -> bool:
        return normalize_class_slug(self.names[class_id]) == "background"

    @property
    def active_class_ids(self) -> tuple[int, ...]:
        """Class IDs excluding any reserved `0: background` placeholder class."""
        return tuple(cid for cid in range(self.num_classes) if not self.is_background_class(cid))

    def is_good_class(self, class_id: int) -> bool:
        return normalize_class_slug(self.names[class_id]).endswith("_good")

    def is_bad_class(self, class_id: int) -> bool:
        return normalize_class_slug(self.names[class_id]).endswith("_bad")

    def resolve_label(self, raw_label: str) -> int:
        """Resolve any raw class label from a Label Studio classes.txt to Master ID (0..N-1)."""
        stripped = raw_label.strip()
        if stripped in self.raw_to_id:
            return self.raw_to_id[stripped]
        slug = normalize_class_slug(stripped)
        if slug in self.slug_to_id:
            return self.slug_to_id[slug]
        raise ValueError(
            f"Unknown class label '{raw_label}' (normalized slug='{slug}'). "
            f"All labels MUST map to authoritative classes in {self.source_path}: "
            f"{list(self.names)}"
        )


def load_class_registry(classes_file: str | Path) -> ClassRegistry:
    """Load the authoritative class list strictly from `configs/classes.txt`."""
    path = Path(classes_file).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Authoritative classes file not found: {path}")

    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not lines:
        raise ValueError(f"Authoritative classes file is empty: {path}")

    slug_to_id: dict[str, int] = {}
    raw_to_id: dict[str, int] = {}
    for idx, name in enumerate(lines):
        slug = normalize_class_slug(name)
        if not slug:
            raise ValueError(f"Invalid empty class name at line {idx + 1} in {path}")
        if slug in slug_to_id:
            raise ValueError(
                f"Duplicate normalized class slug '{slug}' in {path} (IDs {slug_to_id[slug]} and {idx})"
            )
        slug_to_id[slug] = idx
        raw_to_id[name] = idx

    return ClassRegistry(
        source_path=path,
        names=tuple(lines),
        slug_to_id=slug_to_id,
        raw_to_id=raw_to_id,
    )


class ProjectConfig(BaseModel):
    name: str = "atflower"
    experiment_id: str = "flower_count_v1"
    seed: int = 42
    strict_dataset_hash_match: bool = True


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    save_debug_log: bool = True
    quiet_third_party: bool = True


class SplitRatios(BaseModel):
    train: float = 0.70
    val: float = 0.20
    test: float = 0.10

    @model_validator(mode="after")
    def _check_sum(self) -> "SplitRatios":
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split_ratios must sum to 1.0, got {total:.6f}")
        if self.train <= 0 or self.val <= 0 or self.test <= 0:
            raise ValueError("train, val, and test ratios must all be > 0")
        return self


class OfflineAugmentConfig(BaseModel):
    mode: Literal["auto", "off", "custom"] = "auto"
    custom_target_per_class: int = Field(default=150, ge=0, le=2000)
    max_aug_per_image: int = Field(default=6, ge=1, le=12)
    enable_d4_geometry: bool = True
    enable_safe_lighting: bool = True
    brightness_delta: float = Field(default=0.15, ge=0.0, le=0.35)
    contrast_delta: float = Field(default=0.15, ge=0.0, le=0.35)
    noise_std: float = Field(default=4.0, ge=0.0, le=15.0)
    save_preview_grid: bool = True


class DatasetConfig(BaseModel):
    classes_file: str = "./configs/classes.txt"
    input_dir: str = "./data/processed"
    prepared_dir: str = "./data/prepared"
    dedup_policy: Literal["keep_most_boxes", "keep_first", "group_split"] = "keep_most_boxes"
    min_bbox_norm_size: float = Field(default=0.01, ge=0.0, lt=0.5)
    drop_empty_labels: bool = False
    pre_resize_max_side: int | None = Field(default=1280, ge=320)
    jpeg_quality: int = Field(default=92, ge=50, le=100)
    io_workers: int = Field(default=8, ge=1, le=32)
    split_ratios: SplitRatios = Field(default_factory=SplitRatios)
    hailo_calib_samples: int = Field(default=256, ge=16)
    offline_augment: OfflineAugmentConfig = Field(default_factory=OfflineAugmentConfig)


class AugmentConfig(BaseModel):
    degrees: float = Field(default=30.0, ge=0.0, le=180.0)
    translate: float = Field(default=0.12, ge=0.0, le=0.5)
    scale: float = Field(default=0.50, ge=0.0, le=0.9)
    shear: float = Field(default=2.0, ge=0.0, le=15.0)
    perspective: float = Field(default=0.0003, ge=0.0, le=0.002)
    fliplr: float = Field(default=0.50, ge=0.0, le=1.0)
    flipud: float = Field(default=0.50, ge=0.0, le=1.0)
    mosaic: float = Field(default=1.0, ge=0.0, le=1.0)
    close_mosaic: int = Field(default=15, ge=0)
    mixup: float = Field(default=0.10, ge=0.0, le=0.5)
    erasing: float = Field(default=0.15, ge=0.0, le=0.5)
    hsv_h: float = Field(default=0.008, ge=0.0, le=0.1)
    hsv_s: float = Field(default=0.30, ge=0.0, le=0.9)
    hsv_v: float = Field(default=0.35, ge=0.0, le=0.9)


ONLINE_AUGMENT_PRESETS: dict[str, dict[str, float | int]] = {
    "flower_strong_safe": {
        "degrees": 35.0,
        "translate": 0.12,
        "scale": 0.55,
        "shear": 2.0,
        "perspective": 0.0003,
        "fliplr": 0.50,
        "flipud": 0.50,
        "mosaic": 1.0,
        "close_mosaic": 15,
        "mixup": 0.12,
        "erasing": 0.15,
        "hsv_h": 0.008,
        "hsv_s": 0.30,
        "hsv_v": 0.35,
    },
    "flower_balanced": {
        "degrees": 30.0,
        "translate": 0.12,
        "scale": 0.50,
        "shear": 2.0,
        "perspective": 0.0003,
        "fliplr": 0.50,
        "flipud": 0.50,
        "mosaic": 1.0,
        "close_mosaic": 15,
        "mixup": 0.10,
        "erasing": 0.15,
        "hsv_h": 0.008,
        "hsv_s": 0.30,
        "hsv_v": 0.35,
    },
    "minimal": {
        "degrees": 15.0,
        "translate": 0.08,
        "scale": 0.35,
        "shear": 0.0,
        "perspective": 0.0,
        "fliplr": 0.50,
        "flipud": 0.50,
        "mosaic": 0.80,
        "close_mosaic": 10,
        "mixup": 0.0,
        "erasing": 0.05,
        "hsv_h": 0.006,
        "hsv_s": 0.20,
        "hsv_v": 0.25,
    },
}


class TrainingConfig(BaseModel):
    imgsz: int = Field(default=640, ge=320)
    epochs: int = Field(default=120, ge=1)
    patience: int = Field(default=30, ge=0)
    batch: int = 0
    workers: int = Field(default=4, ge=0)
    cache: Literal["auto", "ram", "disk", "none"] = "auto"
    amp: bool = True
    optimizer: str = "auto"
    lr0: float = Field(default=0.01, gt=0)
    cos_lr: bool = True
    max_det: int = Field(default=300, ge=1)
    save_period: int = Field(default=-1, ge=-1)
    sync_every_n_epochs: int = Field(default=10, ge=1)
    device: str = "auto"
    augment_preset: Literal["auto", "flower_strong_safe", "flower_balanced", "minimal", "custom"] = "auto"
    augment: AugmentConfig = Field(default_factory=AugmentConfig)

    def resolved_augment(self, auto_recommended_preset: str | None = None) -> tuple[str, AugmentConfig]:
        """Resolve effective online augmentation preset name and AugmentConfig."""
        chosen = self.augment_preset
        if chosen == "auto":
            chosen = auto_recommended_preset if auto_recommended_preset in ONLINE_AUGMENT_PRESETS else "flower_balanced"
        if chosen in ONLINE_AUGMENT_PRESETS:
            return chosen, AugmentConfig.model_validate(ONLINE_AUGMENT_PRESETS[chosen])
        return "custom", self.augment


class PMScoreWeights(BaseModel):
    counting_mae: float = 0.45
    map50_95: float = 0.35
    edge_efficiency: float = 0.20

    @model_validator(mode="after")
    def _check_sum(self) -> "PMScoreWeights":
        total = self.counting_mae + self.map50_95 + self.edge_efficiency
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"pm_score_weights must sum to 1.0, got {total:.6f}")
        return self


class EvaluationConfig(BaseModel):
    conf_sweep: list[float] = Field(
        default_factory=lambda: [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70]
    )
    iou_threshold: float = Field(default=0.50, gt=0.0, le=1.0)
    max_det: int = Field(default=300, ge=1)
    tolerance_count: int = Field(default=1, ge=0)
    pm_score_weights: PMScoreWeights = Field(default_factory=PMScoreWeights)

    @field_validator("conf_sweep")
    @classmethod
    def _validate_conf_sweep(cls, values: list[float]) -> list[float]:
        if not values:
            raise ValueError("conf_sweep cannot be empty")
        for v in values:
            if not (0.0 < v < 1.0):
                raise ValueError(f"conf_sweep value must be in (0, 1), got {v}")
        return sorted(set(values))


class ExportConfig(BaseModel):
    target_hw_arch: Literal["hailo8", "hailo8l", "hailo10h", "hailo15h", "hailo15l"] = "hailo10h"
    onnx_opset: int = Field(default=12, ge=11, le=19)
    imgsz: int = Field(default=640, ge=320)
    simplify: bool = True
    dynamic: bool = False
    compile_hef: bool = True
    export_ncnn: bool = True
    build_rpi5_bundle: bool = True
    rpi5_bundle_models: Literal["all", "winner_only"] = "all"
    hailo_dfc_venv: str = "/content/hailo_dfc_venv"
    hailo_int8_conf_offset: float = Field(default=-0.05, ge=-0.30, le=0.10)
    parity_sample_images: int = Field(default=5, ge=1)

    @field_validator("dynamic")
    @classmethod
    def _enforce_static_for_hailo(cls, v: bool) -> bool:
        if v:
            raise ValueError("Hailo DFC requires static input shapes: export.dynamic MUST be false")
        return v


class TrackingConfig(BaseModel):
    mlflow_mode: Literal["auto", "on", "off"] = "auto"
    dagshub_repo_owner: str = "SatangThevalue"
    dagshub_repo_name: str = "ATFlower"
    experiment_name: str = "auto"
    log_non_photo_charts: bool = True
    log_model_weights: bool = False
    fallback_local_mlruns: bool = True


class DvcConfig(BaseModel):
    mode: Literal["off", "on", "auto"] = "off"
    remote_name: str = "origin"
    remote_url: str = "https://dagshub.com/SatangThevalue/ATFlower.dvc"
    auto_pull: bool = False
    auto_push: bool = False
    block_dataset_media_push: bool = True


class PipelineConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    dvc: DvcConfig = Field(default_factory=DvcConfig)


class ModelOnnxExportConfig(BaseModel):
    opset: int = 12
    dynamic: bool = False
    simplify: bool = True
    nms: bool = False


class ModelHailoExportConfig(BaseModel):
    backend: Literal["ultralytics_first", "dfc_only", "ultralytics_only"] = "ultralytics_first"
    optimization_level: int = Field(default=2, ge=0, le=4)
    compression_level: int = Field(default=0, ge=0, le=5)
    alls_extra_lines: list[str] = Field(default_factory=list)
    int8_conf_offset: float = -0.05
    notes: str = ""


class ModelSpec(BaseModel):
    key: str
    display_name: str
    family: Literal["yolov8", "yolo11", "yolo26"]
    weights: str
    architecture: str = "anchor_free_nms"
    enabled: bool = True
    train_overrides: dict[str, Any] = Field(default_factory=dict)
    onnx_export: ModelOnnxExportConfig = Field(default_factory=ModelOnnxExportConfig)
    hailo_export: ModelHailoExportConfig = Field(default_factory=ModelHailoExportConfig)


class ModelsRegistryConfig(BaseModel):
    models: list[ModelSpec]

    @model_validator(mode="after")
    def _check_unique_keys(self) -> "ModelsRegistryConfig":
        keys = [m.key for m in self.models]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate model keys found in models.yaml: {keys}")
        if not any(m.enabled for m in self.models):
            raise ValueError("At least one model must be enabled in models.yaml")
        return self

    def enabled_models(self) -> list[ModelSpec]:
        return [m for m in self.models if m.enabled]

    def with_scale(self, scale: Literal["n", "s", "m", "l", "x"]) -> "ModelsRegistryConfig":
        """Return a copy of the registry with all model weights switched to the chosen scale (n/s/m/l/x)."""
        scale_re = re.compile(r"^(yolo(?:v8|11|26))[nsmlx](\.pt)$")
        updated: list[ModelSpec] = []
        for m in self.models:
            new_w = scale_re.sub(rf"\g<1>{scale}\g<2>", m.weights)
            new_name = re.sub(r"(YOLO(?:v8|11|26))[nsmlx]\b", rf"\g<1>{scale}", m.display_name)
            updated.append(m.model_copy(update={"weights": new_w, "display_name": new_name}))
        return ModelsRegistryConfig(models=updated)


class DriveFoldersConfig(BaseModel):
    raw_processed: str = "01_raw_processed"
    prepared_dataset: str = "02_prepared_dataset"
    runs: str = "03_runs"
    exports: str = "04_exports"
    reports: str = "05_reports"
    hailo_wheels: str = "99_tools/hailo_wheels"


class ColabDriveInnerConfig(BaseModel):
    default_folder_url: str = "https://drive.google.com/drive/u/0/folders/1LxrgSMJw82J2oMK3GpkX1j2kxwKOn0I0"
    mount_point: str = "/content/drive"
    shortcut_name: str = "atflower_shared_workspace"
    auto_create_shortcut: bool = True
    local_staging_dir: str = "/content/atflower_work"
    folders: DriveFoldersConfig = Field(default_factory=DriveFoldersConfig)


class ColabDriveConfig(BaseModel):
    drive: ColabDriveInnerConfig = Field(default_factory=ColabDriveInnerConfig)


def _read_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Configuration file not found: {p.resolve()}")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping in {p}")
    return data


def load_pipeline_config(path: str | Path = "configs/pipeline.yaml") -> PipelineConfig:
    return PipelineConfig.model_validate(_read_yaml(path))


def load_models_config(path: str | Path = "configs/models.yaml") -> ModelsRegistryConfig:
    return ModelsRegistryConfig.model_validate(_read_yaml(path))


def load_colab_drive_config(path: str | Path = "configs/colab_drive.yaml") -> ColabDriveConfig:
    return ColabDriveConfig.model_validate(_read_yaml(path))


def resolve_project_path(raw_path: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve relative paths against project root (or cwd)."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    root = base_dir if base_dir is not None else Path.cwd()
    return (root / p).resolve()

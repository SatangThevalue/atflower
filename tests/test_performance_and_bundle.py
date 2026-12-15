"""Tests for Single-Archive `.tar` bundle pack/unpack, parallel determinism, and fast train settings."""

from __future__ import annotations

from pathlib import Path

from atflower.config import PipelineConfig, load_models_config
from atflower.data.splitter import prepare_dataset
from atflower.training.drive_sync import (
    PREPARED_BUNDLE_FILENAME,
    pack_prepared_bundle,
    stage_dataset_to_local_ssd,
    sync_essential_checkpoints,
)
from atflower.training.engine import build_train_kwargs


def test_tar_bundle_pack_unpack_and_cache_hit(
    synthetic_label_studio_root: Path,
    master_classes_file: Path,
    tmp_path: Path,
) -> None:
    cfg = PipelineConfig()
    cfg.dataset.io_workers = 4
    cfg.dataset.hailo_calib_samples = 16
    cfg.dataset.pre_resize_max_side = 320
    cfg.dataset.offline_augment.mode = "custom"
    cfg.dataset.offline_augment.custom_target_per_class = 6

    local_built = tmp_path / "local_build"
    res = prepare_dataset(
        pipeline_cfg=cfg,
        input_dir=synthetic_label_studio_root,
        prepared_dir=local_built,
        classes_file=master_classes_file,
        dry_run=False,
    )

    # 1. Pack into ONE single .tar bundle on simulated Shared Drive
    fake_drive_prepared = tmp_path / "drive_02_prepared"
    tar_path = pack_prepared_bundle(local_built, fake_drive_prepared)
    assert tar_path.name == PREPARED_BUNDLE_FILENAME
    assert tar_path.exists()
    assert (fake_drive_prepared / "split_manifest.json").exists()
    assert (fake_drive_prepared / "diagnostics" / "pretrain_health_report.json").exists()
    # Individual images/labels subdirs are NOT sprawled on Drive FUSE!
    assert not (fake_drive_prepared / "images").exists()

    # 2. Extract fast bundle onto fresh Local SSD staging dir
    staging_root = tmp_path / "fresh_colab_work"
    staged = stage_dataset_to_local_ssd(fake_drive_prepared, staging_root)
    assert (staged / "data.yaml").exists()
    assert (staged / "images" / "train").is_dir()
    assert (staged / "hailo_calib").is_dir()
    assert len(list((staged / "images" / "train").glob("*.jpg"))) == res.split_counts["train"]

    import yaml

    staged_yaml = yaml.safe_load((staged / "data.yaml").read_text(encoding="utf-8"))
    assert staged_yaml["path"] == str(staged.resolve())

    # 3. Simulate stale relative `path: .` on cached Local SSD -> cache hit MUST self-heal path!
    staged_yaml["path"] = "."
    (staged / "data.yaml").write_text(yaml.safe_dump(staged_yaml, sort_keys=False), encoding="utf-8")
    staged_again = stage_dataset_to_local_ssd(fake_drive_prepared, staging_root)
    assert staged_again == staged
    healed_yaml = yaml.safe_load((staged_again / "data.yaml").read_text(encoding="utf-8"))
    assert healed_yaml["path"] == str(staged_again.resolve())


def test_parallel_determinism_across_worker_counts(
    synthetic_label_studio_root: Path,
    master_classes_file: Path,
    tmp_path: Path,
) -> None:
    cfg1 = PipelineConfig()
    cfg1.dataset.io_workers = 1
    cfg1.dataset.pre_resize_max_side = 320
    cfg1.dataset.offline_augment.mode = "custom"
    cfg1.dataset.offline_augment.custom_target_per_class = 6

    cfg8 = cfg1.model_copy(deep=True)
    cfg8.dataset.io_workers = 8

    r1 = prepare_dataset(cfg1, synthetic_label_studio_root, tmp_path / "p1", master_classes_file, dry_run=False)
    r8 = prepare_dataset(cfg8, synthetic_label_studio_root, tmp_path / "p8", master_classes_file, dry_run=False)
    assert r1.dataset_sha256 == r8.dataset_sha256
    assert r1.split_counts == r8.split_counts


def test_lightweight_checkpoint_sync_and_smart_train_kwargs(repo_root: Path, tmp_path: Path) -> None:
    src = tmp_path / "local_run"
    (src / "weights").mkdir(parents=True)
    (src / "weights" / "best.pt").write_bytes(b"best")
    (src / "weights" / "last.pt").write_bytes(b"last")
    (src / "weights" / "epoch10.pt").write_bytes(b"bloat-epoch")
    (src / "results.csv").write_text("epoch,map\n1,0.5\n", encoding="utf-8")
    (src / "train_batch0.jpg").write_bytes(b"plot-bloat")

    dst = tmp_path / "drive_run"
    sync_essential_checkpoints(src, dst)
    assert (dst / "weights" / "best.pt").exists()
    assert (dst / "weights" / "last.pt").exists()
    assert (dst / "results.csv").exists()
    assert not (dst / "weights" / "epoch10.pt").exists()
    assert not (dst / "train_batch0.jpg").exists()

    p_cfg = PipelineConfig()
    m_cfg = load_models_config(repo_root / "configs" / "models.yaml")
    kwargs = build_train_kwargs(
        pipeline_cfg=p_cfg,
        model_spec=m_cfg.enabled_models()[0],
        data_yaml=tmp_path / "data.yaml",
        project_dir=tmp_path / "runs",
        run_name="yolov8",
        auto_recommended_preset="flower_strong_safe",
    )
    assert kwargs["amp"] is True
    assert kwargs["save_period"] == -1
    assert kwargs["cache"] in ("ram", "disk")
    assert kwargs["batch"] > 0

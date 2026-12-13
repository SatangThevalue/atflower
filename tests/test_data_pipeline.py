"""Tests for multi-folder Label Studio ingestion, 1_marigold 0->1 remap, MD5 dedup, split & calib."""

from __future__ import annotations

from pathlib import Path

import yaml

from atflower.config import PipelineConfig
from atflower.data.splitter import prepare_dataset


def test_prepare_dataset_remaps_dedups_filters_and_is_deterministic(
    synthetic_label_studio_root: Path,
    master_classes_file: Path,
    tmp_path: Path,
) -> None:
    cfg = PipelineConfig()
    cfg.dataset.hailo_calib_samples = 16
    cfg.dataset.pre_resize_max_side = 320

    out1 = tmp_path / "prepared_run1"
    res1 = prepare_dataset(
        pipeline_cfg=cfg,
        input_dir=synthetic_label_studio_root,
        prepared_dir=out1,
        classes_file=master_classes_file,
        dry_run=False,
    )

    out2 = tmp_path / "prepared_run2"
    res2 = prepare_dataset(
        pipeline_cfg=cfg,
        input_dir=synthetic_label_studio_root,
        prepared_dir=out2,
        classes_file=master_classes_file,
        dry_run=False,
    )

    # 1. 100% deterministic SHA-256 fingerprint across repeated runs
    assert res1.dataset_sha256 == res2.dataset_sha256
    assert res1.split_counts == res2.split_counts

    # 2. Duplicate MD5 pair in `4_ dianthus_bad` -> 1 dropped, kept `dup_b.jpg` (3 boxes vs 1 box)
    qa = res1.qa_report
    assert qa["images_scanned"] == 22
    assert qa["duplicate_md5_groups_found"] == 1
    assert qa["duplicate_images_dropped"] == 1
    assert qa["images_after_cleaning"] == 21
    assert "dup_b.jpg (3 boxes)" in qa["duplicate_audit_details"][0]["kept"]

    # 3. Micro-box (0.002 x 0.002) filtered cleanly
    assert qa["micro_boxes_filtered_count"] == 1

    # 4. Exact class remapping: `1_ marigold_good` ID 0 -> Master ID 1 (10 boxes); `10_ pansy_bad` stays ID 0 (5 boxes)
    assert "1_ marigold_good" in qa["remapped_class_events"]
    assert "10_ pansy_bad" not in qa["remapped_class_events"]
    per_cls = {row["class_id"]: row["boxes"] for row in qa["per_class_summary"]}
    assert per_cls[0] == 5   # 10: pansy_bad
    assert per_cls[1] == 10  # 1: marigold_good (remapped from 0 -> 1!)
    assert per_cls[4] == 7   # 4: dianthus_bad (3 from dup_b + 4 from db_0..3)
    assert per_cls[7] == 5   # 7: persian_violet_good (micro-box excluded!)

    # 5. Generated data.yaml matches configs/classes.txt 100%
    assert res1.data_yaml_path and res1.data_yaml_path.exists()
    data_yaml = yaml.safe_load(res1.data_yaml_path.read_text(encoding="utf-8"))
    assert data_yaml["nc"] == 10
    assert data_yaml["names"][0] == "10: pansy_bad"
    assert data_yaml["names"][1] == "1: marigold_good"

    # 6. Hailo INT8 calibration set generated cleanly
    assert res1.calib_summary is not None
    assert res1.calib_summary["num_images"] > 0
    assert (out1 / "hailo_calib").is_dir()

"""
Fast Local-SSD Staging, Single-Archive `.tar` Bundle & Lightweight Google Drive Sync for Colab.

Eliminates Google Drive FUSE's small-file write bottleneck (4,500+ tiny files -> 1 fast `.tar`
bundle + readable manifests/diagnostics) for 15-30x faster Colab Prepare & Stage loading!
"""

from __future__ import annotations

import json
import shutil
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from atflower.logging_utils import get_logger

logger = get_logger(__name__)

PREPARED_BUNDLE_FILENAME = "atflower_prepared_bundle.tar"
_BUNDLE_CONTENTS = ("images", "labels", "hailo_calib", "data.yaml", "classes.txt")
_SIDECAR_FILES = ("split_manifest.json", "qa_report.json", "calib_manifest.json", "data.yaml", "classes.txt")
_ESSENTIAL_CKPT_RELPATHS = (
    Path("weights/best.pt"),
    Path("weights/last.pt"),
    Path("results.csv"),
    Path("run_state.json"),
    Path("args.yaml"),
)


def pack_prepared_bundle(
    local_prepared_dir: Path,
    drive_prepared_dir: Path,
) -> Path:
    """
    Pack a locally prepared dataset into ONE uncompressed `.tar` archive on Shared Google Drive
    alongside human-readable manifests & `diagnostics/` charts (replaces ~4,500 FUSE file writes
    with ~10 fast writes!).
    """
    src = local_prepared_dir.resolve()
    dst = drive_prepared_dir.resolve()
    dst.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    local_tmp_tar = src.parent / f".{PREPARED_BUNDLE_FILENAME}.tmp"
    with tarfile.open(local_tmp_tar, mode="w") as tf:
        for rel_name in _BUNDLE_CONTENTS:
            target = src / rel_name
            if target.exists():
                tf.add(target, arcname=rel_name)

    size_mb = local_tmp_tar.stat().st_size / (1024 * 1024)
    dst_tar = dst / PREPARED_BUNDLE_FILENAME
    logger.info(
        "[Bundle] Uploading single archive '%s' (%.1f MB) to Shared Drive: %s...",
        PREPARED_BUNDLE_FILENAME,
        size_mb,
        dst,
    )
    shutil.copy2(local_tmp_tar, dst_tar)
    local_tmp_tar.unlink(missing_ok=True)

    # Copy lightweight manifests & diagnostics/ directly so teammates can browse them on Drive
    for fname in _SIDECAR_FILES:
        f_src = src / fname
        if f_src.exists():
            shutil.copy2(f_src, dst / fname)

    diag_src = src / "diagnostics"
    if diag_src.is_dir():
        shutil.copytree(diag_src, dst / "diagnostics", dirs_exist_ok=True)

    elapsed = time.perf_counter() - t0
    logger.info("[Bundle] Packed & synced to Shared Drive in %.1fs -> %s", elapsed, dst_tar)
    return dst_tar


def ensure_data_yaml_path(dataset_dir: Path) -> Path:
    """
    Ensure `path:` inside `data.yaml` is the exact resolved absolute path of `dataset_dir`.
    Ultralytics 8.4+ resolves relative `path: .` against CWD / `datasets_dir` instead of
    `data.yaml.parent`, which causes FileNotFoundError when training from another directory.
    """
    resolved_dir = dataset_dir.resolve()
    yaml_path = resolved_dir / "data.yaml"
    if not yaml_path.exists():
        return yaml_path
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        expected = str(resolved_dir)
        if data.get("path") != expected:
            data["path"] = expected
            yaml_path.write_text(
                yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            logger.info("Updated data.yaml path -> %s", expected)
    except Exception as exc:
        logger.warning("Could not normalize data.yaml path in %s: %s", yaml_path, exc)
    return yaml_path


def stage_dataset_to_local_ssd(
    prepared_dataset_dir: Path,
    local_staging_root: Path,
    force_refresh: bool = False,
) -> Path:
    """
    Stage prepared dataset from Shared Drive onto Colab's fast local NVMe SSD (`/content/atflower_work/dataset`).
      - Fast path: extracts single `atflower_prepared_bundle.tar` in ~5 seconds!
      - Backward-compatible fallback: copies unpacked folder if no `.tar` bundle exists.
      - Instant cache hit if local SSD `dataset_sha256` already matches.
    """
    src = prepared_dataset_dir.resolve()
    dst = (local_staging_root / "dataset").resolve()

    if src == dst:
        ensure_data_yaml_path(src)
        return src

    src_manifest = src / "split_manifest.json"
    dst_manifest = dst / "split_manifest.json"
    if (
        not force_refresh
        and src_manifest.exists()
        and dst_manifest.exists()
        and (dst / "data.yaml").exists()
        and _read_dataset_sha(src_manifest) == _read_dataset_sha(dst_manifest)
    ):
        logger.info("Local SSD dataset cache hit (dataset_sha256 matched): %s", dst)
        ensure_data_yaml_path(dst)
        return dst

    t0 = time.perf_counter()
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    bundle_tar = src / PREPARED_BUNDLE_FILENAME
    if bundle_tar.exists():
        logger.info(
            "Fast-extracting '%s' (%.1f MB) to local SSD: %s...",
            PREPARED_BUNDLE_FILENAME,
            bundle_tar.stat().st_size / (1024 * 1024),
            dst,
        )
        with tarfile.open(bundle_tar, mode="r") as tf:
            if hasattr(tarfile, "data_filter"):
                tf.extractall(path=dst, filter="data")
            else:
                tf.extractall(path=dst)
        for fname in _SIDECAR_FILES:
            f_src = src / fname
            if f_src.exists():
                shutil.copy2(f_src, dst / fname)
        if (src / "diagnostics").is_dir():
            shutil.copytree(src / "diagnostics", dst / "diagnostics", dirs_exist_ok=True)
        ensure_data_yaml_path(dst)
        logger.info("Dataset extracted to local SSD in %.1fs -> %s", time.perf_counter() - t0, dst)
        return dst

    logger.info("Staging unpacked dataset to fast local SSD: %s -> %s", src, dst)
    shutil.copytree(src, dst, dirs_exist_ok=True)
    ensure_data_yaml_path(dst)
    logger.info("Dataset staging completed in %.1fs -> %s", time.perf_counter() - t0, dst)
    return dst


def _read_dataset_sha(manifest_path: Path) -> str | None:
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data.get("dataset_sha256")
    except Exception:
        return None


def read_run_state(model_run_dir: Path) -> dict[str, Any]:
    state_file = model_run_dir / "run_state.json"
    if not state_file.exists():
        return {}
    try:
        return json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_run_state(model_run_dir: Path, payload: dict[str, Any]) -> Path:
    model_run_dir.mkdir(parents=True, exist_ok=True)
    enriched = {
        **payload,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    state_file = model_run_dir / "run_state.json"
    state_file.write_text(json.dumps(enriched, indent=2, ensure_ascii=False), encoding="utf-8")
    return state_file


def sync_essential_checkpoints(src_dir: Path, dst_dir: Path) -> None:
    """
    Fast periodic Drive sync during training: copies ONLY essential resume & tracking files
    (`best.pt`, `last.pt`, `results.csv`, `run_state.json`, `args.yaml`) instead of dozens of plots.
    """
    if not src_dir.exists() or src_dir.resolve() == dst_dir.resolve():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for rel in _ESSENTIAL_CKPT_RELPATHS:
        s_file = src_dir / rel
        if s_file.is_file():
            t_file = dst_dir / rel
            t_file.parent.mkdir(parents=True, exist_ok=True)
            if not t_file.exists() or s_file.stat().st_mtime > t_file.stat().st_mtime:
                shutil.copy2(s_file, t_file)


def sync_directory(src_dir: Path, dst_dir: Path) -> None:
    """Safely mirror final training artifacts (weights, CSVs, plots) from local SSD to Shared Drive."""
    if not src_dir.exists() or src_dir.resolve() == dst_dir.resolve():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.rglob("*"):
        rel = item.relative_to(src_dir)
        target = dst_dir / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or item.stat().st_mtime > target.stat().st_mtime:
                shutil.copy2(item, target)

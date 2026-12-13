"""Fast local-SSD staging and resilient Google Drive checkpoint synchronization for Colab."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from atflower.logging_utils import get_logger

logger = get_logger(__name__)


def stage_dataset_to_local_ssd(
    prepared_dataset_dir: Path,
    local_staging_root: Path,
    force_refresh: bool = False,
) -> Path:
    """
    Copy prepared dataset from slow Google Drive FUSE to Colab's fast local SSD (`/content/atflower_work/dataset`).
    Skips copy if `split_manifest.json` hash already matches on local SSD.
    """
    src = prepared_dataset_dir.resolve()
    dst = (local_staging_root / "dataset").resolve()

    if src == dst:
        return src

    src_manifest = src / "split_manifest.json"
    dst_manifest = dst / "split_manifest.json"
    if (
        not force_refresh
        and src_manifest.exists()
        and dst_manifest.exists()
        and _read_dataset_sha(src_manifest) == _read_dataset_sha(dst_manifest)
    ):
        logger.info("Local SSD dataset cache hit (dataset_sha256 matched): %s", dst)
        return dst

    logger.info("Staging prepared dataset to fast local SSD: %s -> %s", src, dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)
    logger.debug("Dataset staging completed: %s", dst)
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


def sync_directory(src_dir: Path, dst_dir: Path) -> None:
    """Safely mirror training artifacts (weights, CSVs, plots) from local SSD to Shared Drive."""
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

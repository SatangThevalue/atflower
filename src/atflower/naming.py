"""
Automatic Experiment ID, Canonical Artifact Naming & Multi-User Team Ledger for Shared Drive.

Prevents human naming errors and accidental overwrites when multiple teammates train/export
into the same Shared Google Drive folder:
  - Experiment ID:   `exp_<YYYYMMDD_HHMMSS>_<scale>_<hw_arch>_<operator>_<hash6>`
  - PyTorch weight:  `atflower_<model_variant>_<exp_id>_best.pt`
  - Static ONNX:     `atflower_<model_variant>_<exp_id>_img<imgsz>.onnx`
  - Hailo HEF:       `atflower_<model_variant>_<exp_id>_img<imgsz>_<hw_arch>.hef`
  - Hailo .alls:     `atflower_<model_variant>_<exp_id>_<hw_arch>.alls`
  - Team Ledger:     `03_runs/_TEAM_EXPERIMENTS_LEDGER.csv`
"""

from __future__ import annotations

import csv
import getpass
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from atflower.logging_utils import get_logger

logger = get_logger(__name__)

_SAFE_SLUG_RE = re.compile(r"[^a-z0-9]+")


def sanitize_slug(value: str, fallback: str = "team", max_len: int = 16) -> str:
    """Convert any email/username/text into a clean lowercase alphanumeric slug."""
    raw = (value or "").strip().lower()
    if "@" in raw:
        raw = raw.split("@", 1)[0]
    cleaned = _SAFE_SLUG_RE.sub("_", raw).strip("_")
    if not cleaned:
        return fallback
    return cleaned[:max_len].strip("_") or fallback


def _try_colab_secret(key: str) -> str | None:
    """Safely read a key from Google Colab Secrets (`google.colab.userdata`) if running on Colab."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        val = userdata.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    except Exception:
        pass
    return None


def get_colab_or_env(
    keys: tuple[str, ...],
    explicit: str = "",
    default: str = "",
) -> tuple[str, str]:
    """
    Resolve a setting with strict priority:
      1. Explicit non-empty value (e.g., typed in Colab form / CLI flag)
      2. OS environment variable (`os.environ`)
      3. Google Colab Secret (`google.colab.userdata`)
      4. Fallback `default`
    Returns `(resolved_value, source_label)`.
    """
    if explicit and str(explicit).strip():
        return str(explicit).strip(), "form"
    for k in keys:
        env_val = os.environ.get(k)
        if env_val is not None and env_val.strip():
            return env_val.strip(), f"env:{k}"
    for k in keys:
        sec_val = _try_colab_secret(k)
        if sec_val:
            return sec_val, f"colab_secret:{k}"
    return default, "default"


def detect_operator_tag(explicit_operator: str | None = None) -> str:
    """Detect a clean operator tag from explicit input, Colab Secrets/env, or OS user."""
    if explicit_operator and explicit_operator.strip():
        return sanitize_slug(explicit_operator)
    for k in ("OPERATOR_NAME", "ATFLOWER_OPERATOR"):
        val, _ = get_colab_or_env((k,))
        if val and val.lower() != "root":
            return sanitize_slug(val)
    for env_key in ("USER", "USERNAME"):
        val = os.environ.get(env_key)
        if val and val.strip() and val.strip().lower() != "root":
            return sanitize_slug(val)
    try:
        user = getpass.getuser()
        if user and user.lower() != "root":
            return sanitize_slug(user)
    except Exception:
        pass
    return "colab"


def extract_model_variant(weights_filename: str, fallback_key: str) -> str:
    """Extract e.g. 'yolov8s', 'yolo11n', 'yolo26s' from `weights` string."""
    stem = Path(weights_filename).stem.lower()
    m = re.match(r"^(yolo(?:v8|11|26)[nsmlx]?)", stem)
    return m.group(1) if m else sanitize_slug(fallback_key, fallback="yolo")


def generate_experiment_id(
    model_scale: str = "s",
    hw_arch: str = "hailo10h",
    dataset_sha256: str = "",
    operator: str | None = None,
    now_utc: datetime | None = None,
) -> str:
    """Generate a collision-free, human-readable experiment ID for multi-user Shared Drive."""
    ts = (now_utc or datetime.now(timezone.utc)).strftime("%Y%m%d_%H%M%S")
    scale_slug = sanitize_slug(model_scale, fallback="s", max_len=4)
    hw_slug = sanitize_slug(hw_arch, fallback="hailo10h", max_len=10)
    op_slug = detect_operator_tag(operator)
    hash6 = sanitize_slug(dataset_sha256[:6], fallback="nodata", max_len=6) if dataset_sha256 else "nodata"
    return f"exp_{ts}_{scale_slug}_{hw_slug}_{op_slug}_{hash6}"


def find_latest_experiment_id(
    runs_root: Path | None = None,
    exports_root: Path | None = None,
    prefer_incomplete: bool = False,
) -> str | None:
    """
    Auto-detect the most recent experiment folder under `03_runs/` (or `04_exports/`).
    When `prefer_incomplete=True` (for resume_latest), prefers an experiment that still has
    a model with `status == 'running'` or missing completed models.
    """
    candidates: list[tuple[float, str, bool]] = []
    seen: set[str] = set()

    for root in (runs_root, exports_root):
        if root is None or not root.exists():
            continue
        for child in root.iterdir():
            if not child.is_dir() or child.name.startswith((".", "_")):
                continue
            if child.name in seen:
                continue
            seen.add(child.name)
            is_incomplete = _is_experiment_incomplete(child)
            mtime = child.stat().st_mtime
            candidates.append((mtime, child.name, is_incomplete))

    if not candidates:
        return None

    if prefer_incomplete:
        incomplete = [c for c in candidates if c[2]]
        if incomplete:
            incomplete.sort(key=lambda x: (x[0], x[1]), reverse=True)
            return incomplete[0][1]

    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][1]


# Backwards-compatible alias for notebook standalone export cells
resolve_latest_experiment_id = find_latest_experiment_id


def _is_experiment_incomplete(exp_dir: Path) -> bool:
    for key in ("yolov8", "yolo11", "yolo26"):
        state_file = exp_dir / key / "run_state.json"
        if not state_file.exists():
            return True
        try:
            st = json.loads(state_file.read_text(encoding="utf-8"))
            if st.get("status") != "completed":
                return True
        except Exception:
            return True
    return False


def resolve_experiment_id(
    mode: Literal["auto_new", "resume_latest", "custom"] = "auto_new",
    custom_id: str = "",
    runs_root: Path | None = None,
    exports_root: Path | None = None,
    model_scale: str = "s",
    hw_arch: str = "hailo8",
    dataset_sha256: str = "",
    operator: str | None = None,
) -> str:
    """Resolve experiment ID automatically according to `mode` to prevent human overwrite errors."""
    if mode == "custom":
        cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", (custom_id or "").strip()).strip("_")
        if not cleaned or cleaned.upper() in {"AUTO", "LATEST"}:
            raise ValueError("Custom mode requires a non-empty CUSTOM_EXPERIMENT_ID.")
        logger.info("Using custom experiment_id: %s", cleaned)
        return cleaned

    if mode == "resume_latest":
        latest = find_latest_experiment_id(
            runs_root=runs_root, exports_root=exports_root, prefer_incomplete=True
        )
        if latest:
            logger.info("Auto-selected latest experiment_id to resume: %s", latest)
            return latest
        logger.info("No previous experiment found to resume; generating a new auto experiment_id.")

    new_id = generate_experiment_id(
        model_scale=model_scale,
        hw_arch=hw_arch,
        dataset_sha256=dataset_sha256,
        operator=operator,
    )
    logger.info("Auto-generated collision-free experiment_id: %s", new_id)
    return new_id


@dataclass(frozen=True)
class CanonicalArtifactNames:
    """Self-describing filenames so weights/ONNX/HEF can never be mixed up on Drive or RPi 5."""

    project: str
    model_variant: str
    experiment_id: str
    imgsz: int
    hw_arch: str

    @property
    def best_pt(self) -> str:
        return f"{self.project}_{self.model_variant}_{self.experiment_id}_best.pt"

    @property
    def onnx(self) -> str:
        return f"{self.project}_{self.model_variant}_{self.experiment_id}_img{self.imgsz}.onnx"

    @property
    def hef(self) -> str:
        return (
            f"{self.project}_{self.model_variant}_{self.experiment_id}"
            f"_img{self.imgsz}_{self.hw_arch}.hef"
        )

    @property
    def alls(self) -> str:
        return f"{self.project}_{self.model_variant}_{self.experiment_id}_{self.hw_arch}.alls"

    @property
    def metadata_yaml(self) -> str:
        return "metadata.yaml"


def build_artifact_names(
    project_name: str,
    weights_filename: str,
    model_key: str,
    experiment_id: str,
    imgsz: int = 640,
    hw_arch: str = "hailo8",
) -> CanonicalArtifactNames:
    return CanonicalArtifactNames(
        project=sanitize_slug(project_name, fallback="atflower", max_len=16),
        model_variant=extract_model_variant(weights_filename, model_key),
        experiment_id=experiment_id,
        imgsz=imgsz,
        hw_arch=sanitize_slug(hw_arch, fallback="hailo8", max_len=12),
    )


LEDGER_FIELDS = [
    "experiment_id",
    "operator",
    "updated_at_utc",
    "stage",
    "status",
    "model_scale",
    "hw_arch",
    "dataset_sha256",
    "winner_model",
    "notes",
]


def record_team_ledger(
    runs_root: Path,
    experiment_id: str,
    stage: str,
    status: str,
    operator: str | None = None,
    model_scale: str = "",
    hw_arch: str = "",
    dataset_sha256: str = "",
    winner_model: str = "",
    notes: str = "",
) -> Path:
    """Append/upsert a row into `03_runs/_TEAM_EXPERIMENTS_LEDGER.csv` for full team visibility."""
    runs_root.mkdir(parents=True, exist_ok=True)
    ledger_path = runs_root / "_TEAM_EXPERIMENTS_LEDGER.csv"

    rows: list[dict[str, Any]] = []
    if ledger_path.exists():
        try:
            with ledger_path.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            rows = []

    explicit_op = sanitize_slug(operator) if (operator and operator.strip()) else ""
    new_row = {
        "experiment_id": experiment_id,
        "operator": explicit_op or detect_operator_tag(None),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "status": status,
        "model_scale": model_scale,
        "hw_arch": hw_arch,
        "dataset_sha256": dataset_sha256[:12] if dataset_sha256 else "",
        "winner_model": winner_model,
        "notes": notes,
    }

    updated = False
    for idx, existing in enumerate(rows):
        if existing.get("experiment_id") == experiment_id:
            # Preserve prior operator and non-empty fields unless explicitly overridden
            merged = {
                k: (
                    (explicit_op or existing.get("operator") or new_row["operator"])
                    if k == "operator"
                    else (new_row[k] if new_row[k] else existing.get(k, ""))
                )
                for k in LEDGER_FIELDS
            }
            rows[idx] = merged
            updated = True
            break
    if not updated:
        rows.append(new_row)

    with ledger_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    logger.debug("Updated team ledger %s for %s (%s=%s)", ledger_path, experiment_id, stage, status)
    return ledger_path

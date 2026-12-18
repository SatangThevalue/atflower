"""
External API Dispatcher & Persistent Settings for ATFlower Inspection UI.

Sends structured YOLO flower inspection results (class IDs 1..10, counts, percentages,
Good/Bad totals, species summary, and ZW LRCP FHD manual-focus sharpness) to any
user-configured HTTP POST/PUT API endpoint using Python standard library `urllib.request`.
"""

from __future__ import annotations

import csv
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from atflower.config import ClassRegistry, normalize_class_slug
from atflower.logging_utils import get_logger
from atflower.ui.engine import InferenceOutput
from atflower.ui.visualizer import FocusMetrics

logger = get_logger(__name__)


class ApiSettings(BaseModel):
    api_url: str = ""
    http_method: Literal["POST", "PUT"] = "POST"
    auth_header_name: str = "Authorization"
    auth_header_value: str = ""
    timeout_sec: float = Field(default=10.0, ge=1.0, le=120.0)
    device_id: str = "rpi5-aihat2-station01"
    include_zero_classes: bool = False
    admin_pin: str = "0000"


@dataclass
class ApiDispatchResult:
    success: bool
    status_code: int | None
    elapsed_ms: float
    response_preview: str
    error: str | None
    api_url: str
    http_method: str


def load_api_settings(
    settings_path: Path | None,
    fallback_url: str = "",
    fallback_auth_value: str = "",
    fallback_device_id: str = "rpi5-aihat2-station01",
) -> ApiSettings:
    """Load persisted local API settings JSON if present, falling back cleanly to defaults."""
    base = ApiSettings(
        api_url=fallback_url.strip(),
        auth_header_value=fallback_auth_value.strip(),
        device_id=fallback_device_id.strip() or "rpi5-aihat2-station01",
    )
    if settings_path is None or not settings_path.exists():
        return base
    try:
        raw = json.loads(settings_path.read_text(encoding="utf-8"))
        loaded = ApiSettings.model_validate(raw)
        if not loaded.api_url and base.api_url:
            loaded.api_url = base.api_url
        if not loaded.auth_header_value and base.auth_header_value:
            loaded.auth_header_value = base.auth_header_value
        return loaded
    except Exception as exc:
        logger.warning("Could not load API settings from %s (%s); using defaults.", settings_path, exc)
        return base


def save_api_settings(settings: ApiSettings, settings_path: Path) -> Path:
    """Save API settings to a private local JSON file (chmod 600, never committed to Git)."""
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps(settings.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    try:
        os.chmod(settings_path, 0o600)
    except OSError:
        pass
    logger.info("Saved API settings -> %s (url=%s)", settings_path, settings.api_url or "<empty>")
    return settings_path


def _species_slug(class_name: str) -> str:
    slug = normalize_class_slug(class_name)
    for suffix in ("_good", "_bad"):
        if slug.endswith(suffix):
            return slug[: -len(suffix)]
    return slug


def build_inspection_payload(
    inference_out: InferenceOutput,
    registry: ClassRegistry,
    model_key: str,
    model_label: str,
    conf_used: float,
    focus_metrics: FocusMetrics | None,
    settings: ApiSettings,
    note: str = "",
) -> dict[str, Any]:
    """Build clean JSON payload with YOLO active flower classes (ID 1..10), counts & percentages."""
    total = inference_out.total_count
    classes_list: list[dict[str, Any]] = []
    species_agg: dict[str, dict[str, Any]] = {}

    for cid in registry.active_class_ids:
        cname = registry.id_to_name(cid)
        cnt = int(inference_out.per_class_counts.get(cname, 0))
        pct = round((100.0 * cnt / total), 2) if total > 0 else 0.0
        sp = _species_slug(cname)
        qual = "good" if registry.is_good_class(cid) else "bad"

        if sp not in species_agg:
            species_agg[sp] = {"species": sp, "good_count": 0, "bad_count": 0, "total_count": 0}
        if qual == "good":
            species_agg[sp]["good_count"] += cnt
        else:
            species_agg[sp]["bad_count"] += cnt
        species_agg[sp]["total_count"] += cnt

        if cnt > 0 or settings.include_zero_classes:
            classes_list.append(
                {
                    "class_id": cid,
                    "class_name": cname,
                    "species": sp,
                    "quality": qual,
                    "count": cnt,
                    "percentage": pct,
                }
            )

    species_summary: list[dict[str, Any]] = []
    for sp_row in species_agg.values():
        sp_tot = sp_row["total_count"]
        if sp_tot > 0 or settings.include_zero_classes:
            species_summary.append(
                {
                    **sp_row,
                    "good_pct": round(100.0 * sp_row["good_count"] / sp_tot, 2) if sp_tot > 0 else 0.0,
                    "bad_pct": round(100.0 * sp_row["bad_count"] / sp_tot, 2) if sp_tot > 0 else 0.0,
                }
            )

    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device_id": settings.device_id,
        "model_key": model_key,
        "model_label": model_label,
        "confidence_threshold": round(float(conf_used), 4),
        "focus_sharpness": (
            {"score": focus_metrics.score, "status": focus_metrics.status}
            if focus_metrics is not None
            else None
        ),
        "summary": {
            "total_count": total,
            "good_count": inference_out.good_count,
            "bad_count": inference_out.bad_count,
            "good_pct": inference_out.good_pct,
            "bad_pct": inference_out.bad_pct,
        },
        "classes": classes_list,
        "species_summary": species_summary,
    }
    if note.strip():
        payload["note"] = note.strip()
    return payload


def send_inspection_to_api(
    payload: dict[str, Any],
    settings: ApiSettings,
) -> ApiDispatchResult:
    """Dispatch inspection JSON payload to the configured external API URL via HTTP POST/PUT."""
    url = (settings.api_url or "").strip()
    if not url:
        return ApiDispatchResult(
            success=False,
            status_code=None,
            elapsed_ms=0.0,
            response_preview="",
            error="API URL ยังไม่ได้ตั้งค่า — กรุณากรอก API URL ในแท็บ Settings ก่อนกดส่ง",
            api_url="",
            http_method=settings.http_method,
        )
    if not (url.startswith("http://") or url.startswith("https://")):
        return ApiDispatchResult(
            success=False,
            status_code=None,
            elapsed_ms=0.0,
            response_preview="",
            error="API URL ต้องขึ้นต้นด้วย http:// หรือ https://",
            api_url=url,
            http_method=settings.http_method,
        )

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Accept": "application/json, text/plain, */*",
        "User-Agent": "ATFlower-Edge-Inspector/1.0",
    }
    if settings.auth_header_name.strip() and settings.auth_header_value.strip():
        headers[settings.auth_header_name.strip()] = settings.auth_header_value.strip()

    req = urllib.request.Request(
        url=url,
        data=body,
        headers=headers,
        method=settings.http_method,
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=float(settings.timeout_sec)) as resp:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            raw_resp = resp.read(2048).decode("utf-8", errors="replace")
            code = int(getattr(resp, "status", 200))
            return ApiDispatchResult(
                success=200 <= code < 300,
                status_code=code,
                elapsed_ms=elapsed_ms,
                response_preview=raw_resp[:500],
                error=None if 200 <= code < 300 else f"HTTP {code}",
                api_url=url,
                http_method=settings.http_method,
            )
    except urllib.error.HTTPError as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        err_body = ""
        try:
            err_body = exc.read(1024).decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        return ApiDispatchResult(
            success=False,
            status_code=int(exc.code),
            elapsed_ms=elapsed_ms,
            response_preview=err_body,
            error=f"HTTP {exc.code}: {exc.reason}",
            api_url=url,
            http_method=settings.http_method,
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return ApiDispatchResult(
            success=False,
            status_code=None,
            elapsed_ms=elapsed_ms,
            response_preview="",
            error=str(exc),
            api_url=url,
            http_method=settings.http_method,
        )


def append_dispatch_log(
    log_csv_path: Path,
    payload: dict[str, Any],
    result: ApiDispatchResult,
) -> Path:
    """Append lightweight dispatch record to UTF-8-SIG CSV (MicroSD-safe & Excel-Thai friendly)."""
    log_csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary = payload.get("summary", {})
    focus = payload.get("focus_sharpness") or {}
    row = {
        "timestamp_utc": payload.get("timestamp_utc", ""),
        "device_id": payload.get("device_id", ""),
        "model_key": payload.get("model_key", ""),
        "total_count": summary.get("total_count", 0),
        "good_count": summary.get("good_count", 0),
        "bad_count": summary.get("bad_count", 0),
        "good_pct": summary.get("good_pct", 0.0),
        "bad_pct": summary.get("bad_pct", 0.0),
        "focus_status": focus.get("status", ""),
        "focus_score": focus.get("score", ""),
        "api_url": result.api_url,
        "api_status": f"SENT ({result.status_code})" if result.success else f"FAILED ({result.error})",
        "elapsed_ms": result.elapsed_ms,
        "classes_json": json.dumps(payload.get("classes", []), ensure_ascii=False),
    }
    file_exists = log_csv_path.exists() and log_csv_path.stat().st_size > 0
    mode = "a" if file_exists else "w"
    encoding = "utf-8" if file_exists else "utf-8-sig"
    with log_csv_path.open(mode, newline="", encoding=encoding) as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return log_csv_path


def load_recent_dispatch_rows(log_csv_path: Path, limit: int = 25) -> list[dict[str, Any]]:
    """Read the most recent API dispatch log entries (newest first) for UI history tables."""
    if not log_csv_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with log_csv_path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(
                    {
                        "timestamp": row.get("timestamp_utc", ""),
                        "status": row.get("api_status", ""),
                        "total_count": row.get("total_count", "0"),
                        "good_count": row.get("good_count", "0"),
                        "bad_count": row.get("bad_count", "0"),
                        "model_key": row.get("model_key", ""),
                        "api_url": row.get("api_url", ""),
                    }
                )
    except Exception as exc:
        logger.warning("Failed reading dispatch log %s: %s", log_csv_path, exc)
        return []
    return list(reversed(rows[-max(1, int(limit)) :]))

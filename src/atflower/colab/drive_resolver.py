"""
3-Tier Shared Google Drive Folder ID Resolver for Google Colab (Owner & Gmail Teammates).

Supports passing either:
  - A full shared Google Drive URL: https://drive.google.com/drive/folders/<FOLDER_ID>?usp=sharing
  - Or a raw Folder ID string:      <FOLDER_ID>

Resolution tiers on Colab:
  1. Direct shortcut mount: /content/drive/MyDrive/.shortcut-targets-by-id/<FOLDER_ID>
  2. Owner path reconstruction via Google Drive API v3 (`parents` traversal -> /content/drive/MyDrive/...)
  3. Gmail Teammate auto-shortcut creation via `google.colab.auth` + Drive API v3
     (creates a Drive Shortcut in teammate's MyDrive so `drive.mount` exposes the folder cleanly!)
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from atflower.config import ColabDriveConfig, load_colab_drive_config
from atflower.logging_utils import get_logger

logger = get_logger(__name__)

_FOLDER_URL_PATTERNS = [
    re.compile(r"/folders/([a-zA-Z0-9_-]{10,})"),
    re.compile(r"[?&]id=([a-zA-Z0-9_-]{10,})"),
]
_RAW_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{10,}$")


@dataclass(frozen=True)
class DriveWorkspacePaths:
    """Resolved canonical paths inside the shared Google Drive workspace."""

    root: Path
    raw_processed: Path
    prepared_dataset: Path
    runs: Path
    exports: Path
    reports: Path
    hailo_wheels: Path

    def experiment_runs_dir(self, experiment_id: str) -> Path:
        return self.runs / experiment_id

    def experiment_exports_dir(self, experiment_id: str) -> Path:
        return self.exports / experiment_id

    def experiment_reports_dir(self, experiment_id: str) -> Path:
        return self.reports / experiment_id


def extract_folder_id(url_or_id: str) -> str:
    """Extract a Google Drive Folder ID from a shared URL or raw folder ID string."""
    value = (url_or_id or "").strip()
    if not value or "YOUR_FOLDER_ID" in value:
        raise ValueError(
            "กรุณาวางลิงก์ Shared Google Drive หรือ Folder ID จริงในช่อง DRIVE_FOLDER_URL_OR_ID "
            "(เช่น https://drive.google.com/drive/folders/1AbC...xyz?usp=sharing)"
        )

    for pattern in _FOLDER_URL_PATTERNS:
        match = pattern.search(value)
        if match:
            return match.group(1)

    if _RAW_ID_PATTERN.match(value):
        return value

    raise ValueError(
        f"Could not extract a valid Google Drive Folder ID from: '{url_or_id}'. "
        "Expected a URL like 'https://drive.google.com/drive/folders/<FOLDER_ID>?usp=sharing' "
        "or a raw Folder ID."
    )


def init_drive_workspace_layout(
    drive_root: str | Path,
    drive_config: ColabDriveConfig | None = None,
    create_dirs: bool = True,
) -> DriveWorkspacePaths:
    """Build (and optionally create) the standard ATFlower subfolder layout under `drive_root`."""
    cfg = (drive_config or ColabDriveConfig()).drive.folders
    root = Path(drive_root)
    paths = DriveWorkspacePaths(
        root=root,
        raw_processed=root / cfg.raw_processed,
        prepared_dataset=root / cfg.prepared_dataset,
        runs=root / cfg.runs,
        exports=root / cfg.exports,
        reports=root / cfg.reports,
        hailo_wheels=root / cfg.hailo_wheels,
    )
    if create_dirs:
        for p in (
            paths.root,
            paths.raw_processed,
            paths.prepared_dataset,
            paths.runs,
            paths.exports,
            paths.reports,
            paths.hailo_wheels,
        ):
            try:
                p.mkdir(parents=True, exist_ok=True)
            except PermissionError:
                # Teammate with Viewer-only permission can still read existing folders
                pass
    return paths


def _shortcut_mount_path(mount_point: Path, folder_id: str) -> Path:
    return mount_point / "MyDrive" / ".shortcut-targets-by-id" / folder_id


def _is_colab_runtime() -> bool:
    try:
        import google.colab  # type: ignore # noqa: F401

        return True
    except ImportError:
        return False


def _mount_colab_drive(mount_point: Path, force_remount: bool = False) -> None:
    from google.colab import drive  # type: ignore

    drive.mount(str(mount_point), force_remount=force_remount)


def _build_drive_v3_service() -> Any:
    from google.colab import auth  # type: ignore
    from googleapiclient.discovery import build  # type: ignore

    auth.authenticate_user()
    return build("drive", "v3")


def _resolve_owner_path_via_api(service: Any, folder_id: str, mount_point: Path) -> Path | None:
    """
    If the signed-in user OWNS the folder (or it lives inside their MyDrive / Shared Drive),
    walk the `parents` chain to reconstruct `/content/drive/MyDrive/<relative/path>`.
    """
    segments: list[str] = []
    current_id = folder_id
    visited: set[str] = set()

    for _ in range(32):
        if current_id in visited:
            break
        visited.add(current_id)
        meta = (
            service.files()
            .get(
                fileId=current_id,
                fields="id,name,parents,mimeType,driveId",
                supportsAllDrives=True,
            )
            .execute()
        )
        parents = meta.get("parents") or []
        if not parents:
            # Reached MyDrive root (whose name is typically "My Drive")
            if meta.get("driveId"):
                # Inside a Workspace Shared Drive
                sd_root = mount_point / "Shareddrives" / meta["name"]
                candidate = sd_root.joinpath(*reversed(segments))
                return candidate if candidate.exists() else None
            break
        segments.append(meta["name"])
        current_id = parents[0]

    if segments:
        candidate = (mount_point / "MyDrive").joinpath(*reversed(segments))
        if candidate.exists():
            return candidate
    return None


def _ensure_drive_shortcut(service: Any, folder_id: str, shortcut_name: str) -> str:
    """Find an existing MyDrive shortcut targeting `folder_id` or create one."""
    query = (
        "mimeType = 'application/vnd.google-apps.shortcut' "
        f"and shortcutDetails.targetId = '{folder_id}' "
        "and trashed = false"
    )
    res = (
        service.files()
        .list(q=query, fields="files(id,name)", supportsAllDrives=True, includeItemsFromAllDrives=True)
        .execute()
    )
    existing = res.get("files") or []
    if existing:
        return existing[0]["id"]

    body = {
        "name": shortcut_name,
        "mimeType": "application/vnd.google-apps.shortcut",
        "shortcutDetails": {"targetId": folder_id},
    }
    created = service.files().create(body=body, fields="id", supportsAllDrives=True).execute()
    return created["id"]


def resolve_shared_drive_root(
    url_or_id: str | None = None,
    mount_point: str | Path | None = None,
    shortcut_name: str | None = None,
    auto_create_shortcut: bool = True,
    drive_config_path: str | Path | None = None,
    wait_seconds: int = 15,
) -> DriveWorkspacePaths:
    """
    Resolve a Gmail-shared Google Drive Folder ID/URL into a mounted POSIX workspace.
    Falls back to `configs/colab_drive.yaml` -> `drive.default_folder_url` if `url_or_id` is blank.

    Also works smoothly in Local mode if `url_or_id` is already an existing local directory path.
    """
    cfg = load_colab_drive_config(drive_config_path) if drive_config_path else ColabDriveConfig()
    effective_url_or_id = (url_or_id or "").strip() or cfg.drive.default_folder_url
    effective_mount = Path(mount_point or cfg.drive.mount_point)
    effective_shortcut = shortcut_name or cfg.drive.shortcut_name

    # Local path passthrough (for local PC testing or pre-mounted custom path)
    local_candidate = Path(effective_url_or_id).expanduser()
    if local_candidate.exists() and local_candidate.is_dir():
        logger.info("Using local directory as workspace root: %s", local_candidate)
        return init_drive_workspace_layout(local_candidate, cfg, create_dirs=True)

    folder_id = extract_folder_id(effective_url_or_id)
    logger.debug("Extracted Google Drive Folder ID: %s (mount_point=%s)", folder_id, effective_mount)

    # Tier 1A: Check already-mounted shortcut target path (works in Colab & unit tests)
    shortcut_path = _shortcut_mount_path(effective_mount, folder_id)
    if shortcut_path.exists():
        logger.info("Resolved Drive workspace via mounted shortcut target: %s", shortcut_path)
        return init_drive_workspace_layout(shortcut_path, cfg, create_dirs=True)

    if not _is_colab_runtime():
        raise FileNotFoundError(
            f"Folder ID '{folder_id}' was not found at '{shortcut_path}' and current environment "
            "is not Google Colab. On a local PC, pass a local directory path instead."
        )

    # Mount Drive if not yet mounted
    if not (effective_mount / "MyDrive").exists():
        _mount_colab_drive(effective_mount, force_remount=False)
        if shortcut_path.exists():
            return init_drive_workspace_layout(shortcut_path, cfg, create_dirs=True)

    # Tier 1B + Tier 2: Authenticate via Gmail account & resolve Owner path OR create Shortcut
    service = _build_drive_v3_service()
    try:
        meta = (
            service.files()
            .get(fileId=folder_id, fields="id,name,mimeType", supportsAllDrives=True)
            .execute()
        )
    except Exception as exc:
        raise PermissionError(
            f"Cannot access Google Drive Folder ID '{folder_id}' with the current Gmail account. "
            "Please ask the folder owner to share this folder with your Gmail address "
            "(Editor permission to train/export, or Viewer permission for Gradio UI)."
        ) from exc

    if meta.get("mimeType") != "application/vnd.google-apps.folder":
        raise ValueError(
            f"Drive ID '{folder_id}' points to '{meta.get('name')}' "
            f"(mimeType={meta.get('mimeType')}), not a folder."
        )

    # Check if current user is the Owner (folder sits directly in their MyDrive/Shareddrives)
    owner_path = _resolve_owner_path_via_api(service, folder_id, effective_mount)
    if owner_path is not None:
        logger.info("Resolved Drive workspace as folder owner: %s", owner_path)
        return init_drive_workspace_layout(owner_path, cfg, create_dirs=True)

    # Teammate via Gmail "Shared with me": create a Drive shortcut in MyDrive & refresh mount
    if not auto_create_shortcut:
        raise FileNotFoundError(
            f"Shared folder '{meta.get('name')}' ({folder_id}) is not yet added as a shortcut in "
            "your MyDrive. Open the shared URL in Google Drive, click 'Add shortcut to Drive' -> "
            "'My Drive', or set auto_create_shortcut=True."
        )

    logger.info("Creating Drive shortcut '%s' for shared Folder ID %s...", effective_shortcut, folder_id)
    shortcut_id = _ensure_drive_shortcut(service, folder_id, effective_shortcut)
    logger.debug("Shortcut ready (id=%s); remounting %s", shortcut_id, effective_mount)
    _mount_colab_drive(effective_mount, force_remount=True)

    deadline = time.time() + max(1, wait_seconds)
    while time.time() < deadline:
        if shortcut_path.exists():
            return init_drive_workspace_layout(shortcut_path, cfg, create_dirs=True)
        # Also check shortcut by name inside MyDrive
        named_shortcut = effective_mount / "MyDrive" / effective_shortcut
        if named_shortcut.exists():
            return init_drive_workspace_layout(named_shortcut, cfg, create_dirs=True)
        time.sleep(1.0)

    raise TimeoutError(
        f"Created Drive shortcut '{effective_shortcut}' for Folder ID '{folder_id}', "
        "but Google Drive FUSE mount has not refreshed yet. Wait 10 seconds and re-run this cell."
    )

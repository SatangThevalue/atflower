"""Google Colab & Shared Google Drive integration utilities."""

from atflower.colab.drive_resolver import (
    DriveWorkspacePaths,
    extract_folder_id,
    init_drive_workspace_layout,
    resolve_shared_drive_root,
)

__all__ = [
    "DriveWorkspacePaths",
    "extract_folder_id",
    "init_drive_workspace_layout",
    "resolve_shared_drive_root",
]

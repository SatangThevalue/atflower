"""Tests for Shared Google Drive Folder ID extraction & workspace resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from atflower.colab.drive_resolver import (
    extract_folder_id,
    init_drive_workspace_layout,
    resolve_shared_drive_root,
)


@pytest.mark.parametrize(
    "raw_input,expected",
    [
        ("https://drive.google.com/drive/u/0/folders/1LxrgSMJw82J2oMK3GpkX1j2kxwKOn0I0", "1LxrgSMJw82J2oMK3GpkX1j2kxwKOn0I0"),
        ("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWx?usp=sharing", "1AbCdEfGhIjKlMnOpQrStUvWx"),
        ("https://drive.google.com/drive/u/1/folders/1AbCdEfGhIjKlMnOpQrStUvWx", "1AbCdEfGhIjKlMnOpQrStUvWx"),
        ("https://drive.google.com/open?id=1AbCdEfGhIjKlMnOpQrStUvWx", "1AbCdEfGhIjKlMnOpQrStUvWx"),
        ("1AbCdEfGhIjKlMnOpQrStUvWx", "1AbCdEfGhIjKlMnOpQrStUvWx"),
    ],
)
def test_extract_folder_id_variants(raw_input: str, expected: str) -> None:
    assert extract_folder_id(raw_input) == expected


def test_extract_folder_id_invalid() -> None:
    with pytest.raises(ValueError):
        extract_folder_id("")
    with pytest.raises(ValueError):
        extract_folder_id("not a valid url or id!")


def test_resolve_via_shortcut_target_mount(tmp_path: Path) -> None:
    folder_id = "1TeamSharedFolderIdXYZ123"
    fake_mount = tmp_path / "drive"
    shortcut_target = fake_mount / "MyDrive" / ".shortcut-targets-by-id" / folder_id
    shortcut_target.mkdir(parents=True)

    paths = resolve_shared_drive_root(
        url_or_id=f"https://drive.google.com/drive/folders/{folder_id}?usp=sharing",
        mount_point=fake_mount,
    )
    assert paths.root == shortcut_target
    assert paths.raw_processed.is_dir()
    assert paths.prepared_dataset.is_dir()
    assert paths.runs.is_dir()
    assert paths.exports.is_dir()
    assert paths.reports.is_dir()
    assert paths.hailo_wheels.is_dir()


def test_init_local_workspace_layout(tmp_path: Path) -> None:
    paths = init_drive_workspace_layout(tmp_path / "local_ws", create_dirs=True)
    assert paths.experiment_runs_dir("exp1") == tmp_path / "local_ws" / "03_runs" / "exp1"
    assert paths.experiment_exports_dir("exp1") == tmp_path / "local_ws" / "04_exports" / "exp1"

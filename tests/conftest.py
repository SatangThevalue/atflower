"""Shared pytest fixtures including a synthetic multi-folder Label Studio export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
AUTHORITATIVE_CLASSES_TEXT = (REPO_ROOT / "configs" / "classes.txt").read_text(encoding="utf-8")

# Real Label Studio alphabetical export order (as found in `data/processed/2_..10_/classes.txt`)
LABEL_STUDIO_RAW_CLASSES_TEXT = "\n".join(
    [
        "10: pansy_bad",
        "1: marigold_good",
        "2: marigold_bad",
        "3: dianthus_good",
        "4: dianthus_bad",
        "5: beautiful_dianthus_good",
        "6: beautiful_dianthus_bad",
        "7: persian_violet_good",
        "8: persian_violet_bad",
        "9: pansy_good",
    ]
) + "\n"


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def master_classes_file(tmp_path: Path) -> Path:
    p = tmp_path / "classes.txt"
    p.write_text(AUTHORITATIVE_CLASSES_TEXT, encoding="utf-8")
    return p


@pytest.fixture
def synthetic_label_studio_root(tmp_path: Path) -> Path:
    """
    Create a realistic multi-folder Label Studio dataset replicating the real `data/processed/` traps:
      - `1_ marigold_good`: single-line classes.txt (`0: marigold_good`) + 1 empty label
      - `4_ dianthus_bad`: exact duplicate MD5 image pair with DIFFERENT box counts (1 vs 3 boxes)
      - `7_ persian_violet_good`: CRLF classes.txt + 1 micro-click box (0.002 x 0.002)
      - `10_ pansy_bad`: 10-line classes.txt where ID 0 = `10: pansy_bad` (ID 0 collision test!)
    """
    raw_root = tmp_path / "processed"
    rng = np.random.default_rng(1234)

    def _save_img(path: Path, seed_offset: int, size: tuple[int, int] = (320, 240)) -> bytes:
        arr = np.full((size[1], size[0], 3), (seed_offset * 17) % 255, dtype=np.uint8)
        arr[10:40, 10:40] = rng.integers(0, 255, size=(30, 30, 3), dtype=np.uint8)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(path, format="JPEG", quality=90)
        return path.read_bytes()

    # Folder 1: 1_ marigold_good (local ID 0 -> Master ID 0: `1: marigold_good`)
    f1 = raw_root / "1_ marigold_good"
    (f1 / "images").mkdir(parents=True)
    (f1 / "labels").mkdir(parents=True)
    (f1 / "classes.txt").write_text("0: marigold_good\n", encoding="utf-8")
    for i in range(6):
        _save_img(f1 / "images" / f"mg_{i}.jpg", i + 1)
        if i == 0:
            (f1 / "labels" / f"mg_{i}.txt").write_text("", encoding="utf-8")  # Empty background
        else:
            (f1 / "labels" / f"mg_{i}.txt").write_text(
                "0 0.50 0.50 0.20 0.20\n0 0.25 0.30 0.15 0.15\n", encoding="utf-8"
            )

    # Folder 4: 4_ dianthus_bad (Label Studio local ID 4 -> Master ID 3; contains 1 MD5 duplicate pair)
    f4 = raw_root / "4_ dianthus_bad"
    (f4 / "images").mkdir(parents=True)
    (f4 / "labels").mkdir(parents=True)
    (f4 / "classes.txt").write_text(LABEL_STUDIO_RAW_CLASSES_TEXT, encoding="utf-8")
    dup_bytes = _save_img(f4 / "images" / "dup_a.jpg", 41)
    (f4 / "labels" / "dup_a.txt").write_text("4 0.50 0.50 0.20 0.20\n", encoding="utf-8")  # 1 box
    (f4 / "images" / "dup_b.jpg").write_bytes(dup_bytes)  # Exact same MD5!
    (f4 / "labels" / "dup_b.txt").write_text(
        "4 0.50 0.50 0.20 0.20\n4 0.20 0.20 0.15 0.15\n4 0.80 0.80 0.12 0.12\n",
        encoding="utf-8",
    )  # 3 boxes -> keep_most_boxes MUST keep dup_b!
    for i in range(4):
        _save_img(f4 / "images" / f"db_{i}.jpg", 50 + i)
        (f4 / "labels" / f"db_{i}.txt").write_text("4 0.45 0.45 0.18 0.18\n", encoding="utf-8")

    # Folder 7: 7_ persian_violet_good (Windows CRLF, local ID 7 -> Master ID 6 + 1 micro-box)
    f7 = raw_root / "7_ persian_violet_good"
    (f7 / "images").mkdir(parents=True)
    (f7 / "labels").mkdir(parents=True)
    (f7 / "classes.txt").write_bytes(LABEL_STUDIO_RAW_CLASSES_TEXT.replace("\n", "\r\n").encode("utf-8"))
    for i in range(5):
        _save_img(f7 / "images" / f"pv_{i}.jpg", 70 + i)
        extra_micro = "7 0.10 0.10 0.002 0.002\n" if i == 0 else ""
        (f7 / "labels" / f"pv_{i}.txt").write_text(
            f"7 0.50 0.50 0.22 0.22\n{extra_micro}", encoding="utf-8"
        )

    # Folder 10: 10_ pansy_bad (Label Studio local ID 0 -> MUST remap to Master ID 9!)
    f10 = raw_root / "10_ pansy_bad"
    (f10 / "images").mkdir(parents=True)
    (f10 / "labels").mkdir(parents=True)
    (f10 / "classes.txt").write_text(LABEL_STUDIO_RAW_CLASSES_TEXT, encoding="utf-8")
    for i in range(5):
        _save_img(f10 / "images" / f"pb_{i}.jpg", 100 + i)
        (f10 / "labels" / f"pb_{i}.txt").write_text("0 0.60 0.40 0.20 0.25\n", encoding="utf-8")

    return raw_root

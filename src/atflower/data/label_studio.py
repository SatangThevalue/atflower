"""
Multi-folder Label Studio (`YOLO with Images`) parser with strict `configs/classes.txt` remapping.

Handles both:
  1. A single Label Studio export directory containing `images/`, `labels/`, `classes.txt`.
  2. A multi-folder root directory (like `data/processed/`) containing multiple unpacked
     Label Studio export subdirectories (e.g., `1_ marigold_good` .. `10_ pansy_bad`).

Crucially, every local class ID inside each folder's `labels/*.txt` is mapped via THAT folder's
own `classes.txt` into the authoritative Master Class IDs (0..9) from `configs/classes.txt`.
"""

from __future__ import annotations

import hashlib
import io
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from atflower.config import ClassRegistry
from atflower.logging_utils import get_logger

logger = get_logger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class BBoxAnnotation:
    class_id: int
    xc: float
    yc: float
    w: float
    h: float

    def to_yolo_line(self) -> str:
        return f"{self.class_id} {self.xc:.6f} {self.yc:.6f} {self.w:.6f} {self.h:.6f}"


@dataclass
class SampleRecord:
    source_folder: str
    image_path: Path
    label_path: Path | None
    md5: str
    width: int
    height: int
    boxes: list[BBoxAnnotation] = field(default_factory=list)
    dropped_micro_boxes: int = 0
    dropped_invalid_boxes: int = 0

    @property
    def box_count(self) -> int:
        return len(self.boxes)

    @property
    def primary_class_id(self) -> int:
        """Most frequent class ID in the image, or -1 if empty background image."""
        if not self.boxes:
            return -1
        counts = Counter(b.class_id for b in self.boxes)
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    @property
    def unique_output_stem(self) -> str:
        safe_folder = re.sub(r"[^a-zA-Z0-9]+", "_", self.source_folder).strip("_").lower()
        safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", self.image_path.stem).strip("_")
        return f"{safe_folder}__{safe_stem}"


@dataclass
class IngestionStats:
    source_folders: list[str]
    total_images_scanned: int
    corrupt_images: list[dict[str, str]]
    missing_label_files: list[str]
    orphan_label_files: list[str]
    remapped_class_events: dict[str, list[dict[str, Any]]]
    micro_boxes_filtered: list[dict[str, Any]]
    invalid_boxes_filtered: list[dict[str, Any]]


def discover_label_studio_folders(input_dir: Path) -> list[Path]:
    """Return sorted list of Label Studio export directories (each containing `images/`)."""
    root = input_dir.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset input directory not found: {root}")

    if (root / "images").is_dir():
        return [root]

    candidates = [
        d for d in root.iterdir() if d.is_dir() and (d / "images").is_dir()
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No Label Studio 'YOLO with Images' folders (containing an 'images/' subdir) "
            f"found under {root}"
        )

    def _natural_sort_key(p: Path) -> tuple[int, str]:
        m = re.match(r"^\s*(\d+)", p.name)
        return (int(m.group(1)) if m else 999999, p.name.lower())

    return sorted(candidates, key=_natural_sort_key)


def _read_local_classes(folder: Path) -> list[str]:
    classes_path = folder / "classes.txt"
    if not classes_path.exists():
        raise FileNotFoundError(
            f"Missing 'classes.txt' in Label Studio export folder: {folder}. "
            "Every Label Studio export folder must include classes.txt for safe class remapping."
        )
    return [
        line.strip()
        for line in classes_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def _build_local_to_master_map(
    folder: Path,
    local_classes: list[str],
    registry: ClassRegistry,
) -> tuple[dict[int, int], list[dict[str, Any]]]:
    """Build strict mapping `{local_id: master_id}` and record any ID remapping."""
    mapping: dict[int, int] = {}
    remap_events: list[dict[str, Any]] = []
    for local_id, local_name in enumerate(local_classes):
        master_id = registry.resolve_label(local_name)
        mapping[local_id] = master_id
        if local_id != master_id:
            remap_events.append(
                {
                    "local_id": local_id,
                    "local_name": local_name,
                    "master_id": master_id,
                    "master_name": registry.id_to_name(master_id),
                }
            )
    return mapping, remap_events


def _inspect_single_sample(
    folder_name: str,
    img_path: Path,
    lbl_path: Path | None,
    local_to_master: dict[int, int],
    num_local_classes: int,
    min_bbox_norm_size: float,
) -> tuple[SampleRecord | None, dict[str, str] | None, list[dict[str, Any]], list[dict[str, Any]]]:
    """Read image bytes ONCE (half Drive I/O), compute MD5 + EXIF dims in memory, parse labels."""
    try:
        raw_bytes = img_path.read_bytes()
        md5 = hashlib.md5(raw_bytes).hexdigest()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            width, height = im.size
            orientation = im.getexif().get(274, 1)
            if orientation in (5, 6, 7, 8):
                width, height = height, width
    except Exception as exc:
        return None, {"file": f"{folder_name}/{img_path.name}", "error": str(exc)}, [], []

    boxes: list[BBoxAnnotation] = []
    micro_filtered: list[dict[str, Any]] = []
    invalid_filtered: list[dict[str, Any]] = []

    if lbl_path is not None and lbl_path.exists():
        text = lbl_path.read_text(encoding="utf-8-sig").strip()
        if text:
            for line_no, raw_line in enumerate(text.splitlines(), start=1):
                parts = raw_line.strip().split()
                if len(parts) < 5:
                    invalid_filtered.append(
                        {
                            "file": f"{folder_name}/labels/{lbl_path.name}",
                            "line": line_no,
                            "reason": "fewer_than_5_tokens",
                            "raw": raw_line.strip(),
                        }
                    )
                    continue
                try:
                    local_cid = int(float(parts[0]))
                    xc, yc, w, h = (
                        float(parts[1]),
                        float(parts[2]),
                        float(parts[3]),
                        float(parts[4]),
                    )
                except ValueError:
                    invalid_filtered.append(
                        {
                            "file": f"{folder_name}/labels/{lbl_path.name}",
                            "line": line_no,
                            "reason": "non_numeric_values",
                            "raw": raw_line.strip(),
                        }
                    )
                    continue

                if local_cid not in local_to_master:
                    raise ValueError(
                        f"Class ID {local_cid} at {folder_name}/labels/{lbl_path.name}:{line_no} "
                        f"is out of range for local classes.txt ({num_local_classes} classes)."
                    )

                xc = min(max(xc, 0.0), 1.0)
                yc = min(max(yc, 0.0), 1.0)
                w = min(w, 1.0)
                h = min(h, 1.0)

                if w <= 0.0 or h <= 0.0:
                    invalid_filtered.append(
                        {
                            "file": f"{folder_name}/labels/{lbl_path.name}",
                            "line": line_no,
                            "reason": "non_positive_dimension",
                            "w": w,
                            "h": h,
                        }
                    )
                    continue

                if min_bbox_norm_size > 0 and (w < min_bbox_norm_size or h < min_bbox_norm_size):
                    micro_filtered.append(
                        {
                            "file": f"{folder_name}/labels/{lbl_path.name}",
                            "line": line_no,
                            "w": round(w, 6),
                            "h": round(h, 6),
                        }
                    )
                    continue

                boxes.append(BBoxAnnotation(class_id=local_to_master[local_cid], xc=xc, yc=yc, w=w, h=h))

    rec = SampleRecord(
        source_folder=folder_name,
        image_path=img_path,
        label_path=lbl_path,
        md5=md5,
        width=width,
        height=height,
        boxes=boxes,
        dropped_micro_boxes=len(micro_filtered),
        dropped_invalid_boxes=len(invalid_filtered),
    )
    return rec, None, micro_filtered, invalid_filtered


def ingest_label_studio_exports(
    input_dir: Path,
    registry: ClassRegistry,
    min_bbox_norm_size: float = 0.01,
    io_workers: int = 8,
) -> tuple[list[SampleRecord], IngestionStats]:
    """Scan all Label Studio folders in parallel, strictly remap class IDs, and validate boxes."""
    folders = discover_label_studio_folders(input_dir)
    logger.info(
        "Discovered %d Label Studio folder(s) under %s (io_workers=%d)",
        len(folders),
        input_dir,
        io_workers,
    )
    records: list[SampleRecord] = []
    corrupt_images: list[dict[str, str]] = []
    missing_label_files: list[str] = []
    orphan_label_files: list[str] = []
    remapped_events: dict[str, list[dict[str, Any]]] = {}
    micro_boxes_filtered: list[dict[str, Any]] = []
    invalid_boxes_filtered: list[dict[str, Any]] = []
    total_scanned = 0

    max_workers = max(1, int(io_workers))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for f_idx, folder in enumerate(folders, start=1):
            local_classes = _read_local_classes(folder)
            local_to_master, folder_remaps = _build_local_to_master_map(
                folder, local_classes, registry
            )
            if folder_remaps:
                remapped_events[folder.name] = folder_remaps
                logger.info("Class remap applied for '%s': %s", folder.name, folder_remaps)
            else:
                logger.debug("Folder '%s' class IDs match authoritative classes.txt directly", folder.name)

            images_dir = folder / "images"
            labels_dir = folder / "labels"

            image_files = sorted(
                [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
                key=lambda p: p.name,
            )
            label_files = (
                sorted([p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"])
                if labels_dir.is_dir()
                else []
            )

            image_by_stem = {p.stem: p for p in image_files}
            label_by_stem = {p.stem: p for p in label_files}

            for orphan in sorted(set(label_by_stem) - set(image_by_stem)):
                orphan_label_files.append(f"{folder.name}/labels/{orphan}.txt")

            for img_path in image_files:
                if img_path.stem not in label_by_stem:
                    missing_label_files.append(f"{folder.name}/images/{img_path.name}")

            total_scanned += len(image_files)
            futures = [
                pool.submit(
                    _inspect_single_sample,
                    folder.name,
                    img_path,
                    label_by_stem.get(img_path.stem),
                    local_to_master,
                    len(local_classes),
                    min_bbox_norm_size,
                )
                for img_path in image_files
            ]
            for fut in futures:
                rec, corrupt, micro_list, inv_list = fut.result()
                if corrupt is not None:
                    corrupt_images.append(corrupt)
                if rec is not None:
                    records.append(rec)
                micro_boxes_filtered.extend(micro_list)
                invalid_boxes_filtered.extend(inv_list)

            logger.info(
                "[Ingest %d/%d] '%s': scanned %d image(s)",
                f_idx,
                len(folders),
                folder.name,
                len(image_files),
            )

    records.sort(key=lambda r: (r.source_folder, r.image_path.name))
    stats = IngestionStats(
        source_folders=[f.name for f in folders],
        total_images_scanned=total_scanned,
        corrupt_images=corrupt_images,
        missing_label_files=missing_label_files,
        orphan_label_files=orphan_label_files,
        remapped_class_events=remapped_events,
        micro_boxes_filtered=micro_boxes_filtered,
        invalid_boxes_filtered=invalid_boxes_filtered,
    )
    return records, stats

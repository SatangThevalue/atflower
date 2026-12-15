"""
Train-Only Offline Class-Balanced Augmenter (Layer 2 — Exact D4 Symmetries + Quality-Safe Lighting).

Rules enforced:
  - Runs STRICTLY on the `train` split AFTER train/val/test splitting (Zero Data Leakage!).
  - Uses exact D4 dihedral symmetries (90/180/270 deg rotations + H/V flips) so YOLO bounding
    boxes remain 100% tight with ZERO rotation padding distortion.
  - Uses ONLY quality-safe photometric transforms (Brightness/Contrast/Soft Shadow/Mild Noise)
    and NEVER shifts Hue, preserving fresh (`*_good`) vs bruised/wilted (`*_bad`) color cues.
  - Generates `augment_preview_grid.png` (3x4 visual QA contact sheet) so teammates can verify
    boxes visually on Colab before training.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from atflower.config import ClassRegistry, OfflineAugmentConfig
from atflower.data.label_studio import BBoxAnnotation, SampleRecord
from atflower.logging_utils import get_logger

logger = get_logger(__name__)

# All 7 non-identity D4 dihedral group operations
D4_OPS = (
    "rot90_cw",
    "rot180",
    "rot270_cw",
    "hflip",
    "vflip",
    "hflip_rot90_cw",
    "vflip_rot90_cw",
)


@dataclass(frozen=True)
class AugmentedSampleEntry:
    stem: str
    filename: str
    source_stem: str
    primary_class_id: int
    d4_op: str
    lighting_op: str
    boxes: list[BBoxAnnotation]


@dataclass
class OfflineAugmentResult:
    added_entries: list[AugmentedSampleEntry]
    train_class_counts_before: dict[int, int]
    train_class_counts_after: dict[int, int]
    preview_grid_path: Path | None

    def summary_dict(self, registry: ClassRegistry) -> dict[str, Any]:
        return {
            "total_augmented_added": len(self.added_entries),
            "preview_grid_path": str(self.preview_grid_path) if self.preview_grid_path else None,
            "per_class_before": {
                registry.id_to_name(cid): int(self.train_class_counts_before.get(cid, 0))
                for cid in range(registry.num_classes)
            },
            "per_class_after": {
                registry.id_to_name(cid): int(self.train_class_counts_after.get(cid, 0))
                for cid in range(registry.num_classes)
            },
        }


def transform_image_and_boxes_d4(
    image: Image.Image,
    boxes: list[BBoxAnnotation],
    op: str,
) -> tuple[Image.Image, list[BBoxAnnotation]]:
    """
    Apply an exact D4 symmetry to both PIL image and normalized YOLO bounding boxes.

    Note: PIL's `ROTATE_90` is counter-clockwise, so 90° clockwise is `ROTATE_270`.
    """
    if op == "identity":
        return image.copy(), list(boxes)

    if op == "rot90_cw":
        out_img = image.transpose(Image.Transpose.ROTATE_270)
        out_boxes = [
            BBoxAnnotation(b.class_id, 1.0 - b.yc, b.xc, b.h, b.w) for b in boxes
        ]
    elif op == "rot180":
        out_img = image.transpose(Image.Transpose.ROTATE_180)
        out_boxes = [
            BBoxAnnotation(b.class_id, 1.0 - b.xc, 1.0 - b.yc, b.w, b.h) for b in boxes
        ]
    elif op == "rot270_cw":
        out_img = image.transpose(Image.Transpose.ROTATE_90)
        out_boxes = [
            BBoxAnnotation(b.class_id, b.yc, 1.0 - b.xc, b.h, b.w) for b in boxes
        ]
    elif op == "hflip":
        out_img = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        out_boxes = [
            BBoxAnnotation(b.class_id, 1.0 - b.xc, b.yc, b.w, b.h) for b in boxes
        ]
    elif op == "vflip":
        out_img = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        out_boxes = [
            BBoxAnnotation(b.class_id, b.xc, 1.0 - b.yc, b.w, b.h) for b in boxes
        ]
    elif op == "hflip_rot90_cw":
        # H-flip then 90° CW: (xc, yc) -> (1-xc, yc) -> (1-yc, 1-xc)
        out_img = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).transpose(
            Image.Transpose.ROTATE_270
        )
        out_boxes = [
            BBoxAnnotation(b.class_id, 1.0 - b.yc, 1.0 - b.xc, b.h, b.w) for b in boxes
        ]
    elif op == "vflip_rot90_cw":
        # V-flip then 90° CW: (xc, yc) -> (xc, 1-yc) -> (yc, xc)
        out_img = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM).transpose(
            Image.Transpose.ROTATE_270
        )
        out_boxes = [
            BBoxAnnotation(b.class_id, b.yc, b.xc, b.h, b.w) for b in boxes
        ]
    else:
        raise ValueError(f"Unsupported D4 transform op: '{op}'")

    return out_img, out_boxes


def apply_quality_safe_lighting(
    image: Image.Image,
    rng: random.Random,
    np_rng: np.random.Generator,
    cfg: OfflineAugmentConfig,
) -> tuple[Image.Image, str]:
    """
    Apply subtle, hue-preserving lighting perturbation simulating real RPi camera conditions
    (indoor/sunlight brightness, gentle shadow gradient, subtle sensor noise).
    """
    if not cfg.enable_safe_lighting:
        return image, "none"

    mode = rng.choice(["bc", "bc_shadow", "bc_noise", "none"])
    if mode == "none":
        return image, "none"

    out = image
    b_factor = 1.0 + rng.uniform(-cfg.brightness_delta, cfg.brightness_delta)
    c_factor = 1.0 + rng.uniform(-cfg.contrast_delta, cfg.contrast_delta)
    out = ImageEnhance.Brightness(out).enhance(b_factor)
    out = ImageEnhance.Contrast(out).enhance(c_factor)

    if mode == "bc_shadow":
        arr = np.asarray(out, dtype=np.float32)
        h, w = arr.shape[:2]
        strength = rng.uniform(0.84, 0.94)
        if rng.random() < 0.5:
            grad = np.linspace(strength, 1.0, w, dtype=np.float32)[None, :, None]
        else:
            grad = np.linspace(1.0, strength, h, dtype=np.float32)[:, None, None]
        arr = np.clip(arr * grad, 0.0, 255.0).astype(np.uint8)
        out = Image.fromarray(arr, mode="RGB")
    elif mode == "bc_noise" and cfg.noise_std > 0:
        arr = np.asarray(out, dtype=np.float32)
        noise = np_rng.normal(0.0, cfg.noise_std, size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
        out = Image.fromarray(arr, mode="RGB")

    return out, mode


def _run_single_augmentation_job(
    rec: SampleRecord,
    cid: int,
    aug_idx: int,
    d4_op: str,
    item_seed: int,
    prepared_train_img_dir: Path,
    prepared_train_lbl_dir: Path,
    cfg: OfflineAugmentConfig,
    jpeg_quality: int,
) -> tuple[AugmentedSampleEntry, tuple[Path, list[BBoxAnnotation], str] | None]:
    item_rng = random.Random(item_seed)
    item_np_rng = np.random.default_rng(item_seed)

    src_img_path = prepared_train_img_dir / f"{rec.unique_output_stem}.jpg"
    with Image.open(src_img_path) as im:
        rgb = im.convert("RGB")
        aug_img, aug_boxes = transform_image_and_boxes_d4(rgb, rec.boxes, d4_op)
        aug_img, light_op = apply_quality_safe_lighting(aug_img, item_rng, item_np_rng, cfg)

    aug_stem = f"{rec.unique_output_stem}__aug{aug_idx + 1:02d}_{d4_op}"
    out_img_path = prepared_train_img_dir / f"{aug_stem}.jpg"
    out_lbl_path = prepared_train_lbl_dir / f"{aug_stem}.txt"

    aug_img.save(out_img_path, format="JPEG", quality=jpeg_quality)
    lbl_text = "\n".join(b.to_yolo_line() for b in aug_boxes)
    out_lbl_path.write_text((lbl_text + "\n") if lbl_text else "", encoding="utf-8")

    entry = AugmentedSampleEntry(
        stem=aug_stem,
        filename=out_img_path.name,
        source_stem=rec.unique_output_stem,
        primary_class_id=cid,
        d4_op=d4_op,
        lighting_op=light_op,
        boxes=aug_boxes,
    )
    preview = (out_img_path, aug_boxes, f"C{cid}: {d4_op} + {light_op}") if aug_idx == 0 else None
    return entry, preview


def augment_train_split(
    train_records: list[SampleRecord],
    prepared_train_img_dir: Path,
    prepared_train_lbl_dir: Path,
    diagnostics_dir: Path,
    registry: ClassRegistry,
    target_min_per_class: int,
    cfg: OfflineAugmentConfig,
    jpeg_quality: int = 92,
    seed: int = 42,
    io_workers: int = 8,
) -> OfflineAugmentResult:
    """
    Deterministically oversample minority classes in `train` split ONLY up to `target_min_per_class`.
    Uses deterministic per-item RNG seeds so multithreaded execution is 100% reproducible.
    """
    by_class: dict[int, list[SampleRecord]] = defaultdict(list)
    for rec in train_records:
        if rec.primary_class_id >= 0:
            by_class[rec.primary_class_id].append(rec)

    counts_before = {cid: len(by_class[cid]) for cid in range(registry.num_classes)}
    counts_after = dict(counts_before)

    if target_min_per_class <= 0:
        return OfflineAugmentResult(
            added_entries=[],
            train_class_counts_before=counts_before,
            train_class_counts_after=counts_after,
            preview_grid_path=None,
        )

    rng = random.Random(seed)
    jobs: list[tuple[SampleRecord, int, int, str, int]] = []
    job_counter = 0

    for cid in range(registry.num_classes):
        if registry.is_background_class(cid):
            continue
        class_recs = sorted(by_class.get(cid, []), key=lambda r: r.unique_output_stem)
        n_orig = len(class_recs)
        if n_orig == 0 or n_orig >= target_min_per_class:
            continue

        needed = target_min_per_class - n_orig
        max_possible = n_orig * cfg.max_aug_per_image
        to_generate = min(needed, max_possible)
        per_source_count: Counter[str] = Counter()

        logger.debug(
            "Class %d (%s): orig=%d -> scheduling %d augmented train images (target=%d)",
            cid,
            registry.id_to_name(cid),
            n_orig,
            to_generate,
            target_min_per_class,
        )
        for idx in range(to_generate):
            rec = class_recs[idx % n_orig]
            aug_idx = per_source_count[rec.unique_output_stem]
            per_source_count[rec.unique_output_stem] += 1
            d4_op = D4_OPS[aug_idx % len(D4_OPS)] if cfg.enable_d4_geometry else "identity"
            item_seed = seed * 100003 + job_counter * 97 + cid
            job_counter += 1
            jobs.append((rec, cid, aug_idx, d4_op, item_seed))

    logger.info(
        "[Augment] Generating %d train-only offline augmented images (io_workers=%d)...",
        len(jobs),
        io_workers,
    )
    added_entries: list[AugmentedSampleEntry] = []
    preview_samples: list[tuple[Path, list[BBoxAnnotation], str]] = []

    with ThreadPoolExecutor(max_workers=max(1, int(io_workers))) as pool:
        futures = [
            pool.submit(
                _run_single_augmentation_job,
                rec,
                cid,
                aug_idx,
                d4_op,
                item_seed,
                prepared_train_img_dir,
                prepared_train_lbl_dir,
                cfg,
                jpeg_quality,
            )
            for (rec, cid, aug_idx, d4_op, item_seed) in jobs
        ]
        for fut in futures:
            entry, preview = fut.result()
            added_entries.append(entry)
            counts_after[entry.primary_class_id] += 1
            if preview is not None and len(preview_samples) < 40:
                preview_samples.append(preview)

    added_entries.sort(key=lambda e: e.stem)

    preview_path: Path | None = None
    if cfg.save_preview_grid and preview_samples:
        diagnostics_dir.mkdir(parents=True, exist_ok=True)
        rng.shuffle(preview_samples)
        preview_path = render_augment_preview_grid(
            samples=preview_samples[:12],
            registry=registry,
            output_path=diagnostics_dir / "augment_preview_grid.png",
        )

    logger.info(
        "Offline train-only augmentation complete: added=%d images (val/test untouched), preview=%s",
        len(added_entries),
        preview_path,
    )
    return OfflineAugmentResult(
        added_entries=added_entries,
        train_class_counts_before=counts_before,
        train_class_counts_after=counts_after,
        preview_grid_path=preview_path,
    )


def render_augment_preview_grid(
    samples: list[tuple[Path, list[BBoxAnnotation], str]],
    registry: ClassRegistry,
    output_path: Path,
    cell_size: int = 320,
    cols: int = 4,
) -> Path:
    """Render a 3x4 visual QA contact sheet showing augmented images with tight 10-class boxes."""
    if not samples:
        raise ValueError("Cannot render preview grid from empty sample list.")

    n = len(samples)
    rows = max(1, (n + cols - 1) // cols)
    pad = 8
    header_h = 26
    canvas_w = cols * (cell_size + pad) + pad
    canvas_h = rows * (cell_size + header_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 24, 38))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, (img_path, boxes, caption) in enumerate(samples):
        r, c = divmod(idx, cols)
        ox = pad + c * (cell_size + pad)
        oy = pad + r * (cell_size + header_h + pad)

        with Image.open(img_path) as im:
            thumb = im.convert("RGB").resize((cell_size, cell_size), Image.Resampling.BILINEAR)
        canvas.paste(thumb, (ox, oy + header_h))

        draw.rectangle([ox, oy, ox + cell_size, oy + header_h], fill=(30, 41, 59))
        draw.text((ox + 6, oy + 6), caption[:42], fill=(241, 245, 249), font=font)

        for b in boxes:
            color = (34, 197, 94) if registry.is_good_class(b.class_id) else (239, 68, 68)
            x1 = ox + int((b.xc - b.w / 2.0) * cell_size)
            y1 = oy + header_h + int((b.yc - b.h / 2.0) * cell_size)
            x2 = ox + int((b.xc + b.w / 2.0) * cell_size)
            y2 = oy + header_h + int((b.yc + b.h / 2.0) * cell_size)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return output_path

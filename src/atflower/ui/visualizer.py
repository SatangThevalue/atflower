"""Drawing & HUD overlay utilities for ATFlower Inspection UI (10-class Good/Bad color-coded)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from atflower.config import ClassRegistry


@dataclass(frozen=True)
class FocusMetrics:
    """Manual-focus sharpness result (Laplacian variance) for ZW LRCP FHD USB Camera."""

    score: float
    status: Literal["SHARP", "SOFT", "BLURRY"]
    threshold: float
    advice: str


def compute_focus_sharpness(
    image_rgb: np.ndarray,
    threshold: float = 120.0,
    detections: Iterable["DetectionItem"] | None = None,
) -> FocusMetrics:
    """
    Fast (< 3ms) white-tray-safe Laplacian variance focus meter for ZW LRCP FHD USB Camera.

    Plain white/solid inspection trays occupy 80-95% of the frame when only a few flowers are
    present, diluting full-frame Laplacian variance into false BLURRY warnings.
    To measure true petal focus:
      - When `detections` are supplied, computes sharpness directly on the detected flower crops.
      - Otherwise, evaluates a 4x4 tile grid and uses the top-25% highest-detail tiles.
    """
    if image_rgb is None or image_rgb.size == 0:
        return FocusMetrics(score=0.0, status="BLURRY", threshold=threshold, advice="No frame")

    arr = np.asarray(image_rgb)
    if arr.ndim == 3:
        gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.float32)
    else:
        gray = arr.astype(np.float32)

    orig_h, orig_w = gray.shape[:2]
    max_side = max(orig_h, orig_w)
    scale = 1.0
    if max_side > 640:
        scale = 640.0 / max_side
        new_w = max(8, int(round(orig_w * scale)))
        new_h = max(8, int(round(orig_h * scale)))
        pil_g = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L")
        gray = np.asarray(pil_g.resize((new_w, new_h), Image.Resampling.BILINEAR), dtype=np.float32)

    if gray.shape[0] < 3 or gray.shape[1] < 3:
        var = 0.0
    else:
        lap = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * gray[1:-1, 1:-1]
        )
        lh, lw = lap.shape[:2]
        full_var = float(np.var(lap))
        roi_vars: list[float] = []

        if detections is not None:
            for det in detections:
                bw = max(1.0, det.x2 - det.x1)
                bh = max(1.0, det.y2 - det.y1)
                mx, my = 0.10 * bw, 0.10 * bh
                x1 = max(0, min(lw - 1, int(round((det.x1 - mx) * scale))))
                y1 = max(0, min(lh - 1, int(round((det.y1 - my) * scale))))
                x2 = max(x1 + 1, min(lw, int(round((det.x2 + mx) * scale))))
                y2 = max(y1 + 1, min(lh, int(round((det.y2 + my) * scale))))
                patch = lap[y1:y2, x1:x2]
                if patch.size >= 9:
                    roi_vars.append(float(np.var(patch)))

        if roi_vars:
            var = float(np.percentile(roi_vars, 75))
        else:
            # 4x4 tile grid: average top-25% detail tiles so empty white trays don't dilute flower sharpness
            tile_vars: list[float] = []
            rows, cols = 4, 4
            for r in range(rows):
                r0 = (r * lh) // rows
                r1 = ((r + 1) * lh) // rows
                for c in range(cols):
                    c0 = (c * lw) // cols
                    c1 = ((c + 1) * lw) // cols
                    tile = lap[r0:r1, c0:c1]
                    if tile.size >= 9:
                        tile_vars.append(float(np.var(tile)))
            if tile_vars:
                tile_vars.sort(reverse=True)
                top_k = max(1, len(tile_vars) // 4)
                top_var = float(np.mean(tile_vars[:top_k]))
                var = max(full_var, top_var)
            else:
                var = full_var

    score = round(var, 1)
    if score >= threshold:
        status: Literal["SHARP", "SOFT", "BLURRY"] = "SHARP"
        advice = "โฟกัสคมชัด พร้อมตรวจรอยช้ำ"
    elif score >= threshold * 0.6:
        status = "SOFT"
        advice = "โฟกัสเริ่มนุ่ม แนะนำหมุนเลนส์ Manual เล็กน้อย"
    else:
        status = "BLURRY"
        advice = "ภาพเบลอ! กรุณาหมุนเลนส์ Manual ของกล้อง ZW LRCP FHD"
    return FocusMetrics(score=score, status=status, threshold=threshold, advice=advice)


@dataclass(frozen=True)
class DetectionItem:
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: int | None = None

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)


@dataclass(frozen=True)
class ROIBox:
    """Normalized [0..100]% Region-of-Interest box."""

    xmin_pct: float = 0.0
    ymin_pct: float = 0.0
    xmax_pct: float = 100.0
    ymax_pct: float = 100.0

    def is_full_frame(self) -> bool:
        return (
            self.xmin_pct <= 0.0
            and self.ymin_pct <= 0.0
            and self.xmax_pct >= 100.0
            and self.ymax_pct >= 100.0
        )

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        x1 = int(round(max(0.0, min(self.xmin_pct, 100.0)) / 100.0 * width))
        y1 = int(round(max(0.0, min(self.ymin_pct, 100.0)) / 100.0 * height))
        x2 = int(round(max(0.0, min(self.xmax_pct, 100.0)) / 100.0 * width))
        y2 = int(round(max(0.0, min(self.ymax_pct, 100.0)) / 100.0 * height))
        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    def contains_center(self, det: DetectionItem, width: int, height: int) -> bool:
        if self.is_full_frame():
            return True
        rx1, ry1, rx2, ry2 = self.to_pixels(width, height)
        return rx1 <= det.cx <= rx2 and ry1 <= det.cy <= ry2


def filter_detections_by_roi_and_class(
    detections: Iterable[DetectionItem],
    width: int,
    height: int,
    roi: ROIBox | None = None,
    allowed_class_ids: set[int] | None = None,
) -> list[DetectionItem]:
    """Filter detections by Region-of-Interest center point and selected class IDs."""
    out: list[DetectionItem] = []
    for det in detections:
        if allowed_class_ids is not None and det.class_id not in allowed_class_ids:
            continue
        if roi is not None and not roi.contains_center(det, width, height):
            continue
        out.append(det)
    return out


def _class_rgb_color(class_id: int, registry: ClassRegistry) -> tuple[int, int, int]:
    """Color-code boxes: emerald/green tones for *_good, crimson/orange tones for *_bad."""
    good_palette = [
        (34, 197, 94),
        (16, 185, 129),
        (132, 204, 22),
        (20, 184, 166),
        (56, 189, 248),
    ]
    bad_palette = [
        (239, 68, 68),
        (249, 115, 22),
        (244, 63, 94),
        (234, 179, 8),
        (217, 70, 239),
    ]
    if 0 <= class_id < registry.num_classes:
        if registry.is_background_class(class_id):
            return (148, 163, 184)
        if registry.is_good_class(class_id):
            return good_palette[class_id % len(good_palette)]
    return bad_palette[class_id % len(bad_palette)]


def draw_detections_on_rgb(
    image_rgb: np.ndarray,
    detections: list[DetectionItem],
    registry: ClassRegistry,
    roi: ROIBox | None = None,
    show_boxes: bool = True,
    show_center_dots: bool = False,
    show_labels: bool = True,
    show_hud: bool = True,
    box_thickness: int = 3,
    model_tag: str = "",
    latency_ms: float | None = None,
    unique_track_count: int | None = None,
    focus_metrics: FocusMetrics | None = None,
) -> np.ndarray:
    """Render annotated RGB NumPy array with boxes, ROI overlay, and Flower Count HUD."""
    pil_img = Image.fromarray(image_rgb.astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(pil_img, "RGBA")
    w, h = pil_img.size
    font = ImageFont.load_default()

    # Optional ROI zone overlay
    if roi is not None and not roi.is_full_frame():
        rx1, ry1, rx2, ry2 = roi.to_pixels(w, h)
        draw.rectangle([rx1, ry1, rx2, ry2], outline=(250, 204, 21, 255), width=max(2, box_thickness))
        draw.rectangle([rx1, max(0, ry1 - 18), rx1 + 92, ry1], fill=(250, 204, 21, 220))
        draw.text((rx1 + 6, max(2, ry1 - 15)), "ROI ZONE", fill=(15, 23, 42, 255), font=font)

    good_count = 0
    bad_count = 0
    for det in detections:
        if 0 <= det.class_id < registry.num_classes and registry.is_good_class(det.class_id):
            good_count += 1
        elif 0 <= det.class_id < registry.num_classes and registry.is_bad_class(det.class_id):
            bad_count += 1

        color = _class_rgb_color(det.class_id, registry)
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)

        if show_boxes:
            draw.rectangle([x1, y1, x2, y2], outline=(*color, 255), width=max(1, box_thickness))

        if show_center_dots:
            r = max(4, box_thickness + 2)
            cx, cy = int(det.cx), int(det.cy)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*color, 255), outline=(255, 255, 255, 255))

        if show_labels:
            tid_txt = f"#{det.track_id} " if det.track_id is not None else ""
            label_txt = f"{tid_txt}{det.class_name} {det.confidence:.2f}"
            bbox = draw.textbbox((0, 0), label_txt, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            ty = max(0, y1 - th - 6)
            draw.rectangle([x1, ty, x1 + tw + 8, ty + th + 6], fill=(*color, 220))
            draw.text((x1 + 4, ty + 3), label_txt, fill=(255, 255, 255, 255), font=font)

    if show_hud:
        total = len(detections)
        good_pct = (100.0 * good_count / total) if total > 0 else 0.0
        bad_pct = (100.0 * bad_count / total) if total > 0 else 0.0
        parts = []
        if model_tag:
            parts.append(model_tag)
        parts.append(f"TOTAL: {total}")
        parts.append(f"GOOD: {good_count} ({good_pct:.0f}%)")
        parts.append(f"BAD: {bad_count} ({bad_pct:.0f}%)")
        if focus_metrics is not None:
            parts.append(f"FOCUS: {focus_metrics.status} ({focus_metrics.score:.0f})")
        if unique_track_count is not None:
            parts.append(f"UNIQUE IDs: {unique_track_count}")
        if latency_ms is not None:
            fps = 1000.0 / max(latency_ms, 0.1)
            parts.append(f"{latency_ms:.1f} ms ({fps:.1f} FPS)")
        hud_text = "  |  ".join(parts)
        bbox = draw.textbbox((0, 0), hud_text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.rectangle([10, 10, min(w - 10, 26 + tw), 26 + th], fill=(15, 23, 42, 220))
        draw.text((18, 18), hud_text, fill=(255, 255, 255, 255), font=font)

    return np.asarray(pil_img, dtype=np.uint8)

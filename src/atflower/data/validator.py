"""Dataset QA validation, MD5 deduplication (data-leakage prevention), and QA reporting."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Literal

from atflower.config import ClassRegistry
from atflower.data.label_studio import IngestionStats, SampleRecord


@dataclass
class ValidationOutput:
    records: list[SampleRecord]
    qa_report: dict[str, Any]


def validate_and_clean_records(
    records: list[SampleRecord],
    ingestion_stats: IngestionStats,
    registry: ClassRegistry,
    dedup_policy: Literal["keep_most_boxes", "keep_first", "group_split"] = "keep_most_boxes",
    drop_empty_labels: bool = False,
) -> ValidationOutput:
    """Apply MD5 deduplication, empty-label policy, and compile a comprehensive `qa_report`."""
    by_md5: dict[str, list[SampleRecord]] = defaultdict(list)
    for rec in records:
        by_md5[rec.md5].append(rec)

    kept_records: list[SampleRecord] = []
    duplicate_audit: list[dict[str, Any]] = []

    for md5 in sorted(by_md5.keys()):
        group = sorted(by_md5[md5], key=lambda r: (r.source_folder, r.image_path.name))
        if len(group) == 1:
            kept_records.append(group[0])
            continue

        if dedup_policy == "group_split":
            kept_records.extend(group)
            duplicate_audit.append(
                {
                    "md5": md5,
                    "policy": "group_split",
                    "kept": [f"{r.source_folder}/{r.image_path.name}" for r in group],
                    "dropped": [],
                    "box_counts": [r.box_count for r in group],
                }
            )
        elif dedup_policy == "keep_first":
            winner = group[0]
            losers = group[1:]
            kept_records.append(winner)
            duplicate_audit.append(
                {
                    "md5": md5,
                    "policy": "keep_first",
                    "kept": f"{winner.source_folder}/{winner.image_path.name} ({winner.box_count} boxes)",
                    "dropped": [f"{r.source_folder}/{r.image_path.name} ({r.box_count} boxes)" for r in losers],
                }
            )
        else:  # keep_most_boxes
            ranked = sorted(
                group,
                key=lambda r: (-r.box_count, r.source_folder, r.image_path.name),
            )
            winner = ranked[0]
            losers = ranked[1:]
            kept_records.append(winner)
            duplicate_audit.append(
                {
                    "md5": md5,
                    "policy": "keep_most_boxes",
                    "kept": f"{winner.source_folder}/{winner.image_path.name} ({winner.box_count} boxes)",
                    "dropped": [f"{r.source_folder}/{r.image_path.name} ({r.box_count} boxes)" for r in losers],
                }
            )

    # Restore deterministic ordering by (source_folder, filename)
    kept_records.sort(key=lambda r: (r.source_folder, r.image_path.name))

    empty_dropped: list[str] = []
    empty_kept: list[str] = []
    final_records: list[SampleRecord] = []
    for rec in kept_records:
        if rec.box_count == 0:
            tag = f"{rec.source_folder}/{rec.image_path.name}"
            if drop_empty_labels:
                empty_dropped.append(tag)
                continue
            empty_kept.append(tag)
        final_records.append(rec)

    # Aggregate statistics
    class_box_counts: Counter[int] = Counter()
    class_image_counts: Counter[int] = Counter()
    folder_image_counts: Counter[str] = Counter()
    box_counts_per_img = [r.box_count for r in final_records]
    resolutions = Counter((r.width, r.height) for r in final_records)

    for rec in final_records:
        folder_image_counts[rec.source_folder] += 1
        seen_in_img = set()
        for box in rec.boxes:
            class_box_counts[box.class_id] += 1
            seen_in_img.add(box.class_id)
        for cid in seen_in_img:
            class_image_counts[cid] += 1

    sorted_counts = sorted(box_counts_per_img)
    n_imgs = len(sorted_counts)
    count_stats = (
        {
            "min": sorted_counts[0],
            "median": sorted_counts[n_imgs // 2],
            "mean": round(sum(sorted_counts) / n_imgs, 3),
            "p95": sorted_counts[int(0.95 * (n_imgs - 1))],
            "max": sorted_counts[-1],
        }
        if n_imgs > 0
        else {"min": 0, "median": 0, "mean": 0.0, "p95": 0, "max": 0}
    )

    per_class_summary = [
        {
            "class_id": cid,
            "class_name": registry.id_to_name(cid),
            "boxes": int(class_box_counts[cid]),
            "images_with_class": int(class_image_counts[cid]),
        }
        for cid in range(registry.num_classes)
    ]

    qa_report = {
        "authoritative_classes_file": str(registry.source_path),
        "num_classes": registry.num_classes,
        "source_folders": ingestion_stats.source_folders,
        "images_scanned": ingestion_stats.total_images_scanned,
        "images_corrupt": len(ingestion_stats.corrupt_images),
        "images_after_cleaning": len(final_records),
        "total_boxes_after_cleaning": sum(box_counts_per_img),
        "dedup_policy": dedup_policy,
        "duplicate_md5_groups_found": len(duplicate_audit),
        "duplicate_images_dropped": sum(len(d["dropped"]) for d in duplicate_audit),
        "remapped_class_events": ingestion_stats.remapped_class_events,
        "micro_boxes_filtered_count": len(ingestion_stats.micro_boxes_filtered),
        "micro_boxes_filtered": ingestion_stats.micro_boxes_filtered,
        "invalid_boxes_filtered_count": len(ingestion_stats.invalid_boxes_filtered),
        "empty_labels_kept": empty_kept,
        "empty_labels_dropped": empty_dropped,
        "missing_label_files": ingestion_stats.missing_label_files,
        "orphan_label_files": ingestion_stats.orphan_label_files,
        "boxes_per_image": count_stats,
        "per_class_summary": per_class_summary,
        "per_folder_image_counts": dict(sorted(folder_image_counts.items())),
        "top_resolutions": [
            {"width": w, "height": h, "count": cnt}
            for (w, h), cnt in resolutions.most_common(10)
        ],
        "duplicate_audit_details": duplicate_audit,
        "corrupt_images_details": ingestion_stats.corrupt_images,
    }
    return ValidationOutput(records=final_records, qa_report=qa_report)

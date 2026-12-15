"""Unified ATFlower CLI (`atflower prepare | train | evaluate | export | ui | check-hygiene`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from atflower.colab.drive_resolver import DriveWorkspacePaths, init_drive_workspace_layout
from atflower.config import (
    load_colab_drive_config,
    load_models_config,
    load_pipeline_config,
    resolve_project_path,
)
from atflower.logging_utils import setup_logging


def _resolve_drive_paths(drive_root: Path | None, drive_cfg_path: Path) -> DriveWorkspacePaths | None:
    if drive_root is None:
        return None
    dcfg = load_colab_drive_config(drive_cfg_path) if drive_cfg_path.exists() else None
    return init_drive_workspace_layout(drive_root, drive_config=dcfg, create_dirs=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="atflower",
        description="ATFlower — Unified Multi-YOLO (YOLOv8, YOLO11, YOLO26) Pipeline & Gradio UI",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"), help="Path to pipeline.yaml")
    parser.add_argument("--models", type=Path, default=Path("configs/models.yaml"), help="Path to models.yaml")
    parser.add_argument("--drive-config", type=Path, default=Path("configs/colab_drive.yaml"), help="Path to colab_drive.yaml")
    parser.add_argument("--drive-root", type=Path, default=None, help="Mounted Shared Google Drive workspace root")
    parser.add_argument("--log-level", type=str, default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Override logging verbosity (default from pipeline.yaml)")
    parser.add_argument("--log-file", type=Path, default=None, help="Optional file path to save full DEBUG log")
    parser.add_argument("--mlflow-mode", type=str, default=None, choices=["auto", "on", "off"], help="Toggle MLflow tracking independently (auto | on | off)")
    parser.add_argument("--dvc-mode", type=str, default=None, choices=["off", "on", "auto"], help="Toggle DVC remote sync independently (off | on | auto)")

    sub = parser.add_subparsers(dest="command", required=True)

    # prepare
    p_prep = sub.add_parser("prepare", help="Ingest 10 Label Studio folders, strict remap classes.txt, dedup, split & hailo_calib")
    p_prep.add_argument("--input-dir", type=Path, default=None, help="Override raw Label Studio folder")
    p_prep.add_argument("--prepared-dir", type=Path, default=None, help="Override prepared output folder")
    p_prep.add_argument("--dry-run", action="store_true", help="Run full QA & split manifest without writing images")

    # train
    p_train = sub.add_parser("train", help="Train YOLOv8, YOLO11, and YOLO26 on the exact same prepared dataset")
    p_train.add_argument("--only", nargs="+", default=None, help="Train subset of model keys (e.g. yolov8 yolo11)")
    p_train.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    p_train.add_argument("--local-staging", type=Path, default=None, help="Local SSD staging dir on Colab")
    p_train.add_argument("--force-retrain", action="store_true", help="Ignore completed state and retrain")

    # evaluate
    sub.add_parser("evaluate", help="Benchmark all trained versions on locked test split (mAP + Count MAE + Conf Sweep)")

    # export
    p_exp = sub.add_parser("export", help="Export all trained versions to static .onnx + Hailo .hef + deployment kit")
    p_exp.add_argument("--hw-arch", type=str, default=None, help="Override Hailo target chip (hailo8 / hailo8l / hailo10h)")
    p_exp.add_argument("--no-hef", action="store_true", help="Export ONNX + Hailo Kit only without compiling .hef")

    # ui
    p_ui = sub.add_parser("ui", help="Launch Dual-Mode Gradio Inspection & API Dispatch UI (Colab, PC & RPi 5 7-inch)")
    p_ui.add_argument("--host", type=str, default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=7860)
    p_ui.add_argument("--share", action="store_true", help="Enable Gradio public share link (Colab)")
    p_ui.add_argument(
        "--mode",
        type=str,
        choices=["full_inspector", "kiosk_7inch"],
        default="full_inspector",
        help="UI layout mode: 'full_inspector' (6 tabs) or 'kiosk_7inch' (800x480 touchscreen)",
    )
    p_ui.add_argument("--api-url", type=str, default="", help="Default external API URL for Send-to-API button")
    p_ui.add_argument("--api-settings-file", type=Path, default=None, help="Path to local api_settings.json (chmod 600)")
    p_ui.add_argument("--dispatch-log-dir", type=Path, default=None, help="Directory for dispatch_log.csv")
    p_ui.add_argument("--device-id", type=str, default="rpi5-aihat2-station01")
    p_ui.add_argument("--focus-threshold", type=float, default=120.0)
    p_ui.add_argument("--runs-dir", type=Path, default=None)
    p_ui.add_argument("--exports-dir", type=Path, default=None)
    p_ui.add_argument("--reports-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    pipeline_cfg = load_pipeline_config(args.config)
    if args.mlflow_mode is not None:
        pipeline_cfg.tracking.mlflow_mode = args.mlflow_mode  # type: ignore[assignment]
    if args.dvc_mode is not None:
        pipeline_cfg.dvc.mode = args.dvc_mode  # type: ignore[assignment]
    setup_logging(
        level=args.log_level or pipeline_cfg.logging.level,
        log_file=args.log_file,
        quiet_third_party=pipeline_cfg.logging.quiet_third_party,
    )
    drive_paths = _resolve_drive_paths(args.drive_root, args.drive_config)
    exp_id = pipeline_cfg.project.experiment_id

    if args.command == "prepare":
        from atflower.data.splitter import prepare_dataset

        input_dir = args.input_dir or (drive_paths.raw_processed if drive_paths else None)
        prepared_dir = args.prepared_dir or (drive_paths.prepared_dataset if drive_paths else None)
        res = prepare_dataset(
            pipeline_cfg=pipeline_cfg,
            input_dir=input_dir,
            prepared_dir=prepared_dir,
            dry_run=args.dry_run,
        )
        print(
            json.dumps(
                {
                    "status": "dry_run_ok" if args.dry_run else "prepared_ok",
                    "prepared_dir": str(res.prepared_dir),
                    "dataset_sha256": res.dataset_sha256,
                    "split_counts": res.split_counts,
                    "images_scanned": res.qa_report["images_scanned"],
                    "images_after_cleaning": res.qa_report["images_after_cleaning"],
                    "duplicate_images_dropped": res.qa_report["duplicate_images_dropped"],
                    "micro_boxes_filtered": res.qa_report["micro_boxes_filtered_count"],
                    "remapped_folders": list(res.qa_report["remapped_class_events"].keys()),
                    "auto_augmentation": res.auto_decision.to_dict() if res.auto_decision else None,
                    "pretrain_health_status": res.diagnostics.health_report["overall_status"] if res.diagnostics else None,
                    "diagnostics_dir": str(res.diagnostics.diagnostics_dir) if res.diagnostics else None,
                    "qa_report": str(res.qa_report_path),
                    "data_yaml": str(res.data_yaml_path) if res.data_yaml_path else None,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "train":
        from atflower.training.engine import train_all_versions

        models_cfg = load_models_config(args.models)
        summaries = train_all_versions(
            pipeline_cfg=pipeline_cfg,
            models_cfg=models_cfg,
            prepared_dir=drive_paths.prepared_dataset if drive_paths else None,
            runs_root=drive_paths.runs if drive_paths else None,
            local_staging_dir=args.local_staging,
            selected_keys=args.only,
            epochs_override=args.epochs,
            force_retrain=args.force_retrain,
        )
        for s in summaries:
            print(f"[{s.model_key}] status={s.status} elapsed={s.elapsed_seconds}s best={s.best_weights}")
        return 0

    if args.command == "evaluate":
        from atflower.evaluation.benchmark import evaluate_all_versions

        models_cfg = load_models_config(args.models)
        summary = evaluate_all_versions(
            pipeline_cfg=pipeline_cfg,
            models_cfg=models_cfg,
            prepared_dir=drive_paths.prepared_dataset if drive_paths else None,
            runs_root=drive_paths.runs if drive_paths else None,
            reports_root=drive_paths.reports if drive_paths else None,
        )
        print(f"Recommended Winner: {summary.get('recommended_winner')}")
        return 0

    if args.command == "export":
        from atflower.export.hailo_kit import export_all_versions

        models_cfg = load_models_config(args.models)
        if args.hw_arch:
            pipeline_cfg.export.target_hw_arch = args.hw_arch  # type: ignore[assignment]
        if args.no_hef:
            pipeline_cfg.export.compile_hef = False
        manifest = export_all_versions(
            pipeline_cfg=pipeline_cfg,
            models_cfg=models_cfg,
            prepared_dir=drive_paths.prepared_dataset if drive_paths else None,
            runs_root=drive_paths.runs if drive_paths else None,
            exports_root=drive_paths.exports if drive_paths else None,
            reports_root=drive_paths.reports if drive_paths else None,
            wheels_dir=drive_paths.hailo_wheels if drive_paths else None,
        )
        print(json.dumps(manifest["models"], indent=2, ensure_ascii=False))
        return 0

    if args.command == "ui":
        from atflower.ui.gradio_app import launch_gradio_ui

        runs_dir = args.runs_dir or (
            drive_paths.experiment_runs_dir(exp_id)
            if drive_paths
            else resolve_project_path(f"runs/{exp_id}")
        )
        exports_dir = args.exports_dir or (
            drive_paths.experiment_exports_dir(exp_id)
            if drive_paths
            else resolve_project_path(f"exports/{exp_id}")
        )
        reports_dir = args.reports_dir or (
            drive_paths.experiment_reports_dir(exp_id)
            if drive_paths
            else resolve_project_path(f"reports/{exp_id}")
        )
        launch_gradio_ui(
            classes_file=resolve_project_path(pipeline_cfg.dataset.classes_file),
            runs_dir=runs_dir,
            exports_dir=exports_dir,
            reports_dir=reports_dir,
            host=args.host,
            port=args.port,
            share=args.share,
            ui_mode=args.mode,
            api_settings_path=args.api_settings_file,
            dispatch_log_dir=args.dispatch_log_dir,
            default_api_url=args.api_url,
            default_device_id=args.device_id,
            focus_threshold=args.focus_threshold,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

# AGENTS.md — Mandatory Rules & Architecture Memory for AI Agents (Project ATFlower)

- **Project Title (TH):** การพัฒนาต้นแบบเครื่องตรวจนับและตรวจสอบคุณภาพดอกไม้กินได้เพื่อสนับสนุนกระบวนการรับซื้อด้วยเทคโนโลยีคอมพิวเตอร์วิทัศน์
- **Project Title (EN):** Development of a Prototype Device for Edible Flower Counting and Quality Inspection to Support Purchasing Processes Using Computer Vision
- **Target Edge Hardware:** Raspberry Pi 5 + **Raspberry Pi AI HAT+ 2** (Hailo-10H NPU, 40 TOPS INT4, 8GB onboard RAM via PCIe) + **ZW LRCP FHD USB Camera** (manual focus) + **7-inch DSI Touchscreen Display** + MicroSD Card (`target_hw_arch: "hailo10h"` default).

Any AI coding agent (Antigravity, Claude Code, Codex, Cursor, etc.) working in this repository **MUST strictly obey all 9 project rules** documented in `PROJECT_RULES.md`:

1. **Authoritative Class Schema (`configs/classes.txt` ONLY, `nc=11`)**:
   - Never reorder, rename, or collapse the 11 entries in `configs/classes.txt` (`0: 0: background` reserved placeholder, `1: 1: marigold_good`, ..., `10: 10: pansy_bad`, where every leading number matches its exact YOLO Class ID `0..10`).
   - Always remap incoming Label Studio folders through `ClassRegistry` (by class name slug: e.g., `1_ marigold_good` `0 -> 1`, `10_ pansy_bad` `0 -> 10`, while `2..9` stay `2..9`) without modifying raw files under `data/processed/`.
   - Treat `0: background` (`registry.is_background_class(0)`) as a reserved placeholder (excluded from offline oversampling, missing-class checks, and Good/Bad balance counts).
2. **Code-Only GitHub & Zero-Dataset-on-DagsHub Policy**:
   - NEVER commit `/data/`, `/runs/`, `/exports/`, `/reports/`, `/mlruns/`, `/mlartifacts/`, `.dvc/config.local`, `.dvc/cache/`, `api_settings.json`, `.venv/`, `*.pt`, `*.onnx`, `*.hef`, `*.whl`, `.env`, or files > 5 MB.
   - **NEVER upload flower images (`data/processed/`, `images/`, `hailo_calib/`, `augment_preview_grid.png`, `train_batch*.jpg`, `val_batch*.jpg`) or label `.txt` files to DagsHub (via MLflow or DVC)** — all dataset images & labels stay strictly on Restricted Shared Google Drive!
   - Always keep root-anchored directory ignores (`/data/`, `/runs/`, etc.) in `.gitignore` so `src/atflower/data/` remains tracked.
   - Always run `python3 scripts/check_repo_hygiene.py` before committing or pushing.
3. **Single Locked Dataset Across 3 YOLO Versions**:
   - `YOLOv8`, `YOLO11`, and `YOLO26` MUST train and evaluate on the exact same `data.yaml`, `split_manifest.json`, `auto_augmentation_decision`, and `dataset_sha256`.
4. **Mandatory Data Cleansing**:
   - Deduplicate MD5 duplicates (`keep_most_boxes` handles the 40 duplicate pairs in `4_ dianthus_bad`), filter micro-boxes (`< 0.01`), and pre-resize high-res phone photos (`<= 1280px`) into `prepared/`.
5. **Hailo RPi 5 Edge Compliance**:
   - Export static-shape ONNX (`imgsz=640`, `opset=12`, `dynamic=False`, `nms=False`) + Stratified PyTorch-vs-ORT parity check, ARM64 `NCNN` (`_ncnn_model/`), portable relative-path `compile_all_hef.sh` (zero `/content/` paths), user-agnostic `atflower_rpi5_deploy_<exp_id>.zip`, and per-version Hailo-10H `.hef` (enforcing DFC v5.x for `hailo10h` via `uv` Python 3.11 venv, `nms_postprocess(..., classes=11)` for YOLOv8/11, `a8_w8` matmul constraint for `yolo26`, INT8 calibration from `hailo_calib/`, and `recommended_hailo_int8_conf = best_count_conf - 0.05`).
6. **Shared Google Drive Workspace**:
   - Default Shared Drive URL: `https://drive.google.com/drive/u/0/folders/1LxrgSMJw82J2oMK3GpkX1j2kxwKOn0I0` (editable in Colab form / `configs/colab_drive.yaml`).
   - Resolve via `src/atflower/colab/drive_resolver.py` (works for both Owner and Gmail teammates).
7. **Automatic Multi-User Naming & Team Ledger**:
   - Use `src/atflower/naming.py` (`auto_new` / `resume_latest` / `LATEST`, canonical `atflower_<variant>_<exp_id>_...` filenames, and `03_runs/_TEAM_EXPERIMENTS_LEDGER.csv`) to prevent teammates from overwriting each other.
8. **Quality-Safe Auto-Adaptive Augmentation & Pre-Training Health Gate**:
   - Offline augmentation (`src/atflower/data/augmenter.py`) MUST run strictly on `train` split AFTER splitting (zero val/test leakage), using exact $D_4$ symmetries + hue-preserving lighting.
   - Keep `hsv_h <= 0.008`, `hsv_s <= 0.30`, `erasing <= 0.15` to preserve `*_good` vs `*_bad` flower quality cues.
   - Always generate `src/atflower/data/diagnostics.py` (8-point Health Scorecard + 4 PNG charts) before training.
9. **Living Documentation, Structured Logging & Colab TOC Standard**:
   - Use `src/atflower/logging_utils.py` (`INFO` default, `DEBUG` toggle + file log) instead of bare `print()` inside library code.
   - Keep `README.md`, `docs/*.md`, `PROJECT_RULES.md`, and `notebooks/*.ipynb` (with collapsible `## 1.`..`## N.` Colab Table of Contents + Thai explanations) in sync with every code change.
   - Verify `.venv/bin/ruff check --select F,B src/ tests/ scripts/ edge_rpi5/`, `.venv/bin/pytest -v tests/`, and `python3 scripts/check_repo_hygiene.py` before every push.

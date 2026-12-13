# ATFlower — Unified Multi-YOLO (`YOLOv8`, `YOLO11`, `YOLO26`) Training, Hailo Export & Gradio Inspection Platform

[![Open Train & Export in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SatangThevalue/atflower/blob/main/notebooks/01_atflower_train_eval_export.ipynb) **Notebook 01: Train 3 YOLO + Eval + Export `.onnx` & `.hef`**

[![Open Gradio UI in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SatangThevalue/atflower/blob/main/notebooks/02_atflower_gradio_ui.ipynb) **Notebook 02: Launch Gradio Inspection UI**

แพลตฟอร์มครบวงจรสำหรับเทรน ประเมินผล แปลงโมเดล (`.onnx` & `.hef`) และตรวจสอบการนับคุณภาพดอกไม้ 10 คลาส ด้วย **YOLO 3 เวอร์ชัน (`YOLOv8`, `YOLO11`, `YOLO26`)** บน **Pipeline เดียวกันและ Dataset เดียวกัน** เพื่อนำไปใช้งานจริงบน **Raspberry Pi 5 + AI HAT+ (Hailo NPU)**

---

## Key Capabilities

- **Authoritative 10-Class Schema (`configs/classes.txt`)**: ล็อกรายชื่อและลำดับ Class ID `0..9` ชุดเดียวทั้งระบบ พร้อม Remap โฟลเดอร์ `1_ marigold_good` (`0 -> 1`) อัตโนมัติแบบ Non-Destructive
- **Automated Label Studio Cleansing**: จัดการภาพซ้ำ MD5 40 คู่ (`keep_most_boxes`), กรองกรอบคลิกพลาดขนาดจิ๋ว (`< 0.01`), Pre-resize ภาพ 12MP (`1.71 GB -> ~150 MB`) เพื่อความเร็วบน Colab, และสร้างชุด Stratified INT8 Calibration (`hailo_calib/`)
- **Unified Colab Training with Auto-Resume**: เทรน `YOLOv8`, `YOLO11`, `YOLO26` บน `dataset_sha256` เดียวกัน 100% พร้อม Local SSD staging และ Sync Checkpoint กลับ Shared Google Drive
- **Shared Google Drive by `Folder ID` (Gmail Teammates)**: วางเพียง URL หรือ `Folder ID` ที่แชร์ผ่าน Gmail ระบบจัดการสร้าง Shortcut และ Mount ให้โดยอัตโนมัติทั้งเจ้าของและเพื่อนร่วมทีม
- **Per-Version `.onnx` + `.hef` Export**: แปลง static `.onnx` + ORT Parity Check และคอมไพล์ `.hef` แยกครบทั้ง 3 เวอร์ชัน (รองรับ Hailo-8 / Hailo-8L / Hailo-10H)
- **Dual-Mode Gradio 5 Inspection UI (4 Tabs)**: Image/Batch Counter, Configurable Video/RTSP Inspector (ROI + Stride + ByteTrack + CSV/MP4), Live Webcam Stream, และ 3-Model Side-by-Side Comparison

---

## Authoritative Classes (`configs/classes.txt`)

| ID | Class Name | ID | Class Name |
|---:|---|---:|---|
| `0` | `10: pansy_bad` | `5` | `5: beautiful_dianthus_good` |
| `1` | `1: marigold_good` | `6` | `6: beautiful_dianthus_bad` |
| `2` | `2: marigold_bad` | `7` | `7: persian_violet_good` |
| `3` | `3: dianthus_good` | `8` | `8: persian_violet_bad` |
| `4` | `4: dianthus_bad` | `9` | `9: pansy_good` |

---

## Quickstart (Local PC)

```bash
# 1. สร้าง virtual environment และติดตั้งแพ็กเกจ
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"

# 2. เตรียม Dataset จาก data/processed/ (ทดสอบ dry-run ก่อนได้)
atflower prepare --config configs/pipeline.yaml --dry-run
atflower prepare --config configs/pipeline.yaml

# 3. เทรน / ประเมินผล / Export .onnx & .hef
atflower train
atflower evaluate
atflower export

# 4. เปิด Gradio Inspection UI
atflower ui --host 127.0.0.1 --port 7860
```

---

## Documentation & Governance

- **กฎและเงื่อนไขข้อบังคับของโปรเจค**: [PROJECT_RULES.md](PROJECT_RULES.md)
- **คู่มืออัปโหลดเฉพาะโค้ดขึ้น GitHub**: [docs/GITHUB_PUBLISH_GUIDE.md](docs/GITHUB_PUBLISH_GUIDE.md)
- **คู่มือทีมสำหรับรันบน Google Colab + แชร์ Drive ผ่าน Gmail Folder ID**: [docs/COLAB_TEAM_GUIDE.md](docs/COLAB_TEAM_GUIDE.md)
- **คู่มือแปลง `.hef` และนำไปรันบน Raspberry Pi 5 + AI HAT+**: [docs/HAILO_RPI5_GUIDE.md](docs/HAILO_RPI5_GUIDE.md)

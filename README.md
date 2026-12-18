# ATFlower — Edible Flower Counting & Quality Inspection Prototype

**ชื่อโปรเจกต์ (ภาษาไทย):** การพัฒนาต้นแบบเครื่องตรวจนับและตรวจสอบคุณภาพดอกไม้กินได้เพื่อสนับสนุนกระบวนการรับซื้อด้วยเทคโนโลยีคอมพิวเตอร์วิทัศน์  
**Project Title (English):** *Development of a Prototype Device for Edible Flower Counting and Quality Inspection to Support Purchasing Processes Using Computer Vision*

[![Open Train & Export in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SatangThevalue/atflower/blob/main/notebooks/01_atflower_train_eval_export.ipynb) **Notebook 01: Prepare + Health Gate + Train 3 YOLO (`s`/`m`/`l`) + Eval + Export `.onnx` & `.hef`**

[![Open Gradio UI in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SatangThevalue/atflower/blob/main/notebooks/02_atflower_gradio_ui.ipynb) **Notebook 02: Launch Gradio Inspection & API Dispatch UI (`full_inspector` & `800×480` Kiosk)**

- **DagsHub Project Hub (MLOps & DVC Remote — Zero Flower Photos/Labels):** https://dagshub.com/SatangThevalue/ATFlower
- **DagsHub MLflow Experiment Tracking UI:** https://dagshub.com/SatangThevalue/ATFlower.mlflow

แพลตฟอร์มครบวงจรสำหรับเทรน ประเมินผล แปลงโมเดล (`.onnx` & `.hef`) และตรวจสอบการนับคุณภาพดอกไม้กินได้ 10 คลาส (`nc=11` รวม `0: background`) ด้วย **YOLO 3 เวอร์ชัน (`YOLOv8`, `YOLO11`, `YOLO26`)** บน **Pipeline เดียวกันและ Dataset เดียวกัน** เพื่อนำไปใช้งานจริงบน **Raspberry Pi 5 + Raspberry Pi AI HAT+ 2 (Hailo-10H 40 TOPS INT4 + RAM 8GB)**

---

## Target Prototype Hardware Specification (สเปกฮาร์ดแวร์ต้นแบบที่ติดตั้งจริง)

| ส่วนประกอบ (Component) | รายละเอียดสเปกที่ใช้งานจริง |
|---|---|
| **บอร์ดประมวลผล (Compute Board)** | **Raspberry Pi 5** |
| **ตัวเร่งความเร็ว AI (AI Accelerator)** | **Raspberry Pi AI HAT+ 2** — ชิป NPU **Hailo-10H** ประสิทธิภาพ **40 TOPS (INT4)** พร้อม **RAM 8GB บนบอร์ด** (ติดตั้งซ้อนบน Raspberry Pi 5 ผ่านพอร์ต PCIe เรียบร้อยแล้ว) |
| **กล้องบันทึกภาพ (Camera)** | **ZW LRCP FHD Camera** — กล้องเลนส์ปรับโฟกัสแบบ Manual เชื่อมต่อผ่านพอร์ต USB |
| **หน้าจอแสดงผล (Display)** | **จอสัมผัส 7 นิ้ว (7-inch DSI Touchscreen Display)** |
| **หน่วยความจำหลัก (Storage)** | **MicroSD Card** |

---

## System Architecture

```mermaid
flowchart LR
    GH["GitHub Public Repo (Code & Docs ONLY)"] --> COLAB["Google Colab GPU"]
    DRIVE["Shared Google Drive (Folder ID: 1Lxrg...0I0)"] <--> COLAB
    COLAB --> PREP["1. Strict Class Schema (nc=11) + Auto-Augment (Train-Only)"]
    PREP --> GATE["2. Pre-Training Health Gate (8 Checks + 4 Charts)"]
    GATE --> TRAIN["3. Unified Train (YOLOv8 / YOLO11 / YOLO26)"]
    TRAIN --> EVAL["4. Counting Benchmark (mAP + Count MAE + Conf Sweep)"]
    TRAIN --> EXP["5. Auto-Named .onnx + ARM64 NCNN + .hef (hailo10h) + 1-File .zip"]
    EXP --> RPI5["Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H 40 TOPS, 8GB RAM)"]
    RPI5 --> DEV["ZW LRCP FHD USB Camera + 7-inch DSI (800x480) Autostart Kiosk"]
    TRAIN --> UI["6. Dual-Mode 6-Tab Gradio UI & API Dispatch"]
```

---

## Core Engineering Techniques & Features

| หมวดงาน | เทคนิคที่ออกแบบและบังคับใช้ในโปรเจค |
|---|---|
| **1. Strict Class Schema (`nc=11`)** | ยึดลำดับ YOLO Class ID `0..10` (`0: background` สงวนไว้ + `1..10` ดอกไม้ 10 คลาสที่เลขนำหน้าตรงกับ YOLO ID เป๊ะ) จาก [configs/classes.txt](configs/classes.txt) พร้อม Remap ทุกโฟลเดอร์ Label Studio อัตโนมัติแบบไม่แก้ไขไฟล์ดิบ |
| **2. Fast Local-SSD & QA Cleansing** | สแกน/ย่อภาพ/Augment แบบขนาน 8 เธรดบน Local NVMe SSD + แพ็กเก็บลง Shared Drive เป็นไฟล์เดียว `atflower_prepared_bundle.tar` (เร็วขึ้น 15–30× บน Colab!) พร้อมตัดภาพซ้ำ 40 คู่และกรองกรอบจิ๋ว |
| **3. Auto-Adaptive 2-Layer Augmentation** | คำนวณค่าให้อัตโนมัติ (`mode="auto"`): Layer 2 เติมคลาสเล็กใน `train` ด้วยสมมาตร **$D_4$ (90°/180°/270° + Flip)** แบบ Lossless BBox + แสงปลอดภัย (ไม่แตะ `val`/`test`); Layer 1 ล็อก `hsv_h <= 0.008`, `hsv_s <= 0.30` + `cache="auto"` (RAM) & FP16 AMP |
| **4. Pre-Training Visual Health Gate** | ก่อนเริ่มเทรนบน Colab แสดง **8-Point Health Scorecard**, ตารางรายคลาส Before/After, และ **กราฟวิเคราะห์ความละเอียดสูง 4 ชุด** (Class Balance, Anomaly Funnel/Density/640px Scatter/Heatmap, Good vs Bad Balance, และ `augment_preview_grid.png`) |
| **5. Multi-User Auto-Naming & Ledger** | ตั้งชื่อ `EXPERIMENT_ID` (`exp_<timestamp>_<scale>_<hw>_<user>_<hash6>`), ไฟล์น้ำหนัก `.pt`, `.onnx`, `.hef`, และรายงานอัตโนมัติ พร้อมบันทึกทะเบียนกลาง `03_runs/_TEAM_EXPERIMENTS_LEDGER.csv` ป้องกันทีมเขียนทับกัน |
| **6. Per-Version `.onnx`, `NCNN` & `.hef`** | ส่งออก static `.onnx` (`640×640`, `opset=12`, `dynamic=False`) + Stratified PyTorch↔ORT Parity, **ARM64 `NCNN`** (รันบน Pi 5 ได้ทันทีก่อนมี DFC `.whl`), คอมไพล์ **Hailo-10H `.hef`** (DFC v5.x + `uv` Python 3.11 + `a8_w8` สำหรับ `YOLO26`), `compile_all_hef.sh` พาธ Relative 100%, และแพ็กไฟล์เดียว **`atflower_rpi5_deploy_<exp_id>.zip`** |
| **7. Structured Logging (`INFO`/`DEBUG`)** | หน้าจอ Colab สะอาดที่ระดับ `INFO`, บันทึก `DEBUG` trace ลง Shared Drive อัตโนมัติ และเปิดดู `DEBUG` สดได้ใน 1 คลิก |
| **8. Dual-Mode Gradio UI, LAN Console & API Dispatch** | โหมด **`full_inspector`** (6 แท็บ) + โหมด **`kiosk_7inch` (`800×480 px` Zero-Scroll 4 แท็บหลัก)** ล็อก Dark Mode 3 ชั้น + ไอคอน Vector SVG ไร้ `☒` พร้อม Popup ยืนยันก่อนส่ง API, **Main Tab 4 (`ระบบ & ปิดเครื่อง`)** สำหรับออกจากเต็มจอไป Desktop / รีสตาร์ต / ปิดเครื่องปลอดภัยพร้อม Popup กันมือลั่น, Focus Sharpness Meter, และ **LAN Management Console (`0.0.0.0:7860`, PIN `0000`)** สำหรับอัปโหลด `.zip` / ลบโมเดลเก่าผ่านวงแลน |
| **9. Privacy-Guarded MLflow & DVC** | รองรับ **MLflow** (Parent–Child Runs บน DagsHub + Local Fallback) และ **DVC** (`dvc.yaml` 4 สเตจ) แบบเปิด–ปิดแยกอิสระ (`auto`/`on`/`off`) ผ่าน Colab Env/Secrets พร้อม **Hard Guardrail ห้ามส่งรูปดอกไม้/ลาเบลขึ้น DagsHub 100%** |

---

## YOLO Model Versions & Active Training Scales (`s`, `m`, `l`)

โปรเจกต์เปรียบเทียบ **YOLO 3 เวอร์ชัน (`YOLOv8`, `YOLO11`, `YOLO26`)** ครอบคลุม **3 ขนาดโมเดลหลัก (`s`, `m`, `l`)** รวม **9 โมเดล** บนชุดข้อมูลเดียวกันเป๊ะ (`dataset_sha256` & `nc=11`) และรายงานผลเปรียบเทียบรวมกันบน **DagsHub MLflow** ([https://dagshub.com/SatangThevalue/ATFlower.mlflow](https://dagshub.com/SatangThevalue/ATFlower.mlflow)):

| Scale (`MODEL_SCALE`) | โมเดลที่เทรนทั้ง 3 เวอร์ชัน | ลักษณะเด่น & การใช้ VRAM บน Colab | ความเหมาะสมกับ Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H 40 TOPS, 8GB RAM) |
|---|---|---|---|
| **`s` (Small)** | `yolov8s.pt`, `yolo11s.pt`, `yolo26s.pt` | เทรนเร็วที่สุด (`batch=16` บน T4 15GB) เหมาะสำหรับ Baseline และทดสอบ Pipeline | **FPS สูงมาก (Real-time สบายๆ)** Latency ต่ำมากบน Hailo-10H เหมาะกับงานนับสายพาน/กล้องสด |
| **`m` (Medium)** | `yolov8m.pt`, `yolo11m.pt`, `yolo26m.pt` | สมดุลระหว่างความแม่นยำในการแยกรอยช้ำ (`*_good` vs `*_bad`) กับความเร็ว (`batch=16` T4 / `32` L4) | **จุดสมดุลแนะนำ (Sweet Spot)** สำหรับ AI HAT+ 2 (40 TOPS + RAM 8GB รันได้ลื่นและแม่นยำสูง) |
| **`l` (Large)** | `yolov8l.pt`, `yolo11l.pt`, `yolo26l.pt` | ความจุ Feature สูงสุด แยกรายละเอียดกลีบช้ำ/ดอกซ้อนทับได้ดีที่สุด (แนะนำ T4 `batch=16`/`8` หรือ L4/A100) | **เน้นความแม่นยำสูงสุด** (AI HAT+ 2 มี RAM 8GB และ 40 TOPS รองรับโมเดลขนาด `l` ได้ดีกว่า Hailo-8L รุ่นเดิม) |

> *เลือกสลับขนาดใน Google Colab Notebook 01 ได้ทันทีที่ช่อง `MODEL_SCALE` (`s` / `m` / `l` / `n`) — ระบบจะตั้งชื่อ `EXPERIMENT_ID` และไฟล์ `.pt` / `.onnx` / `.hef` ระบุไซส์อัตโนมัติ (เช่น `atflower_yolo11l_<exp_id>_img640_hailo10h.hef`) ป้องกันการเขียนทับกันระหว่างไซส์!*

---

## Authoritative Class Schema (`configs/classes.txt`, `nc=11`)

| YOLO ID | Class Name | YOLO ID | Class Name |
|---:|---|---:|---|
| `0` | `0: background` *(reserved placeholder)* | `6` | `6: beautiful_dianthus_bad` |
| `1` | `1: marigold_good` | `7` | `7: persian_violet_good` |
| `2` | `2: marigold_bad` | `8` | `8: persian_violet_bad` |
| `3` | `3: dianthus_good` | `9` | `9: pansy_good` |
| `4` | `4: dianthus_bad` | `10` | `10: pansy_bad` |
| `5` | `5: beautiful_dianthus_good` | | |

---

## Quickstart

### 1. Google Colab (แนะนำสำหรับทีม — 1-Click)
1. กดปุ่ม **Open Train & Export in Colab** ด้านบน -> เปิด **Runtime -> Change runtime type -> T4 GPU**
2. URL Shared Drive ของทีม (`1LxrgSMJw82J2oMK3GpkX1j2kxwKOn0I0`) และโหมด `auto` ถูกตั้งค่าไว้ให้แล้ว — กดรันเรียงตามสารบัญ **หมวด 1 -> หมวด 8** ได้ทันที!
3. เปิด **Notebook 02 (Gradio UI)** ด้วย `EXPERIMENT_ID = "LATEST"` เพื่อทดสอบโมเดลจากภาพ/วิดีโอ/กล้อง

### 2. Raspberry Pi 5 + AI HAT+ 2 (ติดตั้งใช้งานหน้างาน — 4 คำสั่งจบ)
อ้างอิงเอกสารทางการ [Raspberry Pi AI Documentation (`ai.html`)](https://www.raspberrypi.com/documentation/computers/ai.html) และคู่มือละเอียด 10 หมวดที่ [docs/HAILO_RPI5_GUIDE.md](docs/HAILO_RPI5_GUIDE.md):
```bash
# หลังลง OS 64-bit (Trixie) + PCIe Gen 3 + `sudo apt install -y dkms hailo-h10-all` + reboot:
mkdir -p ~/atflower_device/{models,config,logs}
git clone https://github.com/SatangThevalue/atflower.git ~/atflower_device/app
unzip -o /path/to/atflower_rpi5_deploy_*.zip -d ~/atflower_device/models/
cd ~/atflower_device/app && bash edge_rpi5/setup_rpi5.sh && bash edge_rpi5/health_check_rpi5.sh
# เปิดจอสัมผัส 7" (800x480) + จัดการผ่านวงแลน http://<IP-Pi5>:7860 (PIN: 0000):
bash edge_rpi5/launch_kiosk_7inch.sh          # หรือ bash edge_rpi5/install_autostart_rpi5.sh
```

### 3. Local PC (สำหรับพัฒนาและทดสอบ)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"

# เตรียมข้อมูล + Auto-Augment + สร้างกราฟ Pre-Training Diagnostics
atflower --config configs/pipeline.yaml prepare --dry-run
atflower --config configs/pipeline.yaml prepare

# เทรน / วัดผล / Export / เปิด Gradio UI
atflower train
atflower evaluate
atflower export
atflower ui --host 127.0.0.1 --port 7860

# ตรวจสอบความสะอาดก่อน Push ขึ้น GitHub (บังคับตาม Rule 2 & Rule 9)
pytest -v tests/
python3 scripts/check_repo_hygiene.py
```

---

## Complete Documentation & Governance Index

- **กฎข้อบังคับถาวรของโปรเจค (9 Rules)**: [PROJECT_RULES.md](PROJECT_RULES.md) & [AGENTS.md](AGENTS.md)
- **เทคนิค YOLO Augmentation & วิธีอ่านกราฟตรวจสุขภาพข้อมูล 4 ชุด**: [docs/AUGMENTATION_TECHNIQUES.md](docs/AUGMENTATION_TECHNIQUES.md)
- **คู่มือทีมสำหรับใช้งานบน Google Colab & Shared Drive**: [docs/COLAB_TEAM_GUIDE.md](docs/COLAB_TEAM_GUIDE.md)
- **คู่มือแปลง `.onnx`/`.hef` และนำไปรันบน Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H) + จอ 7" `800×480`**: [docs/HAILO_RPI5_GUIDE.md](docs/HAILO_RPI5_GUIDE.md)
- **คู่มือ MLflow + DVC + DagsHub & Colab Env/Secrets (กฎ Zero-Images/Zero-Labels)**: [docs/MLFLOW_DVC_DAGSHUB_GUIDE.md](docs/MLFLOW_DVC_DAGSHUB_GUIDE.md)
- **คู่มืออัปโหลดเฉพาะโค้ดขึ้น GitHub & กฎ Sync เอกสาร**: [docs/GITHUB_PUBLISH_GUIDE.md](docs/GITHUB_PUBLISH_GUIDE.md)

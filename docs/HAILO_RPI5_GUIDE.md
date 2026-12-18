# คู่มือภาคสนามฉบับสมบูรณ์: แปลงโมเดลและติดตั้งใช้งานบน Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H)

> **ชื่อโปรเจกต์ (ภาษาไทย):** การพัฒนาต้นแบบเครื่องตรวจนับและตรวจสอบคุณภาพดอกไม้กินได้เพื่อสนับสนุนกระบวนการรับซื้อด้วยเทคโนโลยีคอมพิวเตอร์วิทัศน์  
> **Project Title (English):** *Development of a Prototype Device for Edible Flower Counting and Quality Inspection to Support Purchasing Processes Using Computer Vision*  
> **เอกสารอ้างอิงทางการ Raspberry Pi AI:** https://www.raspberrypi.com/documentation/computers/ai.html

---

## 1. สเปกฮาร์ดแวร์ต้นแบบที่ติดตั้งจริง & ลำดับการทำงานที่แนะนำ

| ส่วนประกอบ (Component) | รายละเอียดสเปกที่ใช้งานจริง |
|---|---|
| **บอร์ดประมวลผล** | **Raspberry Pi 5** + แนะนำ **Power Supply แท้ 27W (5V/5A USB-C)** + **Active Cooler** |
| **ตัวเร่งความเร็ว AI** | **Raspberry Pi AI HAT+ 2** — ชิป NPU **Hailo-10H** ประสิทธิภาพ **40 TOPS (INT4)** พร้อม **RAM 8GB บนบอร์ด** (ติดตั้งผ่าน PCIe) |
| **กล้องบันทึกภาพ** | **ZW LRCP FHD Camera** — กล้องเลนส์ปรับโฟกัสแบบ **Manual Focus** เชื่อมต่อผ่าน **USB** (`/dev/video*`) |
| **หน้าจอแสดงผล** | **จอสัมผัส 7 นิ้ว (7-inch DSI Touchscreen Display, 800 × 480 px)** |
| **หน่วยความจำหลัก** | **MicroSD Card** (แนะนำ 64GB+ Class A2) |

### ลำดับการทำงานที่แนะนำ (Pre-DFC → Post-DFC — ทำเสร็จใช้งานจริงได้ 95% ก่อนโหลด DFC!)
1. **รัน Stage 4 Export บน Colab (Cell `1.1 → 2.1 → 3.1 → 8.0 → 8.1`)**: ได้ไฟล์เดียว **`atflower_rpi5_deploy_<exp_id>.zip`** รวมครบทั้ง 3 รุ่น (`YOLOv8`, `YOLO11`, `YOLO26`) ในรูปแบบ **ARM64 `NCNN` (`_ncnn_model/`)** + **Static `.onnx`** (ผ่าน PyTorch-vs-ORT Parity จริง)
2. **ติดตั้งบนบอร์ด Raspberry Pi 5 + AI HAT+ 2**: ลงไดรเวอร์ `dkms` + `hailo-h10-all` → โคลนโค้ด → แตก `.zip` ลง `~/atflower_device/models/` → รัน `setup_rpi5.sh` → ทดสอบจริงครบทั้งกล้อง ZW LRCP FHD, จอ 7" `800×480`, ปุ่มยิง API, และ Autostart ด้วย **ARM64 `NCNN`** ได้ทันที!
3. **ดูเลขเวอร์ชัน `HailoRT 5.x` จริงจากบอร์ด Pi 5 (`hailortcli --version`)**: จากนั้นค่อยไปดาวน์โหลด `hailo_dataflow_compiler-5.x.x-py3-none-linux_x86_64.whl` ให้ตรงเลขเวอร์ชันเป๊ะๆ → วางใน Drive `99_tools/hailo_wheels/` → รัน Colab Cell `8.1` ซ้ำ (ไม่ต้องเทรนใหม่!) → แตก `.zip` ทับแล้วกด **🔄 รีเฟรชโมเดล** บนจอ 7" เพื่อสลับขึ้นชิป **Hailo-10H (`.hef` 40 TOPS)** ได้เลย!

---

## 2. ตารางเปรียบเทียบ Format โมเดลและขนาด (`s` / `m` / `l`) บน Raspberry Pi 5

| Format | ฮาร์ดแวร์ที่รัน | จุดเด่น & ช่วงเวลาที่เหมาะใช้งาน |
|---|---|---|
| **Hailo-10H `.hef` / `*_hailo_model/`** *(แนะนำสูงสุด)* | **AI HAT+ 2 NPU (Hailo-10H 40 TOPS + RAM 8GB)** | เร็วที่สุด กินไฟ/ความร้อน CPU ต่ำมาก รัน `s`, `m`, `l` ได้ลื่น — ต้องคอมไพล์ด้วย **Hailo DFC v5.x** |
| **ARM64 NCNN (`*_ncnn_model/`)** *(พร้อมใช้ทันทีวันนี้!)* | **Raspberry Pi 5 CPU (ARM64 NEON)** | เร็วกว่า FP32 ONNX ประมาณ **2.5–3×** ใช้งานได้ทันทีโดยไม่ต้องรอโหลด DFC `.whl` เหมาะทดสอบระบบหน้างานตั้งแต่วันแรก |
| **Static ONNX (`.onnx`)** | **CPU (ONNXRuntime)** / ใช้เป็นต้นทางคอมไพล์ `.hef` | ใช้ตรวจสอบความถูกต้องเชิงตัวเลข (`parity_report.json`) และใช้เป็นอินพุตให้ `compile_all_hef.sh` |

- **ไซส์โมเดลบน AI HAT+ 2 (40 TOPS + RAM 8GB):** `s` = เร็วสุด/สายพาน, `m` = จุดสมดุลแนะนำ (Sweet Spot), `l` = แม่นยำสูงสุดสำหรับแยกกลีบช้ำ `*_good` vs `*_bad` — ทุกไซส์สามารถวางพร้อมกันใน `~/atflower_device/models/` และกดสลับจากหน้าจอสัมผัส 7" ได้ตลอดเวลา!

---

## 3. วิธีดาวน์โหลด Hailo DFC v5.x & คอมไพล์ `.hef` สำหรับ Hailo-10H

> **กฎความเข้ากันได้สำคัญมาก:**
> - ชิป **Hailo-10H (AI HAT+ 2)** ต้องใช้ **Hailo Dataflow Compiler v5.x** เท่านั้น (**ห้ามใช้ DFC v3.x** ซึ่งรองรับเฉพาะ Hailo-8/8L)
> - เลข Major.Minor ของ **DFC v5.x** ควรตรงกับ **`hailortcli --version`** บน Raspberry Pi 5 (เช่น `5.1.x` / `5.2.x` / `5.3.x`)
> - ไฟล์ `.whl` เป็นซอฟต์แวร์ลิขสิทธิ์ของ Hailo ที่โหลดได้เฉพาะจาก **[Hailo Developer Zone](https://hailo.ai/developer-zone/software-downloads/)** (สมัครฟรีด้วย Gmail) — **ไม่สามารถโหลดจาก GitHub `hailo_model_zoo` หรือ PyPI ได้** (`hailo_model_zoo` มีเฉพาะโค้ด `hailomz` + โมเดล COCO 80 คลาสสำเร็จรูป)

### ขั้นตอนโหลด `hailo_dataflow_compiler-5.x-*.whl` (ทำครั้งเดียวใช้ได้ทั้งทีม)
1. เช็กเลขเวอร์ชันบนบอร์ด Pi 5: `hailortcli --version`
2. เข้า **https://hailo.ai/developer-zone/software-downloads/** → สมัคร/ล็อกอินด้วย Gmail ฟรี
3. เลือกตัวกรอง: **Device:** `Hailo-10H` → **Package:** `Hailo Dataflow Compiler – Python package (whl)` → **Version:** `5.x.x` (ตรงกับ Pi 5) → **OS:** `Linux x86_64`
4. นำไฟล์ `hailo_dataflow_compiler-5.x.x-py3-none-linux_x86_64.whl` ไปวางใน Shared Google Drive: **`99_tools/hailo_wheels/`** *(ห้ามอัปโหลดขึ้น GitHub!)*

### วิธีที่ A: คอมไพล์อัตโนมัติบน Google Colab (แนะนำ — ไม่ต้องเทรนใหม่!)
1. เปิด **Notebook 01** แล้วรันแค่ **Cell `1.1 → 2.1 → 3.1 → 8.0 → 8.1`** (ตั้ง `TARGET_HW_ARCH = "hailo10h"`, สามารถติ๊ก `UPLOAD_HAILO_WHEEL = True` ใน Cell `8.0` เพื่ออัปโหลด `.whl` จากคอมพ์เข้า Drive ได้เลย)
2. สคริปต์ `scripts/install_hailo_dfc_venv.sh` จะตรวจ Python ABI และใช้ **`uv venv --python 3.11`** อัตโนมัติ (แก้ปัญหา Colab Python 3.13 vs DFC 3.10–3.12!) แล้วคอมไพล์ `.hef` ครบทั้ง `YOLOv8`, `YOLO11`, `YOLO26` พร้อมแพ็กลง **`atflower_rpi5_deploy_<exp_id>.zip`**

### วิธีที่ B: คอมไพล์แบบ Offline บนเครื่อง x86_64 Linux / WSL2
ไฟล์ `compile_all_hef.sh` ที่ระบบสร้างให้ใน `04_exports/<exp_id>/` ใช้ **Relative Path (`SCRIPT_DIR`) 100%** (ไม่มีพาธ `/content/` หลุดแล้ว) สามารถรันได้จากเครื่อง Linux/WSL2 ทันที:
```bash
bash scripts/install_hailo_dfc_venv.sh /path/to/hailo_dataflow_compiler-5.x.x-py3-none-linux_x86_64.whl ./hailo_dfc_venv hailo10h
source ./hailo_dfc_venv/bin/activate
bash /path/to/04_exports/<exp_id>/compile_all_hef.sh /path/to/02_prepared_dataset/hailo_calib hailo10h
```

---

## 4. การเตรียม OS Raspberry Pi 5 & ไดรเวอร์ AI HAT+ 2 (Step-by-Step ตาม `ai.html`)

ทำตามเอกสารทางการ [raspberrypi.com/documentation/computers/ai.html](https://www.raspberrypi.com/documentation/computers/ai.html) ตามลำดับนี้:

```bash
# 1. อัปเดต Raspberry Pi OS 64-bit (แนะนำ Trixie) และ Bootloader EEPROM
sudo apt update && sudo apt full-upgrade -y
sudo rpi-eeprom-update -a
sudo reboot

# 2. เปิด PCIe Gen 3 (เพื่อแบนด์วิดท์สูงสุดให้ Hailo-10H)
#    เลือกทำผ่าน: sudo raspi-config -> Advanced Options -> PCIe Speed -> Gen 3
#    หรือตรวจว่าใน /boot/firmware/config.txt มี 2 บรรทัดนี้แล้วรีบูต:
#      dtparam=pciex1
#      dtparam=pciex1_gen=3
sudo raspi-config

# 3. ติดตั้งไดรเวอร์เฉพาะ AI HAT+ 2 (Hailo-10H) — ห้ามลง hailo-all!
#    (แพ็กเกจ hailo-h10-all จะลง h10-hailort, h10-hailort-pcie-driver, hailo-tappas-core, python3-h10-hailort)
sudo apt install -y dkms
sudo apt install -y hailo-h10-all
sudo reboot

# 4. ยืนยันฮาร์ดแวร์ 4 คำสั่ง
lspci | grep -i hailo
ls -la /dev/hailo0 /dev/video*
hailortcli fw-control identify
hailortcli --version
vcgencmd get_throttled    # ต้องได้ throttled=0x0 (ยืนยันไฟ 27W 5V/5A ปกติและไม่ร้อนเกิน)
```

> **ข้อควรระวังเรื่องแพ็กเกจชนกัน:** `hailo-all` (ของ Hailo-8/8L) และ `hailo-h10-all` (ของ AI HAT+ 2 Hailo-10H) **ไม่สามารถติดตั้งร่วมกันได้** หากเคยลง `hailo-all` ไว้ให้ถอนออกก่อนด้วย `sudo apt purge -y hailo-all && sudo apt autoremove -y`

---

## 5. โครงสร้างโฟลเดอร์ไม่ผูกชื่อผู้ใช้, โหลดโค้ด & ติดตั้งใน 1 คำสั่ง

ระบบออกแบบให้ใช้พาทกลาง **`~/atflower_device/`** โดย **ไม่ผูกชื่อผู้ใช้ใดๆ** เพื่อรองรับสมาชิกทุกคนและหลายไซส์โมเดล (`s`, `m`, `l`):

```text
~/atflower_device/
├── app/                   # โค้ดจาก GitHub (git clone) + .venv (--system-site-packages)
├── models/                # แตกไฟล์ atflower_rpi5_deploy_<exp_id>.zip วางตรงนี้ (สร้างโฟลเดอร์ย่อย <exp_id>/ ให้เอง!)
│   ├── <exp_id_1>/        # yolov8/ + yolo11/ + yolo26/ (.hef, _ncnn_model/, .onnx, metadata.yaml)
│   └── <exp_id_2>/        # (ไม่บังคับ) เพิ่มรุ่น/ไซส์อื่นได้ไม่เขียนทับกัน — UI สแกนเจอทั้งหมด!
├── config/
│   └── api_settings.json  # ค่า API URL & Auth Header ถาวร (chmod 600)
└── logs/
    ├── dispatch_log.csv   # ประวัติการนับดอกไม้ & สถานะการส่ง API สำรองออฟไลน์ทุกรอบ
    └── atflower_ui.log    # ล็อกบริการ systemd
```

### ขั้นตอนโหลดโค้ด, วางไฟล์โมเดล และติดตั้งบน Raspberry Pi 5
```bash
# 1. สร้างโครงสร้างโฟลเดอร์กลางและโคลนโค้ดจาก Public GitHub Repo (ไม่ต้องใช้ Token)
mkdir -p ~/atflower_device/{models,config,logs}
git clone https://github.com/SatangThevalue/atflower.git ~/atflower_device/app

# 2. นำไฟล์ atflower_rpi5_deploy_<exp_id>.zip จาก Shared Drive 04_exports/<exp_id>/ ลง Pi 5
#    (ผ่าน USB Flash Drive, scp จากคอมพ์, หรือโหลดผ่าน Chromium บน Pi 5) แล้วแตกไฟล์ลง models/ ตรงๆ:
unzip -o /path/to/atflower_rpi5_deploy_*.zip -d ~/atflower_device/models/

# 3. รันสคริปต์ติดตั้ง 1 คำสั่ง (สร้าง .venv ด้วย --system-site-packages เพื่อให้มองเห็น python3-h10-hailort!)
cd ~/atflower_device/app
bash edge_rpi5/setup_rpi5.sh

# 4. ตรวจสุขภาพเครื่องต้นแบบครบ 10 รายการ
bash edge_rpi5/health_check_rpi5.sh
```

> **ทำไมต้องใช้ `python3 -m venv --system-site-packages`?** เพราะแพ็กเกจ `python3-h10-hailort` (`import hailo_platform`) ถูกติดตั้งผ่าน `apt` ลงใน system site-packages ของ Raspberry Pi OS — หากสร้าง venv ปกติจะเกิด `ModuleNotFoundError: No module named 'hailo_platform'` สคริปต์ `setup_rpi5.sh` จึงจัดการสร้าง `--system-site-packages` ให้อัตโนมัติ

---

## 6. การตั้งค่า & ปรับโฟกัสกล้อง ZW LRCP FHD USB Camera (Manual Focus)

> **ข้อแตกต่างสำคัญจากเอกสาร `ai.html`:** ตัวอย่าง `rpicam-apps` / `Picamera2` บนเว็บไซต์ Raspberry Pi ใช้ได้กับ **กล้อง CSI (สายแพ)** เท่านั้น แต่ต้นแบบ ATFlower ใช้กล้อง **ZW LRCP FHD (USB UVC `/dev/video*`)** ดังนั้นระบบจึงอ่านภาพผ่าน **OpenCV/UVC + Gradio** แล้วส่งเข้า **Hailo-10H (`hailo_platform.VDevice`)** หรือ **ARM64 `NCNN`** โดยตรง

1. ตรวจสอบเลขพอร์ตกล้อง USB:
   ```bash
   v4l2-ctl --list-devices
   ```
   *(ปกติกล้อง ZW LRCP FHD จะอยู่ที่ `/dev/video0`)*
2. **การปรับโฟกัส Manual Focus ให้คมชัดแม่นยำ**:
   - ล็อกขาตั้งกล้องให้ระยะห่างระหว่างเลนส์กับถาดรับซื้อดอกไม้ **คงที่**
   - เปิดหน้าจอ UI หรือ `flower_counter_rpi5.py` วางดอกไม้จริงบนถาดแล้วหมุนวงแหวนเลนส์จนค่า **Focus Sharpness** บนหน้าจอขึ้นสีเขียว **`SHARP (>= 120)`**
   - จัดแสงไฟ LED สีขาวนวล (Daylight ~5000K–5500K) ให้สม่ำเสมอบนถาด เพื่อไม่ให้สีกลีบดอก `*_good` vs `*_bad` เพี้ยนตามแสงแดด

---

## 7. การใช้งานจอสัมผัส 7 นิ้ว DSI (`800×480`) & การจัดการผ่านวงแลน (`0.0.0.0:7860`)

### โหมด A: หน้าจอสัมผัส Kiosk `800×480` แบบ Zero-Scroll 4 แท็บหลัก + LAN Console (แนะนำสำหรับใช้งานจริง)
```bash
cd ~/atflower_device/app
bash edge_rpi5/launch_kiosk_7inch.sh              # ค่าเริ่มต้น: เต็มหน้าจอ + เปิดรับวงแลน 0.0.0.0:7860
# ตัวเลือกเสริม:
#   --windowed   : เปิดแบบมีแถบหัวหน้าต่าง/ปุ่มกากบาท X + เห็น Taskbar (สะดวกตอนดีบัก)
#   --local-only : จำกัดเฉพาะ 127.0.0.1
```
- **แท็บ 1 `ตรวจนับดอกไม้` (Zero-Scroll พอดีจอ `800×480` เป๊ะ + ล็อก Dark Mode 3 ชั้น):**
  - **ฝั่งซ้าย:** กรอบภาพสลับอัตโนมัติ (ก่อนนับเป็นกล้อง/อัปโหลด → กดนับแล้วสลับเป็นภาพตีกรอบ YOLO ชัดเต็มตา พร้อมปุ่ม **`ถาดใหม่ / ล้างภาพ`** และ **`ดูภาพต้นฉบับ`**)
  - **ฝั่งขวา:** แถบสถานะ 1 บรรทัด (รุ่นโมเดล + Focus Meter + Latency) → การ์ด KPI 3 ใบ (**รวมทั้งหมด / ดอกดี / ดอกเสีย**) → รายการคลาสที่พบ (`ID 1..10`) กว้างเต็ม 100% → ปุ่มใหญ่ 2 ปุ่ม (**`1. นับดอกไม้`** / **`2. ส่งผล API`**)
  - **หน้าต่าง Popup ยืนยันก่อนส่ง API:** เมื่อแตะ `2. ส่งผล API` จะขึ้นหน้าต่างสรุปยอดรวม/ดี/เสีย/รายคลาส และปลายทาง API พร้อมปุ่ม **`ยกเลิก`** / **`ยืนยันส่ง API เลย`** และเตือนอัตโนมัติหากกดส่งถาดเดิมซ้ำ!
- **แท็บ 2 `รายละเอียด & ประวัติ`:** 3 Sub-Tabs สะอาดตา — ตารางสรุปรายสายพันธุ์พร้อมแถบสี (`%`), ประวัติการส่ง API ล่าสุด 25 รายการ + ปุ่ม **`ดาวน์โหลด CSV`**, และ JSON Payload ล่าสุด
- **แท็บ 3 `โมเดล & ตั้งค่า` (จัดการผ่านคอมพ์/มือถือในวงแลนได้ทันที!):**
  - **LAN Management Console:** เปิดเบราว์เซอร์จากคอมพ์หรือมือถือในวง Wi-Fi/LAN เดียวกันที่ **`http://<IP-ของ-Pi5>:7860`** (หรือ `http://<hostname>.local:7860`) — แถบด้านบนแสดง URL, **พื้นที่ MicroSD คงเหลือ**, **อุณหภูมิ CPU**, และช่อง **Admin PIN (`0000`)**
  - **อัปเดตโมเดลผ่านเว็บ (ไม่ต้อง SSH / ไม่ต้องถอด SD Card!):** กรอก PIN `0000` → Sub-Tab `แพ็กเกจ (.zip)` → เลือกไฟล์ **`atflower_rpi5_deploy_<exp_id>.zip`** → กด **`ติดตั้ง (.zip) & รีเฟรชโมเดล`**
  - **ลบโมเดลเก่าคืนพื้นที่ MicroSD:** ดูขนาดแพ็กเกจในรายการ → เลือกแพ็กเกจเก่า → ติ๊ก **`ยืนยันการลบแพ็กเกจที่เลือกอย่างถาวร`** → กด **`ลบโมเดลเก่า`**
- **แท็บ 4 `ระบบ & ปิดเครื่อง` (ใช้งานด้วยนิ้ว 100% ไม่ต้องเสียบคีย์บอร์ด — มี Popup ยืนยันป้องกันมือลั่นทุกปุ่ม!):**
  - **`ออกจากหน้าจอเต็ม (ไป Desktop)`**: ปิดเฉพาะหน้าต่าง Chromium Kiosk เพื่อกลับไปใช้งาน Desktop / Wi-Fi / Terminal (บริการ AI ยังรันเบื้องหลัง และแตะไอคอน **`ATFlower Kiosk`** บนหน้า Desktop เพื่อเปิดเต็มจอกลับมาได้ทุกเมื่อ)
  - **`รีสตาร์ตเครื่อง (Reboot)`** และ **`ปิดเครื่องปลอดภัย (Shutdown)`**: บันทึกข้อมูลลง MicroSD Card อย่างสมบูรณ์ก่อนดับไฟ — รอจนไฟสีเขียวบนบอร์ด Pi 5 ดับสนิทก่อนถอดปลั๊ก USB-C!

### โหมด B: Lightweight OpenCV HUD (สำหรับทดสอบกล้อง/FPS สดแบบเบาสุด)
```bash
~/atflower_device/app/.venv/bin/python ~/atflower_device/app/edge_rpi5/flower_counter_rpi5.py \
  --auto-model ~/atflower_device/models \
  --source 0 --width 1280 --height 720 --fullscreen
```
*(เพิ่ม `--api-url https://your-api/v1/counts` เพื่อกดปุ่ม `s` ส่งผลนับไป API จากหน้าต่าง OpenCV ได้ด้วย; กด `q` เพื่อออก)*

---

## 8. การเปิดทำงานอัตโนมัติเมื่อเสียบปลั๊กไฟ (Turnkey Autostart on Boot)

เมื่อทดสอบโหมด A ด้วยมือผ่านแล้ว ให้ตั้งค่าเปิดอัตโนมัติ 2 ขั้นตอน:
```bash
# 1. ตั้ง Raspberry Pi OS ให้เข้าหน้า Desktop อัตโนมัติ (System Options -> Boot / Auto Login -> Desktop Autologin)
sudo raspi-config

# 2. ติดตั้งระบบเปิดอัตโนมัติ 2 ชั้น (systemd Service เปิด 0.0.0.0:7860 + Chromium Kiosk 800x480)
cd ~/atflower_device/app
bash edge_rpi5/install_autostart_rpi5.sh          # ค่าเริ่มต้นเปิด LAN 0.0.0.0:7860 (หรือเติม --local-only)

# 3. รีบูตเพื่อทดสอบการเปิดเครื่องจริง!
sudo reboot
```

### คำสั่งควบคุม & ซ่อมบำรุงประจำวัน
| งานที่ต้องการทำ | คำสั่ง |
|---|---|
| ตรวจสถานะบริการ UI | `sudo systemctl status atflower-ui` |
| ดู Log สดแบบเรียลไทม์ | `journalctl -u atflower-ui -f` |
| อัปเดตโค้ดใหม่จาก GitHub (`git pull`) | `cd ~/atflower_device/app && git pull origin main && sudo systemctl restart atflower-ui` |
| อัปเดต/ลบโมเดล `.zip` จากคอมพ์ในวงแลน | เปิด `http://<IP-ของ-Pi5>:7860` → แท็บ `⚙️ โมเดล & ตั้งค่า` → กรอก Admin PIN `0000` |
| ออกจากหน้าจอ Kiosk ชั่วคราว | กด `Alt+F4` หรือ `Ctrl+W` บนคีย์บอร์ด (หรือเข้าผ่าน SSH) |
| ปิดโหมดเปิดอัตโนมัติ (Uninstall) | `bash ~/atflower_device/app/edge_rpi5/install_autostart_rpi5.sh --uninstall` |
| ตรวจสุขภาพเครื่องทั้ง 10 รายการ | `bash ~/atflower_device/app/edge_rpi5/health_check_rpi5.sh` |

---

## 9. การเชื่อมระบบรับซื้อผ่าน API Dispatch

1. บนหน้าจอสัมผัส 7" หรือเบราว์เซอร์ในวงแลน (`http://<IP-ของ-Pi5>:7860`) แตะแท็บ **`⚙️ โมเดล & ตั้งค่า`** → กรอก **Admin PIN (`0000`)** → กรอก **`API URL`**, HTTP Method (`POST`/`PUT`), `Auth Header Name`, `API Key / Bearer Token`, และ `Device ID` → กด **`💾 บันทึกการตั้งค่า`** (เก็บลง `~/atflower_device/config/api_settings.json`, `chmod 600`) และกด **`🧪 ทดสอบ API`**
2. ทุกครั้งที่กด **`📤 2. ส่งผล API`** → ยืนยันในหน้าต่าง Popup ระบบจะส่ง JSON ที่มีเฉพาะคลาสที่ใช้งานจริง `ID 1..10` (ข้าม `0: background` เสมอ) พร้อม `good_count`, `bad_count`, `good_pct`, `bad_pct`, และคะแนน `focus_sharpness` และจะเขียนประวัติสำรองลง **`~/atflower_device/logs/dispatch_log.csv`** พร้อมแสดงย้อนหลัง 25 รายการในแท็บ **`📊 รายละเอียด & ประวัติ`** เสมอแม้ Wi-Fi ขัดข้อง!

---

## 10. Troubleshooting Matrix (วิธีแก้ปัญหาที่พบบ่อยบน Pi 5 + AI HAT+ 2)

| อาการที่พบ | สาเหตุ | วิธีแก้ไข |
|---|---|---|
| `HAILO_OUT_OF_PHYSICAL_DEVICES` | บริการอื่น (เช่น `hailo-ollama` สำหรับ LLM) จอง `/dev/hailo0` อยู่ | รัน `sudo systemctl disable --now hailo-ollama` แล้วรีสตาร์ต `atflower-ui` |
| `ModuleNotFoundError: No module named 'hailo_platform'` | `.venv` ไม่ได้สร้างด้วย `--system-site-packages` หรือยังไม่ได้ลง `hailo-h10-all` | รัน `bash edge_rpi5/setup_rpi5.sh` ซ้ำ (สคริปต์จะสร้าง `.venv` ใหม่ให้ถูกต้องอัตโนมัติ) |
| `dpkg` แจ้งแพ็กเกจชนกันตอนลง `hailo-h10-all` | มี `hailo-all` (ของ Hailo-8/8L) ค้างอยู่ในเครื่อง | รัน `sudo apt purge -y hailo-all && sudo apt autoremove -y && sudo apt install -y dkms hailo-h10-all && sudo reboot` |
| `.hef` โหลดไม่ขึ้น / Parser Error | คอมไพล์ `.hef` ด้วย DFC คนละเวอร์ชันกับ `hailortcli --version` บน Pi 5 (หรือเผลอใช้ DFC v3.x) | เช็ก `hailortcli --version` บน Pi 5 แล้วใช้ DFC `5.x` เลขเดียวกันคอมไพล์ใหม่ใน Colab Cell `8.1` |
| ยังไม่ได้โหลด DFC v5.x `.whl` | ยังไม่มีไฟล์ `.hef` ใน `models/` | เลือก **`NCNN Pi5`** จาก Dropdown บนจอ 7" ได้เลยทันที (เร็วกว่า ONNX 2.5–3×) |
| PCIe หลุด / กล้อง USB ค้าง / `vcgencmd get_throttled` ไม่ใช่ `0x0` | ไฟเลี้ยงไม่พอหรือความร้อนสูงเมื่อต่อ AI HAT+ 2 + กล้อง + จอพร้อมกัน | เปลี่ยนใช้ Adapter แท้ **27W (5V/5A)** และติดตั้ง **Raspberry Pi Active Cooler** |
| ภาพจากกล้อง ZW LRCP FHD เบลอ / นับพลาด | เลนส์ Manual Focus คลาดเคลื่อนหรือแสงน้อยเกินไป | หมุนวงแหวนเลนส์ดูค่า Focus Meter จนขึ้น **`SHARP (>= 120)`** และจัดแสงบนถาดให้สม่ำเสมอ |

# คู่มือแปลง `.onnx` & `.hef` และนำไปใช้งานบน Raspberry Pi 5 + AI HAT+ (Hailo NPU)

---

## 1. ไฟล์ที่ Pipeline สร้างให้ใน `<DRIVE_ROOT>/04_exports/<experiment_id>/`

หลังรัน Stage 4 (`atflower export` หรือ Cell 7 ใน Colab) จะได้โครงสร้างแยกครบทั้ง 3 เวอร์ชัน:

```text
04_exports/flower_count_v1/
├── yolov8/
│   ├── yolov8.onnx                  # Static 640x640, opset=12, dynamic=False
│   ├── yolov8_hailo8.hef            # คอมไพล์สำหรับ Hailo-8 (26 TOPS) หรือ hailo8l (13 TOPS)
│   ├── yolov8_hailo8.alls           # Hailo optimization script เฉพาะเวอร์ชัน
│   ├── metadata.yaml                # 10 คลาสตาม configs/classes.txt + recommended_hailo_int8_conf
│   └── parity_report.json           # ผลตรวจสอบความถูกต้องผ่าน ONNXRuntime
├── yolo11/
│   ├── yolo11.onnx
│   ├── yolo11_hailo8.hef
│   ├── yolo11_hailo8.alls
│   ├── metadata.yaml
│   └── parity_report.json
├── yolo26/
│   ├── yolo26.onnx                  # Native NMS-free one-to-one head (nms=False)
│   ├── yolo26_hailo8.hef
│   ├── yolo26_hailo8.alls           # บังคับ a8_w8 สำหรับ attention matmul บน Hailo
│   ├── metadata.yaml
│   └── parity_report.json
├── compile_all_hef.sh               # สคริปต์คอมไพล์ทั้ง 3 เวอร์ชันแบบ Offline บน x86 Linux/WSL2
└── deployment_manifest.json         # สรุปพาธ, ค่า conf แนะนำ และสถานะทุกเวอร์ชัน
```

---

## 2. วิธีคอมไพล์ `.hef` ครบทั้ง 3 เวอร์ชัน

### วิธีที่ A: คอมไพล์อัตโนมัติบน Google Colab (แนะนำสำหรับทีม)

1. ลงทะเบียนฟรีที่ [Hailo Developer Zone](https://hailo.ai/developer-zone/software-downloads/) แล้วดาวน์โหลดไฟล์ **`hailo_dataflow_compiler-*.whl`** (x86_64 Linux)
2. อัปโหลดไฟล์ `.whl` ไปวางไว้ที่ `<DRIVE_ROOT>/99_tools/hailo_wheels/` **เพียงครั้งเดียว** (ห้ามอัปโหลดขึ้น GitHub!)
3. เมื่อรัน Cell 7 ใน `01_atflower_train_eval_export.ipynb` ระบบจะ:
   - ตรวจพบ `.whl` ใน Drive อัตโนมัติ
   - สร้าง Isolated Venv (`/content/hailo_dfc_venv`) ด้วย `scripts/install_hailo_dfc_venv.sh` เพื่อไม่ให้แพ็กเกจชนกับ PyTorch/Gradio
   - คอมไพล์ `yolov8`, `yolo11`, `yolo26` เป็น `.hef` ด้วย `format="hailo"` (และ fallback เป็น `edge_rpi5/compile_hef_dfc.py` หากจำเป็น)
   - บันทึกไฟล์ `.hef` ลง `<DRIVE_ROOT>/04_exports/` ทันที

### วิธีที่ B: คอมไพล์บนเครื่อง x86_64 Linux / WSL2 ของคุณเอง

```bash
# 1. สร้าง isolated DFC venv
bash scripts/install_hailo_dfc_venv.sh /path/to/hailo_dataflow_compiler-*.whl ./hailo_dfc_venv
source ./hailo_dfc_venv/bin/activate

# 2. รันสคริปต์ที่ Pipeline สร้างไว้ให้ (คอมไพล์ครบทั้ง 3 เวอร์ชัน)
bash exports/flower_count_v1/compile_all_hef.sh ./data/prepared/hailo_calib hailo8
```

*(เปลี่ยน `hailo8` เป็น `hailo8l` หากใช้ AI HAT+ รุ่น 13 TOPS)*

---

## 3. การนำไปใช้งานบน Raspberry Pi 5 + AI HAT+

### ขั้นที่ 1: ติดตั้งไดรเวอร์ HailoRT บน Raspberry Pi OS (64-bit Bookworm+)

```bash
sudo apt update
sudo apt install -y hailo-all
sudo reboot

# ตรวจสอบว่ามองเห็นชิป Hailo NPU แล้ว
hailortcli fw-control identify
ls -la /dev/hailo0
```

### ขั้นที่ 2: คัดลอกไฟล์โมเดลและรันนับดอกไม้ 10 คลาส

คัดลอกโฟลเดอร์รุ่นที่เลือก (เช่น `yolo11/` ที่มี `yolo11_hailo8.hef` และ `metadata.yaml`) ไปยัง Raspberry Pi 5 แล้วรัน:

```bash
python3 edge_rpi5/flower_counter_rpi5.py \
  --model ./yolo11/yolo11_hailo8.hef \
  --metadata ./yolo11/metadata.yaml \
  --source 0
```

> **หมายเหตุสำคัญเรื่อง INT8 Threshold:**
> `flower_counter_rpi5.py` จะโหลดค่า **`recommended_hailo_int8_conf`** (`best_count_conf - 0.05`) จาก `metadata.yaml` อัตโนมัติ เพื่อชดเชยค่า confidence ที่ลดลงเล็กน้อยจากการทำ INT8 Quantization บน Hailo NPU (โดยเฉพาะรุ่น `YOLO26`)

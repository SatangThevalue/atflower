# คู่มือแปลง `.onnx` & `.hef` และนำไปใช้งานบน Raspberry Pi 5 + AI HAT+ (Hailo NPU)

---

## 1. โครงสร้างไฟล์ Auto-Named Export ใน `<DRIVE_ROOT>/04_exports/<exp_id>/`

หลังรัน Stage 4 (`atflower export` หรือหมวด 8 ใน Colab) ระบบจะสร้างชื่อไฟล์อัตโนมัติที่ระบุรุ่น/ไซส์/รหัสรอบ/ขนาดภาพ/ชิปชัดเจนครบทั้ง 3 เวอร์ชัน เพื่อไม่ให้สับสนเมื่อคัดลอกลง Raspberry Pi 5:

```text
04_exports/<exp_id>/
├── yolov8/
│   ├── atflower_yolov8s_<exp_id>_img640.onnx             # Static 640x640, opset=12, dynamic=False
│   ├── atflower_yolov8s_<exp_id>_img640_hailo8.hef       # คอมไพล์สำหรับ Hailo-8 (26 TOPS) หรือ hailo8l
│   ├── atflower_yolov8s_<exp_id>_hailo8.alls             # Hailo optimization script
│   ├── metadata.yaml                                     # 10 คลาสตาม configs/classes.txt + recommended_hailo_int8_conf
│   └── parity_report.json                                # ผลตรวจสอบ ONNXRuntime
├── yolo11/
│   ├── atflower_yolo11s_<exp_id>_img640.onnx
│   ├── atflower_yolo11s_<exp_id>_img640_hailo8.hef
│   ├── atflower_yolo11s_<exp_id>_hailo8.alls
│   ├── metadata.yaml
│   └── parity_report.json
├── yolo26/
│   ├── atflower_yolo26s_<exp_id>_img640.onnx             # Native NMS-free one-to-one head (nms=False)
│   ├── atflower_yolo26s_<exp_id>_img640_hailo8.hef
│   ├── atflower_yolo26s_<exp_id>_hailo8.alls             # บังคับ a8_w8 สำหรับ attention matmul บน Hailo
│   ├── metadata.yaml
│   └── parity_report.json
├── compile_all_hef.sh                                    # สคริปต์คอมไพล์ครบ 3 รุ่นแบบ Offline บน x86 Linux/WSL2
└── deployment_manifest.json                              # สรุปพาธ, ค่า conf แนะนำ และสถานะทุกเวอร์ชัน
```

---

## 2. วิธีคอมไพล์ `.hef` ครบทั้ง 3 เวอร์ชัน

### วิธีที่ A: คอมไพล์อัตโนมัติบน Google Colab (แนะนำ)
1. ดาวน์โหลด **`hailo_dataflow_compiler-*.whl`** (x86_64 Linux) จาก [Hailo Developer Zone](https://hailo.ai/developer-zone/software-downloads/)
2. วางไว้ใน `<DRIVE_ROOT>/99_tools/hailo_wheels/` ครั้งเดียว (ห้ามอัปขึ้น GitHub!)
3. รันหมวด 8 ใน Notebook 01 ระบบจะสร้าง isolated venv (`/content/hailo_dfc_venv`) ด้วย `scripts/install_hailo_dfc_venv.sh` และคอมไพล์ `.hef` ครบทั้ง 3 รุ่นบันทึกลง `04_exports/<exp_id>/` อัตโนมัติ

### วิธีที่ B: คอมไพล์บนเครื่อง x86_64 Linux / WSL2
```bash
bash scripts/install_hailo_dfc_venv.sh /path/to/hailo_dataflow_compiler-*.whl ./hailo_dfc_venv
source ./hailo_dfc_venv/bin/activate
bash exports/<exp_id>/compile_all_hef.sh ./data/prepared/hailo_calib hailo8
```
*(เปลี่ยน `hailo8` เป็น `hailo8l` หากใช้ AI HAT+ 13 TOPS หรือ `hailo10h` สำหรับ AI HAT+ 2)*

---

## 3. การติดตั้งและรันนับดอกไม้ 10 คลาสบน Raspberry Pi 5 + AI HAT+

```bash
# 1. ติดตั้งไดรเวอร์ HailoRT บน Raspberry Pi OS (64-bit Bookworm+)
sudo apt update && sudo apt install -y hailo-all
sudo reboot

# 2. ตรวจสอบฮาร์ดแวร์ NPU
hailortcli fw-control identify
ls -la /dev/hailo0

# 3. รันนับดอกไม้ 10 คลาส (โหลดคลาส 0..9 และ recommended_hailo_int8_conf จาก metadata.yaml อัตโนมัติ)
python3 edge_rpi5/flower_counter_rpi5.py \
  --model ./yolo11/atflower_yolo11s_<exp_id>_img640_hailo8.hef \
  --metadata ./yolo11/metadata.yaml \
  --source 0
```

> **หมายเหตุเรื่อง INT8 Confidence Offset:** บน Hailo INT8 ค่าความมั่นใจมักลดลง ~0.05 เทียบกับ PyTorch FP32 ระบบจึงคำนวณ `recommended_hailo_int8_conf = best_count_conf - 0.05` เก็บไว้ใน `metadata.yaml` และโหลดใช้งานให้อัตโนมัติ

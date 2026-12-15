# คู่มือแปลง `.onnx` & `.hef` และนำไปใช้งานบน Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H)

> **โปรเจกต์:** การพัฒนาต้นแบบเครื่องตรวจนับและตรวจสอบคุณภาพดอกไม้กินได้เพื่อสนับสนุนกระบวนการรับซื้อด้วยเทคโนโลยีคอมพิวเตอร์วิทัศน์  
> **Project:** *Development of a Prototype Device for Edible Flower Counting and Quality Inspection to Support Purchasing Processes Using Computer Vision*

---

## 0. สเปกฮาร์ดแวร์ต้นแบบที่ติดตั้งจริง (Target Edge Hardware)

| ส่วนประกอบ | รายละเอียด |
|---|---|
| **บอร์ดประมวลผล** | Raspberry Pi 5 |
| **ตัวเร่งความเร็ว AI** | **Raspberry Pi AI HAT+ 2** — ชิป NPU **Hailo-10H** ประสิทธิภาพ **40 TOPS (INT4)** พร้อม **RAM 8GB บนบอร์ด** (ติดตั้งซ้อนบน Pi 5 ผ่านพอร์ต PCIe เรียบร้อยแล้ว) |
| **กล้อง** | **ZW LRCP FHD Camera** (กล้องเลนส์ปรับโฟกัส Manual เชื่อมต่อผ่านพอร์ต USB) |
| **หน้าจอแสดงผล** | **จอสัมผัส 7 นิ้ว (7-inch DSI Touchscreen Display)** |
| **หน่วยความจำหลัก** | MicroSD Card |

- ค่าเริ่มต้นของโปรเจกต์ใน `configs/pipeline.yaml` และ Colab Notebook ตั้งค่า `TARGET_HW_ARCH = "hailo10h"` ไว้ให้พร้อมแล้ว (ยังเลือกสลับเป็น `hailo8` หรือ `hailo8l` ได้หากใช้บอร์ดรุ่นอื่น)

---

## 1. โครงสร้างไฟล์ Auto-Named Export ใน `<DRIVE_ROOT>/04_exports/<exp_id>/`

หลังรัน Stage 4 (`atflower export` หรือหมวด 8 ใน Colab) ระบบจะสร้างชื่อไฟล์อัตโนมัติที่ระบุรุ่น/ไซส์/รหัสรอบ/ขนาดภาพ/ชิปชัดเจนครบทั้ง 3 เวอร์ชัน เพื่อไม่ให้สับสนเมื่อคัดลอกลง Raspberry Pi 5:

```text
04_exports/<exp_id>/
├── yolov8/
│   ├── atflower_yolov8s_<exp_id>_img640.onnx               # Static 640x640, opset=12, dynamic=False
│   ├── atflower_yolov8s_<exp_id>_img640_hailo10h.hef       # คอมไพล์สำหรับ AI HAT+ 2 (Hailo-10H 40 TOPS)
│   ├── atflower_yolov8s_<exp_id>_hailo10h.alls             # Hailo optimization script
│   ├── metadata.yaml                                       # nc=11 (0: background + 1..10 ดอกไม้) + recommended_hailo_int8_conf
│   └── parity_report.json                                  # ผลตรวจสอบ ONNXRuntime
├── yolo11/
│   ├── atflower_yolo11s_<exp_id>_img640.onnx
│   ├── atflower_yolo11s_<exp_id>_img640_hailo10h.hef
│   ├── atflower_yolo11s_<exp_id>_hailo10h.alls
│   ├── metadata.yaml
│   └── parity_report.json
├── yolo26/
│   ├── atflower_yolo26s_<exp_id>_img640.onnx               # Native NMS-free one-to-one head (nms=False)
│   ├── atflower_yolo26s_<exp_id>_img640_hailo10h.hef
│   ├── atflower_yolo26s_<exp_id>_hailo10h.alls             # บังคับ a8_w8 สำหรับ attention matmul บน Hailo
│   ├── metadata.yaml
│   └── parity_report.json
├── compile_all_hef.sh                                      # สคริปต์คอมไพล์ครบ 3 รุ่นแบบ Offline บน x86 Linux/WSL2
└── deployment_manifest.json                                # สรุปพาธ, ค่า conf แนะนำ และสถานะทุกเวอร์ชัน
```

---

## 2. วิธีคอมไพล์ `.hef` ครบทั้ง 3 เวอร์ชัน

### วิธีที่ A: คอมไพล์อัตโนมัติบน Google Colab (แนะนำ)
1. ดาวน์โหลด **`hailo_dataflow_compiler-*.whl`** (x86_64 Linux, รุ่นที่รองรับ `hailo10h`) จาก [Hailo Developer Zone](https://hailo.ai/developer-zone/software-downloads/)
2. วางไว้ใน `<DRIVE_ROOT>/99_tools/hailo_wheels/` ครั้งเดียว (ห้ามอัปขึ้น GitHub!)
3. รันหมวด 8 ใน Notebook 01 (โดยตั้ง `TARGET_HW_ARCH = "hailo10h"`) ระบบจะสร้าง isolated venv (`/content/hailo_dfc_venv`) ด้วย `scripts/install_hailo_dfc_venv.sh` และคอมไพล์ `.hef` ครบทั้ง 3 รุ่นบันทึกลง `04_exports/<exp_id>/` อัตโนมัติ

### วิธีที่ B: คอมไพล์บนเครื่อง x86_64 Linux / WSL2
```bash
bash scripts/install_hailo_dfc_venv.sh /path/to/hailo_dataflow_compiler-*.whl ./hailo_dfc_venv
source ./hailo_dfc_venv/bin/activate
bash exports/<exp_id>/compile_all_hef.sh ./data/prepared/hailo_calib hailo10h
```
*(เปลี่ยน `hailo10h` เป็น `hailo8` สำหรับ AI HAT+ 26 TOPS หรือ `hailo8l` สำหรับ 13 TOPS ได้ตามต้องการ)*

---

## 3. การติดตั้งและรันนับดอกไม้บน Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H)

```bash
# 1. ตรวจสอบฮาร์ดแวร์ AI HAT+ 2 (Hailo-10H ผ่าน PCIe) และกล้อง USB (ZW LRCP FHD)
hailortcli fw-control identify
ls -la /dev/hailo0 /dev/video*

# 2. รันนับดอกไม้กินได้ (โหลดคลาส 0..10 และ recommended_hailo_int8_conf จาก metadata.yaml อัตโนมัติ)
python3 edge_rpi5/flower_counter_rpi5.py \
  --model ./yolo11/atflower_yolo11s_<exp_id>_img640_hailo10h.hef \
  --metadata ./yolo11/metadata.yaml \
  --source 0 --width 1280 --height 720 --fullscreen

# 3. หรือเปิดโหมดจอสัมผัส 7 นิ้ว (800x480 Kiosk UI พร้อมปุ่มส่งผลไปที่ API & แท็บ Settings)
bash edge_rpi5/launch_kiosk_7inch.sh <exp_id> 7860
```

> **หมายเหตุสำหรับกล้อง ZW LRCP FHD & จอสัมผัส 7" DSI:**
> - ปรับโฟกัสเลนส์ Manual ของกล้อง ZW LRCP FHD ให้คมชัดที่ระยะถาดรับซื้อดอกไม้ก่อนเริ่มนับจริง (เนื่องจากใช้โฟกัส Manual จึงควรล็อกระยะกล้องกับถาดให้คงที่)
> - บน Hailo INT8 ค่าความมั่นใจมักลดลง ~0.05 เทียบกับ PyTorch FP32 ระบบจึงคำนวณ `recommended_hailo_int8_conf = best_count_conf - 0.05` เก็บไว้ใน `metadata.yaml` และโหลดใช้งานให้อัตโนมัติ (ข้ามคลาส `0: background` โดยอัตโนมัติ)

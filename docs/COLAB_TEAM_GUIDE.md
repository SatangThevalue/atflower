# คู่มือทีมสำหรับใช้งาน Google Colab & Shared Google Drive (ATFlower)

คู่มือฉบับปฏิบัติจริงสำหรับสมาชิกในทีมทุกคนตั้งแต่รับลิงก์แชร์ Google Drive ทาง Gmail จนถึงรันเทรน 3 เวอร์ชัน ตรวจกราฟสุขภาพข้อมูล และเปิด Gradio UI

---

## 1. โฟลเดอร์ Shared Google Drive กลางของทีม

- **URL เริ่มต้นที่ฝังไว้ในโปรเจคแล้ว:** `https://drive.google.com/drive/u/0/folders/1LxrgSMJw82J2oMK3GpkX1j2kxwKOn0I0` *(เปลี่ยนเป็น URL/Folder ID อื่นได้ตลอดใน Cell 1 ของ Colab)*
- **โครงสร้างโฟลเดอร์มาตรฐานใต้ Shared Drive:**

```text
Shared Google Drive Folder (1LxrgSMJw82J2oMK3GpkX1j2kxwKOn0I0)/
├── 01_raw_processed/                  <-- อัปโหลด 10 โฟลเดอร์ Label Studio วางตรงนี้ (มีหรือไม่มีช่องว่าง/เครื่องหมาย `:` ก็ได้)
├── 02_prepared_dataset/               <-- เก็บ `atflower_prepared_bundle.tar` (ไฟล์เดียวเร็ว 15-30x!) + `diagnostics/` + manifests
├── 03_runs/
│   ├── _TEAM_EXPERIMENTS_LEDGER.csv   <-- ทะเบียนกลางบันทึกอัตโนมัติว่าใครรันรอบไหน เมื่อไหร่ โมเดลไหนชนะ
│   └── exp_<timestamp>_<scale>_<hw>_<user>_<hash6>/
│       ├── yolov8/weights/atflower_yolov8s_<exp_id>_best.pt
│       ├── yolo11/weights/atflower_yolo11s_<exp_id>_best.pt
│       └── yolo26/weights/atflower_yolo26s_<exp_id>_best.pt
├── 04_exports/
│   └── <exp_id>/                      <-- เก็บไฟล์ .onnx + _ncnn_model/ + .hef + .alls + compile_all_hef.sh (Relative) + atflower_rpi5_deploy_<exp_id>.zip
├── 05_reports/
│   └── <exp_id>/                      <-- ตารางเทียบ 3 รุ่น, กราฟ MAE/mAP, กราฟ pretrain_diagnostics/, และ debug.log
└── 99_tools/
    └── hailo_wheels/                  <-- วางไฟล์ hailo_dataflow_compiler-5.x-*.whl (สำหรับ Hailo-10H) ครั้งเดียวใช้ได้ทั้งทีม
```

---

## 2. การแชร์สิทธิ์ให้เพื่อนร่วมทีมผ่าน Gmail

1. เจ้าของโฟลเดอร์คลิกขวาที่โฟลเดอร์แชร์ -> **Share** -> เพิ่มอีเมล **Gmail** ของเพื่อนร่วมทีม (คงสถานะ **Restricted**):
   - **Editor**: สำหรับคนที่จะรัน Prepare / Train / Export บน Colab
   - **Viewer**: สำหรับคนที่จะเปิด Gradio UI ทดสอบโมเดลอย่างเดียว
2. เพื่อนร่วมทีม **ไม่ต้องสร้าง Shortcut เอง**: เมื่อรันหมวด 3 ใน Colab ระบบ `drive_resolver.py` จะขอสิทธิ์ Google Auth 1 ครั้ง แล้วสร้าง Shortcut เข้า `MyDrive` และ Mount ผ่าน `/content/drive/MyDrive/.shortcut-targets-by-id/<FOLDER_ID>` ให้โดยอัตโนมัติ!

---

## 3. ขั้นตอนรันเทรน 3 เวอร์ชัน + Export `.onnx` & `.hef` (Notebook 01)

คลิกเปิดได้ทันที (Public Repo ไม่ต้องใส่ Token):
- https://colab.research.google.com/github/SatangThevalue/atflower/blob/main/notebooks/01_atflower_train_eval_export.ipynb

1. เปิด **Runtime -> Change runtime type -> T4 GPU** (หรือ L4 / A100)
2. เปิดแถบ **สารบัญ (Table of Contents)** ด้านซ้ายของ Colab เพื่อดูครบทั้ง **8 หมวด**
3. ใน **หมวด 1** เลือกไซส์โมเดลที่ต้องการใน `MODEL_SCALE` (**`s`** = Small, **`m`** = Medium, **`l`** = Large) — ส่วน `OPERATOR_NAME`, `CUSTOM_EXPERIMENT_ID`, และ `DAGSHUB_TOKEN` สามารถตั้งใน **Colab Secrets** ครั้งเดียวเพื่อให้ดึงมาใช้อัตโนมัติ (ลิงก์ดูผล MLflow ออนไลน์: [https://dagshub.com/SatangThevalue/ATFlower.mlflow](https://dagshub.com/SatangThevalue/ATFlower.mlflow) | DagsHub Project: [https://dagshub.com/SatangThevalue/ATFlower](https://dagshub.com/SatangThevalue/ATFlower))
4. รันเรียง **หมวด 1 -> หมวด 5** แล้ว **ตรวจกราฟวิเคราะห์ทั้ง 4 ชุดและ Health Scorecard 8 ข้อในหมวด 5** ให้มั่นใจว่าไม่มี `FAIL`
5. รัน **หมวด 6 (Train) -> หมวด 7 (Evaluate) -> หมวด 8 (Export `.onnx` & `.hef` สำหรับ `hailo10h`)**

> **ข้อแนะนำเรื่องไซส์โมเดล `s`, `m`, `l` บน Colab GPU:**
> - **`s` (`yolov8s` / `yolo11s` / `yolo26s`):** เทรนเร็วสุดบน T4 (`batch=16`), เหมาะทำ Baseline และทดสอบงาน Real-time
> - **`m` (`yolov8m` / `yolo11m` / `yolo26m`):** สมดุลที่สุดสำหรับ AI HAT+ 2 (Hailo-10H 40 TOPS + RAM 8GB)
> - **`l` (`yolov8l` / `yolo11l` / `yolo26l`):** ความแม่นยำสูงสุดในการแยกรอยช้ำ `*_good` vs `*_bad` (บน T4 15GB หาก VRAM ตึงสามารถลด `batch` เป็น `8` ใน `configs/pipeline.yaml` หรือใช้ Colab L4/A100 ได้ทันที)

### กรณีพิเศษที่พบบ่อย
- **Colab ตัดการเชื่อมต่อกลางคัน:** เปิด Runtime ใหม่ -> เปลี่ยน `EXPERIMENT_ID_MODE = "resume_latest"` ในหมวด 1 -> กดรันหมวด 1–6 ซ้ำ ระบบจะข้ามรุ่นที่เทรนเสร็จแล้วและ **Resume ต่อจาก `last.pt`** ทันที!
- **ต้องการดู Debug Logs เชิงลึก:** เปลี่ยน `LOG_LEVEL = "DEBUG"` ในหมวด 1 (หรือเปิดอ่านไฟล์ `05_reports/<exp_id>/atflower_<exp_id>_debug.log` บน Drive ซึ่งเก็บระดับ `DEBUG` ไว้ให้เสมอแม้หน้าจอจะเป็น `INFO`)
- **ต้องการ Re-Export / คอมไพล์ `.hef` & `.zip` ใหม่โดยไม่ต้องเทรนซ้ำ:** เปิด Notebook 01 แล้วรันเฉพาะ **Cell `1.1` → `2.1` → `3.1` → `8.0` → `8.1`** (สามารถติ๊ก `UPLOAD_HAILO_WHEEL = True` ใน Cell `8.0` เพื่ออัปโหลดไฟล์ DFC v5.x `.whl` ขึ้น `99_tools/hailo_wheels/` ได้เลยจากหน้า Colab!)
- **อัปโหลดภาพเพิ่มใน `01_raw_processed/`:** ติ๊ก `FORCE_REPREPARE = True` ในหมวด 1 เพื่อให้ระบบคำนวณ Auto-Augment และสร้างชุด `02_prepared_dataset/` ใหม่

---

## 4. ขั้นตอนเปิด Gradio Inspection UI (Notebook 02)

คลิกเปิดได้ทันที:
- https://colab.research.google.com/github/SatangThevalue/atflower/blob/main/notebooks/02_atflower_gradio_ui.ipynb

1. ปล่อย `EXPERIMENT_ID = "LATEST"` เพื่อดึงรอบล่าสุดอัตโนมัติ (หรือดูชื่อรอบเก่าจากตาราง `_TEAM_EXPERIMENTS_LEDGER.csv` ในหมวด 2)
2. รันเรียง **หมวด 1 -> หมวด 4** -> กดลิงก์ **`https://xxxx.gradio.live`** เพื่อทดสอบโหมด **`full_inspector` (6 แท็บครบ: Flower Inspection & Dispatch, Image/Batch, Configurable Video/RTSP, Live Camera ZW LRCP FHD, Compare 3 Versions, และ Settings API URL)** หรือสลับเป็นโหมด **`kiosk_7inch` (`800×480 px`)** สำหรับจำลองจอสัมผัส 7 นิ้วบน Raspberry Pi 5!

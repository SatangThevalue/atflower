# คู่มือทีมสำหรับใช้งาน Google Colab & Shared Google Drive ผ่าน `Folder ID`

คู่มือนี้อธิบายวิธีเตรียมโฟลเดอร์ Google Drive กลาง แชร์ให้เพื่อนร่วมทีมผ่าน **Gmail** และนำ URL / `Folder ID` ไปใช้งานใน Google Colab ได้ทันทีทั้งเจ้าของโฟลเดอร์และเพื่อนร่วมทีม

---

## 1. โครงสร้างโฟลเดอร์มาตรฐานบน Shared Google Drive

ให้หัวหน้าทีมสร้างโฟลเดอร์หลัก 1 โฟลเดอร์บน Google Drive (เช่นชื่อ `ATFlower_Shared_Workspace`) และอัปโหลดข้อมูลดิบลงใน `01_raw_processed/`:

```text
ATFlower_Shared_Workspace/              <-- คัดลอก URL หรือ Folder ID ของโฟลเดอร์นี้!
├── 01_raw_processed/                   <-- อัปโหลด 10 โฟลเดอร์จาก data/processed/ วางตรงนี้
│   ├── 1_ marigold_good/
│   ├── 2_ marigold_bad/
│   ├── ...
│   └── 10_ pansy_bad/
├── 02_prepared_dataset/                <-- Pipeline สร้างให้อัตโนมัติ (data.yaml + hailo_calib/)
├── 03_runs/                            <-- Pipeline บันทึก weights (best.pt / last.pt) อัตโนมัติ
├── 04_exports/                         <-- Pipeline บันทึก .onnx + .hef ทั้ง 3 เวอร์ชันอัตโนมัติ
├── 05_reports/                         <-- ตารางเทียบ 3 เวอร์ชัน & กราฟ MAE/mAP
└── 99_tools/
    └── hailo_wheels/                   <-- (ถ้าต้องการคอมไพล์ .hef บน Colab) วาง hailo_dataflow_compiler-*.whl ตรงนี้
```

---

## 2. วิธีแชร์โฟลเดอร์ให้เพื่อนร่วมทีมผ่าน Gmail และหา `Folder ID`

1. คลิกขวาที่โฟลเดอร์ `ATFlower_Shared_Workspace` บน Google Drive -> เลือก **Share (แชร์)**
2. ช่อง **Add people and groups** พิมพ์อีเมล **Gmail** ของเพื่อนร่วมทีม:
   - เลือกสิทธิ์ **Editor** สำหรับผู้ที่ต้องรันเทรน / เตรียมข้อมูล / Export โมเดล
   - เลือกสิทธิ์ **Viewer** สำหรับผู้ที่เปิดดูรายงานหรือเปิด Gradio UI ทดสอบโมเดลอย่างเดียว
   - คงค่า General access เป็น **Restricted** (เพื่อความปลอดภัยของข้อมูลลูกค้า)
3. กด **Copy link** จะได้ URL รูปแบบ:
   ```text
   https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz123456?usp=sharing
   ```
   *(ส่วน `1AbCdEfGhIjKlMnOpQrStUvWxYz123456` คือ **Folder ID** — คุณสามารถวางทั้ง URL เต็มหรือเฉพาะ Folder ID ลงใน Colab ได้ทั้งคู่!)*

---

## 3. วิธีรันเทรน 3 เวอร์ชัน + Export `.onnx` & `.hef` บน Colab

1. เปิดไฟล์ `notebooks/01_atflower_train_eval_export.ipynb` บน Google Colab (เลือก Runtime -> Change runtime type -> **T4 GPU / L4 GPU / A100**)
2. ใน **Cell 1** กรอก:
   - `GITHUB_REPO_URL`: ลิงก์ GitHub Repo ของทีม
   - `DRIVE_FOLDER_URL_OR_ID`: วาง URL หรือ `Folder ID` ที่แชร์ทาง Gmail
   - `EXPERIMENT_ID`: เช่น `flower_count_v1`
   - `TARGET_HW_ARCH`: `hailo8` (26 TOPS) หรือ `hailo8l` (13 TOPS)
3. กดรันทีละ Cell (Cell 1 -> Cell 7):
   - **Cell 3 (`resolve_shared_drive_root`)**:
     - หากคุณเป็น **เจ้าของโฟลเดอร์** ระบบจะหา path จริงใน `MyDrive` ให้โดยอัตโนมัติ
     - หากคุณเป็น **เพื่อนร่วมทีมที่ได้รับแชร์ผ่าน Gmail** ระบบจะขอสิทธิ์ Google auth 1 ครั้ง แล้วสร้าง Shortcut (`atflower_shared_workspace`) เข้า `MyDrive` ของคุณและ Mount ผ่าน `/content/drive/MyDrive/.shortcut-targets-by-id/<FOLDER_ID>` ให้อัตโนมัติ!
   - **กรณี Colab ตัดการเชื่อมต่อกลางคัน**: แค่เปิด Runtime ใหม่แล้วรัน Cell 1–5 ซ้ำ ระบบจะ **ข้ามเวอร์ชันที่เทรนเสร็จแล้ว** และ **Resume จาก `last.pt`** ต่อทันที!

---

## 4. วิธีเปิด Gradio Inspection UI บน Colab

1. เปิดไฟล์ `notebooks/02_atflower_gradio_ui.ipynb` บน Google Colab
2. วาง `GITHUB_REPO_URL`, `DRIVE_FOLDER_URL_OR_ID` และ `EXPERIMENT_ID`
3. รัน Cell 1–3 -> จะได้ลิงก์ **`https://xxxx.gradio.live`** เพื่อเปิดทดสอบผ่านเว็บเบราว์เซอร์ (รองรับทั้งอัปโหลดภาพ, อัปโหลดวิดีโอ, เปิดกล้อง Webcam, และเทียบ 3 โมเดลพร้อมกัน)

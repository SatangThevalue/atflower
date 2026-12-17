# ATFlower — Project Rules, Governance & Engineering Conditions

> **ชื่อโปรเจกต์ (ภาษาไทย):** การพัฒนาต้นแบบเครื่องตรวจนับและตรวจสอบคุณภาพดอกไม้กินได้เพื่อสนับสนุนกระบวนการรับซื้อด้วยเทคโนโลยีคอมพิวเตอร์วิทัศน์  
> **Project Title (English):** *Development of a Prototype Device for Edible Flower Counting and Quality Inspection to Support Purchasing Processes Using Computer Vision*  
> **ฮาร์ดแวร์ต้นแบบจริง:** Raspberry Pi 5 + **Raspberry Pi AI HAT+ 2** (Hailo-10H 40 TOPS INT4 + 8GB onboard RAM via PCIe) + **ZW LRCP FHD USB Camera** (Manual Focus) + **7-inch DSI Touchscreen Display** + MicroSD Card

เอกสารนี้กำหนด **กฎและเงื่อนไขข้อบังคับ** ของโปรเจค **ATFlower** ที่สมาชิกในทีม (รวมถึง AI Agent) ทุกคนต้องปฏิบัติตามอย่างเคร่งครัด

---

## Rule 1: Strict Authoritative Class Schema (`configs/classes.txt` Only, `nc=11`)

- รายชื่อและลำดับ YOLO Class ID `0..10` ของทั้งโปรเจคต้องอ้างอิงจาก **`configs/classes.txt`** เพียงไฟล์เดียวเท่านั้น (ตัวเลขด้านหน้าตรงกับ YOLO ID เป๊ะ 100%):
  - `0`: `0: background` *(คลาสสงวน/Placeholder สำหรับให้ YOLO ID ของดอกไม้เริ่มที่ `1..10` — ไม่ต้องวาดกรอบ)*
  - `1`: `1: marigold_good`
  - `2`: `2: marigold_bad`
  - `3`: `3: dianthus_good`
  - `4`: `4: dianthus_bad`
  - `5`: `5: beautiful_dianthus_good`
  - `6`: `6: beautiful_dianthus_bad`
  - `7`: `7: persian_violet_good`
  - `8`: `8: persian_violet_bad`
  - `9`: `9: pansy_good`
  - `10`: `10: pansy_bad`
- **เงื่อนไขการ Remap**: โฟลเดอร์ดิบจาก Label Studio ทุกโฟลเดอร์ (เช่น `1_ marigold_good` ที่ใช้ `0: marigold_good` -> ID `1`, และ `10_ pansy_bad` ที่ Label Studio วางไว้บรรทัดแรก -> ID `10`) ต้องถูก Remap ผ่าน `atflower prepare` โดยอิงชื่อคลาสเข้ากับ `configs/classes.txt` เท่านั้น ห้ามคัดลอกไฟล์ `.txt` ดิบมารวมกันโดยตรงเด็ดขาด
- **ห้ามแก้ไฟล์ดิบต้นฉบับ**: โฟลเดอร์ `data/processed/` (หรือ `01_raw_processed/` บน Drive) เป็น **Read-Only Source** ห้ามแก้ไขทับไฟล์เดิม

---

## Rule 2: Code-Only GitHub Policy (Zero-Binary & Zero-Secret Rule)

- GitHub Repository เก็บ **เฉพาะโค้ด, คอนฟิก (`configs/`), คู่มือ (`docs/`), สคริปต์ (`scripts/`), `edge_rpi5/`, `notebooks/`, และ `tests/`** เท่านั้น
- **ห้าม Commit ขึ้น GitHub เด็ดขาด**:
  - โฟลเดอร์ข้อมูลและผลรัน: `data/`, `runs/`, `exports/`, `reports/`, `mlruns/`, `mlartifacts/`
  - ไฟล์โมเดลและแพ็กเกจ: `*.pt`, `*.pth`, `*.onnx`, `*.hef`, `*.har`, `*.whl`
  - ไฟล์สื่อขนาดใหญ่: `*.jpg`, `*.jpeg`, `*.png`, `*.mp4`, `*.avi`, `*.zip` (ยกเว้นแผนภาพเอกสารใน `docs/assets/`)
  - ไฟล์ความลับ: `.env`, `credentials*.json`, `token.json`, `api_settings.json`, `.dvc/config.local`, GitHub PAT (`ghp_*`), `DAGSHUB_TOKEN`, API Keys
  - ไฟล์ใดๆ ที่มีขนาดใหญ่กว่า **5 MB**
- **กฎเหล็ก DagsHub Zero-Images & Zero-Labels Policy**: ห้ามอัปโหลดรูปภาพดอกไม้ (`data/processed/`, `images/`, `hailo_calib/`, `augment_preview_grid.png`, `train_batch*.jpg`, `val_batch*.jpg`) และไฟล์ลาเบล (`labels/*.txt`) ขึ้น **DagsHub** ทั้งทาง **MLflow** และ **DVC** เด็ดขาด — รูปภาพและไฟล์ลาเบลทั้งหมดต้องเก็บเฉพาะบน **Shared Google Drive (Restricted Gmail Team)** เท่านั้น!
- **Mandatory Pre-Push Gate**: ก่อนรัน `git push` ทุกครั้ง ต้องรันคำสั่งตรวจสอบและต้องผ่าน 100%:
  ```bash
  python3 scripts/check_repo_hygiene.py
  ```

---

## Rule 3: Single Dataset Immutability & Fair 3-Version Comparison

- โมเดลทั้ง 3 เวอร์ชัน (`yolov8`, `yolo11`, `yolo26`) ใน `experiment_id` เดียวกันต้องเทรนและประเมินผลบน **`data.yaml` และ `split_manifest.json` ชุดเดียวกัน** ที่มีค่า **`dataset_sha256`** ตรงกัน 100%
- โค้ด `src/atflower/training/engine.py` จะบังคับตรวจสอบ `strict_dataset_hash_match: true` หากพบว่า dataset ถูกแก้ไขหรือเปลี่ยน split ระหว่างการเทรน ระบบจะหยุดแจ้งเตือนทันที
- ห้ามปรับแต่ง hyperparameter แยกเฉพาะเวอร์ชันเพื่อเอื้อผลเปรียบเทียบ ค่า `seed=42`, `imgsz=640`, `epochs`, `augment` ต้องควบคุมผ่าน `configs/pipeline.yaml`

---

## Rule 4: Mandatory Data Quality & Leakage Prevention

- **Duplicate Image Protection**: ภาพที่มีค่า MD5 เหมือนกันต้องผ่าน `dedup_policy` (`keep_most_boxes` เป็นค่าเริ่มต้น เพื่อจัดการ 40 คู่ภาพซ้ำใน `4_ dianthus_bad`) ห้ามปล่อยให้ภาพซ้ำรั่วข้ามระหว่าง `train` และ `val`/`test`
- **Micro-Box Filtering**: กรอบที่เกิดจากการคลิกพลาดขนาดเล็กกว่า `min_bbox_norm_size` (`0.01`) ต้องถูกกรองออกและบันทึกลง `qa_report.json`
- **Colab I/O Optimization**: ภาพต้นฉบับความละเอียดสูง (12MP / 1.71 GB) ต้องถูก Pre-resize ใน `data/prepared/` (`pre_resize_max_side: 1280`) เพื่อความเร็วในการเทรนบน Colab โดยคงพิกัด YOLO normalized `[0, 1]` ไว้ครบถ้วน

---

## Rule 5: Hailo Edge Deployment Compliance (Raspberry Pi 5 + AI HAT+ 2 Hailo-10H)

- ไฟล์ `.onnx` ของทั้ง `yolov8`, `yolo11`, `yolo26` ต้อง Export ด้วยเงื่อนไข:
  - Static input shape (`imgsz=640`, `dynamic=False`, `batch=1`)
  - `opset=12`, `simplify=True`, `nms=False`
  - ผ่าน **Stratified Multi-Species PyTorch vs ONNXRuntime Parity Check** (`max_abs_diff`, `mean_abs_diff`) และบันทึก `parity_report.json`
- การคอมไพล์ **`.hef`** สำหรับ **AI HAT+ 2 (`hailo10h`)** ต้องใช้ **Hailo DFC v5.x** (ตรวจผ่าน `inspect_hailo_dfc_wheel()` ห้ามใช้ DFC v3.x) และสร้าง isolated Python 3.10–3.12 venv ผ่าน `uv` (แก้ปัญหา Colab Python 3.13) ใช้ชุดภาพ INT8 Calibration ที่สุ่มแบบ Stratified ครบทั้ง 10 คลาส (`hailo_calib/`), ใส่ `nms_postprocess(..., classes=11)` สำหรับ `yolov8`/`yolo11`, และกำหนด `quantization_param({*matmul*}, precision_mode=a8_w8)` สำหรับ `yolo26`
- สคริปต์ `compile_all_hef.sh` ต้องใช้ **Relative Paths (`SCRIPT_DIR`) 100%** (ห้ามฝังพาธ `/content/` ของ Colab)
- Stage 4 ต้องสร้าง **ARM64 `NCNN` (`_ncnn_model/`)** (พร้อมรันบน Raspberry Pi 5 ทันทีแม้ยังไม่มี `.whl`) และแพ็กรวมครบทั้ง 3 รุ่นเป็นไฟล์เดียว **`atflower_rpi5_deploy_<exp_id>.zip`** แบบไม่ผูกชื่อผู้ใช้ (แตกใส่ `~/atflower_device/models/` และสลับเลือกทุกรุ่นได้จาก 7-inch `800×480` Kiosk UI)
- ทุกโมเดลที่ Export ต้องบันทึก `best_count_conf` และ `recommended_hailo_int8_conf = max(0.05, best_count_conf - 0.05)` ลงใน `metadata.yaml` และ `deployment_manifest.json`

---

## Rule 6: Shared Google Drive & Team Access Security

- โฟลเดอร์ Shared Google Drive ที่เก็บข้อมูลและน้ำหนักโมเดลต้องตั้งค่าแชร์แบบ **Restricted (เฉพาะ Gmail ของสมาชิกในทีม)** ห้ามตั้ง "Anyone with the link" หากเป็นข้อมูลลูกค้า
  - สิทธิ์ **Editor**: สำหรับสมาชิกที่รันเทรน / ประเมินผล / Export `.onnx` & `.hef`
  - สิทธิ์ **Viewer**: สำหรับสมาชิกหรือลูกค้าที่เปิด Gradio UI เพื่อตรวจสอบผลอย่างเดียว
- ห้ามนำ `GITHUB_TOKEN` หรือ API Keys ใส่ในเซลล์ Notebook โดยตรง ให้ใช้ **Colab Secrets** (เมนูรูปกุญแจด้านซ้ายใน Colab) เสมอ
- ไฟล์ `hailo_dataflow_compiler-*.whl` เก็บไว้ที่ `<DRIVE_ROOT>/99_tools/hailo_wheels/` เท่านั้น ห้ามอัปโหลดขึ้น GitHub

---

## Rule 7: Automatic Multi-User Naming & Team Ledger (Zero Overwrite Policy)

- เมื่อสมาชิกหลายคนใช้งาน Shared Google Drive โฟลเดอร์เดียวกัน (`1LxrgSMJw82J2oMK3GpkX1j2kxwKOn0I0`) ต้องใช้ระบบตั้งชื่ออัตโนมัติใน `src/atflower/naming.py` เพื่อป้องกันการเขียนทับไฟล์ของเพื่อนร่วมทีม:
  - **Experiment ID อัตโนมัติ**: `exp_<YYYYMMDD_HHMMSS>_<scale>_<hw_arch>_<operator>_<hash6>` (เลือกโหมด `auto_new` หรือ `resume_latest` ใน Colab)
  - **ชื่อไฟล์น้ำหนักและโมเดลอัตโนมัติ**:
    - PyTorch: `atflower_<variant>_<exp_id>_best.pt`
    - ONNX: `atflower_<variant>_<exp_id>_img640.onnx`
    - Hailo HEF: `atflower_<variant>_<exp_id>_img640_<hw_arch>.hef`
    - Benchmark: `atflower_benchmark_<exp_id>.csv` และ `.png`
  - **ทะเบียนกลางของทีม**: ระบบบันทึกทุกการรันลง `03_runs/_TEAM_EXPERIMENTS_LEDGER.csv` อัตโนมัติ ห้ามลบทิ้งด้วยมือ

---

## Rule 8: Quality-Safe Auto-Adaptive Augmentation & Pre-Training Health Gate

- **Train-Only Post-Split Rule (Zero Leakage)**: การทำ Offline Augmentation (Layer 2) ต้องเกิด **หลังแบ่ง `train / val / test` และทำเฉพาะ `train` split เท่านั้น** ห้ามแตะต้อง `val` หรือ `test` เด็ดขาด
- **Good vs Bad Color Protection**: งานคัดแยกดอกไม้ `*_good` กับ `*_bad` อาศัยสีกลีบและรอยช้ำเป็นสำคัญ จึงบังคับล็อก **`hsv_h <= 0.008`**, **`hsv_s <= 0.30`**, **`erasing <= 0.15`** และใช้สมมาตร **$D_4$ แท้ (90°/180°/270° + H/V Flip)** เพื่อไม่ให้กรอบ Bounding Box บวมหรือสีเพี้ยนข้ามคลาส
- **Data-Driven Auto Calculation**: ค่าเริ่มต้นต้องเป็น `offline_augment.mode = "auto"` และ `training.augment_preset = "auto"` เพื่อให้ระบบคำนวณ `target_min_per_class` และ Preset จากสถิติจริงของชุดข้อมูล และล็อกค่าที่คำนวณได้ลง `split_manifest.json` + `dataset_sha256` ให้ `YOLOv8`, `YOLO11`, `YOLO26` ใช้เหมือนกัน 100%
- **Mandatory Pre-Training Health Gate**: ก่อนเริ่มเทรนบน Colab ทุกครั้ง ต้องตรวจสอบ **8-Point Health Scorecard** และกราฟวิเคราะห์ทั้ง 4 ชุดในหมวด 5 ของ Notebook (โดยเฉพาะ `augment_preview_grid.png`)

---

## Rule 9: Living Documentation, Colab TOC Standard & GitHub Sync

- **Code & Docs Always in Sync**: ทุกครั้งที่มีการเพิ่มฟีเจอร์ ปรับค่าเริ่มต้น หรือเพิ่มเทคนิคใหม่ในโค้ด **ต้องอัปเดตเอกสารบน GitHub (`README.md`, `docs/*.md`, `PROJECT_RULES.md`, `AGENTS.md`)** ให้ตรงกับโค้ดจริงก่อน `git commit` & `git push` เสมอ
- **Colab Table of Contents (สารบัญ) Standard**: ทุกไฟล์ `.ipynb` ใน `notebooks/` ต้องแบ่งหมวดหมู่ด้วย Markdown Heading `## 1. ...`, `## 2. ...` อย่างเป็นระบบ (เพื่อให้แถบสารบัญด้านซ้ายของ Google Colab แสดงครบทุกขั้นตอน) พร้อมกล่องอธิบายภาษาไทยก่อนทุก Code Cell
- **Pre-Push Verification Gate**: ก่อน Push ขึ้น GitHub ต้องรันครบทั้ง 3 คำสั่งและผ่าน 100%:
  ```bash
  .venv/bin/ruff check --select F,B src/ tests/ scripts/ edge_rpi5/
  .venv/bin/pytest -v tests/
  python3 scripts/check_repo_hygiene.py
  ```

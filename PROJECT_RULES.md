# ATFlower — Project Rules, Governance & Engineering Conditions

เอกสารนี้กำหนด **กฎและเงื่อนไขข้อบังคับ** ของโปรเจค **ATFlower** ที่สมาชิกในทีม (รวมถึง AI Agent) ทุกคนต้องปฏิบัติตามอย่างเคร่งครัด

---

## Rule 1: Strict Authoritative Class Schema (`configs/classes.txt` Only)

- รายชื่อและลำดับ Class ID `0..9` ของทั้งโปรเจคต้องอ้างอิงจาก **`configs/classes.txt`** เพียงไฟล์เดียวเท่านั้น:
  - `0`: `10: pansy_bad`
  - `1`: `1: marigold_good`
  - `2`: `2: marigold_bad`
  - `3`: `3: dianthus_good`
  - `4`: `4: dianthus_bad`
  - `5`: `5: beautiful_dianthus_good`
  - `6`: `6: beautiful_dianthus_bad`
  - `7`: `7: persian_violet_good`
  - `8`: `8: persian_violet_bad`
  - `9`: `9: pansy_good`
- **เงื่อนไขการ Remap**: โฟลเดอร์ดิบจาก Label Studio ที่มี `classes.txt` ไม่ครบ 10 บรรทัด (เช่น `1_ marigold_good` ที่ใช้ ID `0` แทน `0: marigold_good`) ต้องถูก Remap ผ่าน `atflower prepare` โดยอิงชื่อคลาสเข้ากับ `configs/classes.txt` เท่านั้น ห้ามคัดลอกไฟล์ `.txt` ดิบมารวมกันโดยตรงเด็ดขาด
- **ห้ามแก้ไฟล์ดิบต้นฉบับ**: โฟลเดอร์ `data/processed/` (หรือ `01_raw_processed/` บน Drive) เป็น **Read-Only Source** ห้ามแก้ไขทับไฟล์เดิม

---

## Rule 2: Code-Only GitHub Policy (Zero-Binary & Zero-Secret Rule)

- GitHub Repository เก็บ **เฉพาะโค้ด, คอนฟิก (`configs/`), คู่มือ (`docs/`), สคริปต์ (`scripts/`), `edge_rpi5/`, `notebooks/`, และ `tests/`** เท่านั้น
- **ห้าม Commit ขึ้น GitHub เด็ดขาด**:
  - โฟลเดอร์ข้อมูลและผลรัน: `data/`, `runs/`, `exports/`, `reports/`
  - ไฟล์โมเดลและแพ็กเกจ: `*.pt`, `*.pth`, `*.onnx`, `*.hef`, `*.har`, `*.whl`
  - ไฟล์สื่อขนาดใหญ่: `*.jpg`, `*.jpeg`, `*.png`, `*.mp4`, `*.avi`, `*.zip` (ยกเว้นแผนภาพเอกสารใน `docs/assets/`)
  - ไฟล์ความลับ: `.env`, `credentials*.json`, `token.json`, GitHub PAT (`ghp_*`), API Keys
  - ไฟล์ใดๆ ที่มีขนาดใหญ่กว่า **5 MB**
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

## Rule 5: Hailo Edge Deployment Compliance (Raspberry Pi 5 + AI HAT+)

- ไฟล์ `.onnx` ของทั้ง `yolov8`, `yolo11`, `yolo26` ต้อง Export ด้วยเงื่อนไข:
  - Static input shape (`imgsz=640`, `dynamic=False`, `batch=1`)
  - `opset=12`, `simplify=True`, `nms=False`
  - ผ่าน **PyTorch vs ONNXRuntime Parity Check** และบันทึก `parity_report.json`
- การคอมไพล์ **`.hef`** ต้องใช้ชุดภาพ INT8 Calibration ที่สุ่มแบบ Stratified ครบทั้ง 10 คลาส (`hailo_calib/`) และสำหรับ `yolo26` ต้องกำหนด `quantization_param({*matmul*}, precision_mode=a8_w8)` เมื่อใช้ DFC ClientRunner
- ทุกโมเดลที่ Export ต้องบันทึก `best_count_conf` และ `recommended_hailo_int8_conf = max(0.05, best_count_conf - 0.05)` ลงใน `deployment_manifest.json`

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

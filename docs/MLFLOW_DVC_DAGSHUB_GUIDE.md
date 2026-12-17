# คู่มือใช้งาน MLflow + DVC ร่วมกับ DagsHub & Colab Env (กฎ Zero-Images / Zero-Labels)

### ลิงก์ศูนย์กลาง DagsHub ของโปรเจกต์ **ATFlower**
- **DagsHub Repository Hub:** https://dagshub.com/SatangThevalue/ATFlower
- **DagsHub MLflow Tracking UI (ดูกราฟ Loss / mAP / Count MAE เทียบ 3 รุ่น × ไซส์ `s, m, l`):** https://dagshub.com/SatangThevalue/ATFlower.mlflow
- **DagsHub DVC Remote (เฉพาะ Weights / Exports / Reports — ห้ามรูปภาพ & ลาเบล):** `https://dagshub.com/SatangThevalue/ATFlower.dvc`

> **กฎความปลอดภัยข้อมูล (Strict Data Privacy Rule):**
> - **ห้ามเก็บรูปภาพดอกไม้และไฟล์ลาเบลบน DagsHub (และ GitHub) เด็ดขาด!**
> - รูปภาพดอกไม้ทั้งหมด (`data/processed/`, `data/prepared/images/`, `hailo_calib/`, `augment_preview_grid.png`, `train_batch*.jpg`, `val_batch*.jpg`, `*.tar`) และไฟล์ลาเบล (`labels/*.txt`) ต้องอยู่เฉพาะบน **Shared Google Drive (Restricted เฉพาะทีม)** เท่านั้น
> - ระบบมี **Hard Guardrails 3 ชั้น** บังคับใช้อัตโนมัติ:
>   1. `is_safe_mlflow_artifact()` ใน [mlflow_tracker.py](../src/atflower/tracking/mlflow_tracker.py) อนุญาตให้ส่งขึ้น MLflow เฉพาะ **Metrics ตัวเลข (รวม `export.<model>.onnx_max_abs_diff`, `onnx_size_mb`, `ncnn_size_mb` และสถานะ `ncnn_status`/`hef_status`/`rpi5_bundle_zip`), JSON/CSV รายงาน (`deployment_manifest.json`), และกราฟสถิติล้วน (`01..03`, `model_comparison.png`)** พร้อมปิด Ultralytics auto-MLflow อัตโนมัติ
>   2. `.dvcignore` + `validate_dvc_no_dataset_leak()` ใน [dvc_helper.py](../src/atflower/tracking/dvc_helper.py) บล็อกไม่ให้ `dvc push` ส่งรูปภาพหรือไฟล์ลาเบลขึ้น DagsHub Remote (DVC เก็บเฉพาะน้ำหนักโมเดล `.../weights`, `exports/`, และรายงานสถิติ)
>   3. [check_repo_hygiene.py](../scripts/check_repo_hygiene.py) ตรวจสอบทั้งความลับ (`.dvc/config.local`, `mlruns/`) และตรวจ `dvc.yaml` / `*.dvc` ก่อนทุกครั้งที่ Push GitHub

---

## 1. สวิตช์เปิด–ปิดแยกอิสระ (MLflow & DVC)

ทั้ง **MLflow** และ **DVC** เปิดหรือปิดแยกกันได้อย่างอิสระผ่าน 3 ช่องทาง (Colab Form Cell `1.1`, Colab Env/Secrets, หรือ `configs/pipeline.yaml` / CLI):

| โหมด | `ENABLE_MLFLOW` | `ENABLE_DVC` |
|---|---|---|
| **`off`** | ปิด MLflow 100% (No-Op, ไม่ยิงเน็ตแม้มี Token) | ปิด DVC 100% (ค่าเริ่มต้นบน Colab เพื่อความเร็วสูงสุด) |
| **`auto`** | อ่านจาก Colab Env/Secrets — เปิดอัตโนมัติเฉพาะเมื่อมี `DAGSHUB_TOKEN` หรือ `MLFLOW_TRACKING_URI` *(ค่าเริ่มต้น)* | อ่านจาก `ENABLE_DVC` ใน Colab Env/Secrets |
| **`on`** | เปิด MLflow เสมอ (ส่งขึ้น DagsHub ถ้ามี Token; ถ้าไม่มีจะ Fail-Safe เก็บลง `<DRIVE_ROOT>/06_mlruns`) | เปิดใช้ DVC เต็มรูปแบบ (ตรวจ Privacy Leak ก่อนทุกครั้งที่ `dvc push`) |

---

## 2. ตาราง Colab Secrets / Env ทั้งหมดที่รองรับ

ตั้งค่าครั้งเดียวในแถบรูป **กุญแจ (Secrets)** ด้านซ้ายของ Google Colab (แล้วกด Toggle เปิดสิทธิ์ให้ Notebook) หรือใช้ `%env KEY=VALUE`:

| ชื่อตัวแปร (Colab Secret / Env) | ใช้ใน Notebook | คำอธิบาย |
|---|---|---|
| `OPERATOR_NAME` *(หรือ `ATFLOWER_OPERATOR`)* | 01 & 02 | ชื่อผู้รันอัตโนมัติ (ไม่ต้องพิมพ์ซ้ำในฟอร์ม) |
| `CUSTOM_EXPERIMENT_ID` *(หรือ `ATFLOWER_EXPERIMENT_ID`)* | 01 & 02 | ล็อกรหัสรอบอัตโนมัติ **และถูกนำไปตั้งเป็นชื่อ Experiment บน DagsHub MLflow อัตโนมัติ** (หากไม่ตั้ง จะใช้ `EXPERIMENT_ID` ของรอบนั้นๆ เป็นชื่อ Experiment แทน) |
| `MLFLOW_EXPERIMENT_NAME` | 01 | *(Optional)* ตั้งชื่อ Experiment บน DagsHub แยกเองหากไม่ต้องการให้ใช้ชื่อตาม `CUSTOM_EXPERIMENT_ID` / `EXPERIMENT_ID` |
| `ENABLE_MLFLOW` *(หรือ `ATFLOWER_ENABLE_MLFLOW`)* | 01 | `auto` \| `on` \| `off` |
| `ENABLE_DVC` *(หรือ `ATFLOWER_ENABLE_DVC`)* | 01 | `off` \| `on` \| `auto` |
| `DAGSHUB_USERNAME` *(หรือ `MLFLOW_TRACKING_USERNAME`)* | 01 | ชื่อบัญชี DagsHub (default: `SatangThevalue`) |
| `DAGSHUB_TOKEN` *(หรือ `MLFLOW_TRACKING_PASSWORD`)* | 01 | Access Token จาก DagsHub (ใช้ร่วมกันได้ทั้ง MLflow และ DVC; ถูก Mask เป็น `***set***` เสมอ) |
| `MLFLOW_TRACKING_URI` | 01 | *(Optional)* ระบุ URL เองหากใช้ Self-Hosted MLflow Server |
| `DVC_REMOTE_URL` | 01 | *(Optional)* default: `https://dagshub.com/SatangThevalue/ATFlower.dvc` |
| `DVC_AUTO_PUSH` | 01 | `true` \| `false` (default: `false`) |
| `ATFLOWER_API_URL` *(หรือ `API_URL`)* | 02 | URL ปลายทางเริ่มต้นสำหรับปุ่ม **ส่งผลไปที่ API** |
| `ATFLOWER_API_KEY` *(หรือ `API_KEY`)* | 02 | API Key / Bearer Token สำหรับปุ่มส่งผลไปที่ API |

---

## 3. การจัดระเบียบและเปรียบเทียบไซส์โมเดล `s`, `m`, `l` บน DagsHub MLflow

โปรเจกต์ทำการเทรนเปรียบเทียบ **3 เวอร์ชัน (`YOLOv8`, `YOLO11`, `YOLO26`) × 3 ขนาด (`s`, `m`, `l`)**:
- **`s` (Small):** `yolov8s`, `yolo11s`, `yolo26s` — เร็วสุด Baseline
- **`m` (Medium):** `yolov8m`, `yolo11m`, `yolo26m` — จุดสมดุลความแม่นยำ/ความเร็วสำหรับ AI HAT+ 2 (Hailo-10H 40 TOPS)
- **`l` (Large):** `yolov8l`, `yolo11l`, `yolo26l` — ความแม่นยำสูงสุดสำหรับแยกรอยช้ำดอกไม้กินได้

**คำแนะนำการตั้งชื่อ `CUSTOM_EXPERIMENT_ID` เพื่อให้เทียบผลบน DagsHub ได้สวยที่สุด:**
- **แบบแยก Experiment ตามไซส์ (แนะนำ):** ตั้ง `CUSTOM_EXPERIMENT_ID` เป็น `atflower_scale_s`, `atflower_scale_m`, `atflower_scale_l` → บนหน้า [ATFlower.mlflow](https://dagshub.com/SatangThevalue/ATFlower.mlflow) จะเห็น 3 Experiment แยกชัด ข้างในแต่ละไซส์มี 3 Child Runs (`yolov8`, `yolo11`, `yolo26`) เทียบกราฟกันตรงๆ
- **แบบรวมทุกไซส์ (`s, m, l`) ไว้เทียบในตารางเดียว:** ตั้ง `MLFLOW_EXPERIMENT_NAME` ใน Colab Secrets เป็น `ATFlower_S_M_L_Benchmark` แล้วปล่อย `EXPERIMENT_ID_MODE = "auto_new"` → ทุกรอบ `exp_..._s_...`, `exp_..._m_...`, `exp_..._l_...` จะมารวมให้กดเลือกเทียบ `Count MAE`, `mAP50-95`, และ `Latency` ข้ามไซส์พร้อมกันได้ทันที!

---

## 4. วิธีผูก DagsHub 1 ครั้ง (ใช้เวลา ~2 นาที)

1. เข้า [https://dagshub.com/SatangThevalue/ATFlower](https://dagshub.com/SatangThevalue/ATFlower) (ล็อกอินด้วยบัญชี GitHub `SatangThevalue`)
2. ไปที่ **Settings → Tokens** ก๊อป **Default Access Token** มาวางใน **Colab Secrets** ชื่อ `DAGSHUB_TOKEN` (และ `DAGSHUB_USERNAME` = `SatangThevalue`)
3. เปิด Notebook 01 รันตามปกติ → ผล Metrics และกราฟสถิติจะส่งขึ้น [https://dagshub.com/SatangThevalue/ATFlower.mlflow](https://dagshub.com/SatangThevalue/ATFlower.mlflow) อัตโนมัติ (โดยไม่มีรูปภาพดอกไม้หรือไฟล์ลาเบลหลุดขึ้นไปเลย!)

---

## 5. คำสั่ง DVC บนเครื่อง Local PC / Linux

```bash
# 1. ตั้งค่าสิทธิ์ DagsHub ส่วนตัวลง .dvc/config.local (chmod 600, gitignored)
DAGSHUB_USERNAME=SatangThevalue DAGSHUB_TOKEN=<your_token> bash scripts/setup_dvc_dagshub.sh

# 2. ดูกราฟ 4 Stage Pipeline (prepare -> train -> evaluate -> export)
dvc dag

# 3. รันทั้ง Pipeline แบบ Reproducible และเทียบ Metrics ระหว่างรอบ
dvc repro
dvc metrics diff

# 4. Push เฉพาะ Weights & Exports ขึ้น DagsHub (รูปภาพและลาเบลถูกบล็อกออก 100%)
dvc push
```

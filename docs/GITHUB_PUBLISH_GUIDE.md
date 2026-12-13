# คู่มืออัปโหลดเฉพาะโค้ดขึ้น GitHub (Code-Only Publish Guide)

เอกสารนี้อธิบายวิธีอัปโหลดโปรเจค **ATFlower** เฉพาะส่วนโค้ด, คอนฟิก, กฎโปรเจค, คู่มือ และ Notebooks ขึ้น GitHub อย่างปลอดภัย **โดยไม่ให้โฟลเดอร์ `data/` (1.71 GB), โมเดล (`.pt`, `.onnx`, `.hef`), หรือไฟล์ความลับหลุดขึ้นไป**

---

## 1. สิ่งที่ "ต้องขึ้น GitHub" vs "ห้ามขึ้น GitHub"

| ขึ้น GitHub (Code-Only) | เก็บบน Shared Google Drive (ห้ามขึ้น GitHub!) |
|---|---|
| `src/atflower/**` (ซอร์สโค้ดทั้งหมด) | `data/` (`01_raw_processed/`, `02_prepared_dataset/`) |
| `configs/classes.txt`, `configs/*.yaml` | `runs/` (`03_runs/` — `best.pt`, `last.pt`) |
| `notebooks/*.ipynb`, `scripts/*`, `edge_rpi5/*` | `exports/` (`04_exports/` — `.onnx`, `.hef`) |
| `PROJECT_RULES.md`, `README.md`, `docs/*`, `tests/*` | `reports/` (`05_reports/`), `99_tools/hailo_wheels/*.whl` |
| `.gitignore`, `.gitattributes`, `.env.example`, `pyproject.toml` | `.env`, `GITHUB_TOKEN`, API Keys |

---

## 2. ขั้นตอนตรวจสอบและอัปโหลดขึ้น GitHub ครั้งแรก

### ขั้นที่ 1: รันสคริปต์ตรวจความสะอาด Repo (บังคับตาม Rule 2)

```bash
cd /home/satangthevalue/local-github/atflower
python3 scripts/check_repo_hygiene.py
```

ผลลัพธ์ต้องขึ้น **`PASSED: Repository is clean and safe for code-only GitHub push.`**

### ขั้นที่ 2: เริ่มต้น Git และตรวจสอบรายการไฟล์ที่จะถูก Commit

```bash
git init -b main
git status
```

> **ตรวจสอบให้มั่นใจ:** ใน `git status` ต้อง **ไม่เห็น** โฟลเดอร์ `data/`, `runs/`, `exports/`, `.venv/` หรือไฟล์ `.jpg`, `.pt`, `.onnx`, `.hef`, `.env` หากเห็นไฟล์เหล่านี้ห้าม `git add` ให้ตรวจสอบ `.gitignore` ทันที!

### ขั้นที่ 3: Commit เฉพาะโค้ดและตรวจซ้ำอีกครั้ง

```bash
git add .
python3 scripts/check_repo_hygiene.py
git commit -m "feat: initialize ATFlower unified multi-YOLO pipeline and Gradio UI"
```

### ขั้นที่ 4: สร้าง Repository บน GitHub และ Push

1. เข้า https://github.com/new สร้าง Repo ชื่อ `atflower` (แนะนำตั้งเป็น **Private** หากเป็นงานลูกค้า และ **ไม่ต้อง** ติ๊ก Add README/.gitignore เพราะเรามีในเครื่องแล้ว)
2. เชื่อม Remote และ Push:

```bash
git remote add origin https://github.com/<YOUR_USERNAME_OR_ORG>/atflower.git
git push -u origin main
```

---

## 3. การตั้งค่าให้ Google Colab ดึงโค้ดจาก Private GitHub Repo อย่างปลอดภัย

หากตั้ง GitHub Repo เป็น **Private** ห้ามวางรหัสผ่านหรือ Token ลงในไฟล์ Notebook เด็ดขาด ให้ใช้ **Colab Secrets**:

1. ไปที่ GitHub -> **Settings -> Developer settings -> Personal access tokens -> Fine-grained tokens**
2. สร้าง Token ใหม่ เลือกเฉพาะ Repository `atflower` และให้สิทธิ์ **Contents: Read-only**
3. ส่ง Token ให้เพื่อนร่วมทีมผ่านช่องทางปลอดภัย
4. ในหน้า Google Colab กดไอคอน **รูปกุญแจ (Secrets)** แถบด้านซ้าย -> กด **Add new secret**:
   - Name: `GITHUB_TOKEN`
   - Value: `<วาง Fine-grained PAT>`
   - เปิดสวิตช์ **Notebook access**
5. ใน Cell 1 ของ Notebook ให้ติ๊ก `USE_PRIVATE_REPO_SECRET = True` แล้วกดรันได้ทันที!

---

## 4. ขั้นตอนอัปเดตโค้ดในครั้งถัดไป (Team Git Workflow)

```bash
# 1. สร้าง branch งานใหม่
git checkout -b feat/tune-yolo26-config

# 2. แก้ไขโค้ด / คอนฟิก แล้วรันเทสต์ + ตรวจ hygiene
pytest -v tests/
python3 scripts/check_repo_hygiene.py

# 3. Commit และ Push
git add .
git commit -m "chore(config): update yolo26 hailo optimization level"
git push -u origin feat/tune-yolo26-config
```

เมื่อ Merge เข้า `main` แล้ว เพื่อนร่วมทีมบน Colab เพียงรัน Cell 2 ซ้ำ ระบบจะ `git pull origin main` อัปเดตโค้ดล่าสุดให้อัตโนมัติ

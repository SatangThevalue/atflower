# คู่มืออัปโหลดเฉพาะโค้ดขึ้น GitHub & มาตรฐานการอัปเดตเอกสาร (Code-Only GitHub Guide)

Repository หลักของโปรเจคคือ **Public Repository**: https://github.com/SatangThevalue/atflower
เพื่อให้ทุกคนและ Google Colab ดึงโค้ดได้ทันทีโดยไม่ต้องใช้ Token แต่ยังคงความปลอดภัยข้อมูลลูกค้า 100% ต้องปฏิบัติตามกฎ **Rule 2 (Code-Only)** และ **Rule 9 (Living Documentation Sync)** อย่างเคร่งครัด

---

## 1. สิ่งที่ "ขึ้น GitHub" vs "เก็บบน Shared Google Drive เท่านั้น"

| ขึ้น GitHub (Code, Configs & Docs ONLY) | เก็บบน Shared Google Drive (`1Lxrg...0I0`) — ห้ามขึ้น GitHub! |
|---|---|
| `src/atflower/**` (รวม `src/atflower/data/`) | `/data/` (`01_raw_processed/` 1.71 GB, `02_prepared_dataset/`) |
| `configs/classes.txt`, `configs/*.yaml` | `/runs/` (`03_runs/` — `*.pt`, `_TEAM_EXPERIMENTS_LEDGER.csv`) |
| `notebooks/*.ipynb`, `scripts/*`, `edge_rpi5/*` | `/exports/` (`04_exports/` — `*.onnx`, `*_ncnn_model/`, `*.ncnn.bin`, `*.hef`, `*.alls`, `atflower_rpi5_deploy_*.zip`) |
| `PROJECT_RULES.md`, `AGENTS.md`, `README.md`, `docs/*`, `tests/*` | `/reports/` (`05_reports/`), `99_tools/hailo_wheels/*.whl` |
| `.gitignore`, `.gitattributes`, `.env.example`, `pyproject.toml` | `.env`, API Keys, Credentials, ไฟล์สื่อขนาดใหญ่ (> 5 MB) |

> **ข้อควรระวังเรื่อง `.gitignore`:** ให้คงรูปแบบ root-anchored (`/data/`, `/runs/`, `/exports/`, `/reports/`) เสมอ ห้ามลบเครื่องหมาย `/` นำหน้าเด็ดขาด มิฉะนั้น Git จะเผลอ ignore โค้ด `src/atflower/data/` ไปด้วย!

---

## 2. Mandatory Pre-Push Checklist (ทำทุกครั้งก่อน `git push`)

1. **อัปเดตเอกสารให้ตรงกับโค้ด (Rule 9)**: หากมีการเพิ่มฟีเจอร์/เทคนิคหรือเปลี่ยนค่าเริ่มต้น ให้อัปเดต `README.md`, `docs/*.md`, `PROJECT_RULES.md`, `AGENTS.md` และสารบัญใน `notebooks/*.ipynb` ด้วยเสมอ
2. **รันชุดตรวจสอบอัตโนมัติทั้ง 3 คำสั่งให้ผ่าน 100%**:
   ```bash
   .venv/bin/ruff check --select F,B src/ tests/ scripts/ edge_rpi5/
   .venv/bin/pytest -v tests/
   python3 scripts/check_repo_hygiene.py
   ```
3. **ตรวจ `git status` แล้วยืนยันว่าไม่มีไฟล์ binary/ข้อมูล**:
   ```bash
   git status
   git add .
   git commit -m "feat: <อธิบายสิ่งที่ปรับปรุง>"
   git push origin main
   ```

---

## 3. กรณีต้องการสลับเป็น Private Repository ในอนาคต

หากลูกค้าต้องการซ่อนซอร์สโค้ดเป็น Private ในภายหลัง สามารถสลับได้ใน 1 คำสั่ง:

```bash
gh repo edit SatangThevalue/atflower --visibility private
```

จากนั้นให้ทีมสร้าง Fine-grained PAT (Read-only เฉพาะ repo `atflower`) ใส่ใน **Colab Secrets** ชื่อ `GITHUB_TOKEN` และติ๊ก `USE_PRIVATE_REPO_SECRET = True` ในหมวด 1 ของ Colab Notebook

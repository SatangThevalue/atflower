# คู่มือเทคนิค YOLO Augmentation & การอ่านกราฟ Pre-Training Diagnostics (ATFlower)

เอกสารนี้อธิบายหลักการและเทคนิคทั้งหมดที่ระบบ **ATFlower** ใช้แก้ปัญหารูปภาพไม่พอและคลาสไม่สมดุลสำหรับงานคัดแยกดอกไม้ 10 คลาส (`good` vs `bad`) รวมถึงวิธีอ่านกราฟทั้ง 4 ชุดบน Google Colab ก่อนเริ่มเทรน

---

## 1. ทำไมงานคัดแยกดอกไม้ `good` vs `bad` จึงต้องใช้ Augmentation แบบพิเศษ?

1. **ปัญหาข้อมูลจริงไม่สมดุล**: จากข้อมูล Clean `1,075 ภาพ` (`train=753`, `val=215`, `test=107`) คลาสเล็กที่สุด `5: beautiful_dianthus_good` มีภาพใน `train` เพียง **~43 ภาพ** ในขณะที่ `6: beautiful_dianthus_bad` มี **~104 ภาพ** (ต่างกัน **2.42×**)
2. **กับดักสีเพี้ยน (`hsv_h` / `hsv_s`)**: การแยกดอกดี (`*_good`) กับดอกเสีย (`*_bad`) อาศัย **ความสดของสีกลีบและรอยช้ำ/สีน้ำตาล** หากใช้ `hsv_h` สูง (เช่น `0.03–0.1`) หรือ `hsv_s` สูง (`0.7`) ดอกดีจะถูกเปลี่ยนสีจนดูเหมือนดอกช้ำ ทำให้โมเดลจำสับสน!
3. **กับดักการเบลอและลบภาพ (`erasing`)**: การใช้ Random Erasing สูงเกิน `0.15` หรือ Blur แรงๆ จะกลบรอยเสียเล็กๆ บนดอก `bad` จนกลายเป็นเหมือนดอก `good`
4. **กฎห้าม Leakage**: ห้ามทำ Offline Augmentation ก่อนแบ่ง `train/val/test` เด็ดขาด เพราะภาพหมุนของ `val`/`test` จะรั่วเข้า `train` ทำให้ค่า `mAP` สูงหลอกตา

---

## 2. สถาปัตยกรรม 2-Layer Auto-Adaptive Augmentation (`mode = "auto"`)

ระบบคำนวณค่าที่เหมาะสมให้อัตโนมัติใน `src/atflower/data/auto_policy.py` โดยอิงจาก $n_{\min}$ (คลาสเล็กสุดใน `train`), $n_{\max}$ (คลาสใหญ่สุดใน `train`) และอัตราไม่สมดุล $R = n_{\max} / n_{\min}$:

### Layer 2: Train-Only Offline Class Balancing (`src/atflower/data/augmenter.py`)
- **เมื่อข้อมูลจริงยังน้อยหรือไม่สมดุล** ($n_{\min} < 300$ หรือ $R > 1.3$):
  - ระบบคำนวณเป้าหมายต่อคลาสอัตโนมัติ: `target = clamp(ceil_to_10(max(150, 1.5 * n_max)), 120, 300)` และไม่เกิน `n_min * (1 + max_aug_per_image)` (`max_aug_per_image = 6`)
  - กับชุดข้อมูลปัจจุบัน (`43..104` ภาพ/คลาส): ระบบตั้งเป้า **`160` ภาพ/คลาส** โดยอัตโนมัติ (ขยาย `train` จาก `753` -> `~1,600` ภาพ โดย **`val` และ `test` ถูกแตะ 0 ภาพ!**)
- **เมื่ออนาคตทีมเก็บภาพเพิ่มจนเยอะและสมดุล** ($n_{\min} \ge 300$ และ $R \le 1.3$):
  - ระบบจะ **ปิด Offline Oversampling อัตโนมัติ** เพื่อประหยัดพื้นที่ Drive และเวลาเทรน
- **เทคนิคแปลงภาพแบบ Lossless BBox ($D_4$ Dihedral Group)**:
  - ใช้เฉพาะสมมาตร 7 แบบที่ **ไม่ทำให้กรอบ Bounding Box บวมแม้แต่พิกเซลเดียว**:
    - `rot90_cw`: `(xc, yc, w, h) -> (1 - yc, xc, h, w)`
    - `rot180`: `(xc, yc, w, h) -> (1 - xc, 1 - yc, w, h)`
    - `rot270_cw`: `(xc, yc, w, h) -> (yc, 1 - xc, h, w)`
    - `hflip`: `(xc, yc, w, h) -> (1 - xc, yc, w, h)`
    - `vflip`: `(xc, yc, w, h) -> (xc, 1 - yc, w, h)`
    - `hflip_rot90_cw` & `vflip_rot90_cw`
  - เสริมด้วย **Quality-Safe Lighting** (Brightness/Contrast ±15%, Soft Shadow Gradient, Mild Sensor Noise `std=4.0`) โดย **ไม่แตะ Hue**

### Layer 1: Quality-Safe Online Ultralytics Augmentation (`training.augment_preset = "auto"`)
ระบบเลือก Preset อัตโนมัติและล็อกลง `split_manifest.json` ให้ `YOLOv8`, `YOLO11`, `YOLO26` ใช้ค่าเดียวกันเป๊ะ 100%:

| ช่วงข้อมูล `train` ต้นฉบับ | Preset อัตโนมัติ | `degrees` | `flipud`/`fliplr` | `scale` | `mosaic` / `close` | `mixup` | `erasing` | `hsv_h` / `hsv_s` / `hsv_v` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| $n_{\min} < 50$ *(ปัจจุบัน 43)* | **`flower_strong_safe`** | `35°` | `0.5` / `0.5` | `0.55` | `1.0` / `15` | `0.12` | `0.15` | **`0.008` / `0.30` / `0.35`** |
| $50 \le n_{\min} < 200$ | **`flower_balanced`** | `30°` | `0.5` / `0.5` | `0.50` | `1.0` / `15` | `0.10` | `0.15` | **`0.008` / `0.30` / `0.35`** |
| $n_{\min} \ge 200$ | **`minimal`** | `15°` | `0.5` / `0.5` | `0.35` | `0.8` / `10` | `0.00` | `0.05` | **`0.006` / `0.20` / `0.25`** |

---

## 3. วิธีอ่านผลและกราฟ Pre-Training Diagnostics ทั้ง 4 ชุดบน Colab (หมวด 5)

ก่อนกดรันหมวด 6 (Train) ให้ตรวจเช็กสิ่งต่อไปนี้:

1. **8-Point Health Scorecard**:
   - ต้องไม่มีข้อใดเป็น **`FAIL`** (โดยเฉพาะข้อ 2 `Zero Val/Test Leakage` และข้อ 1 `Strict 11-Class Schema (nc=11: 0: background + 1..10 ดอกไม้)`)
   - หากมี **`WARN`** ให้ดูรายละเอียดในคอลัมน์ `Detail` เช่น มีภาพเสียหรือมีคลาสที่กรอบเล็กกว่า 16px เกิน 10%
2. **กราฟ 1 (`01_class_balance_and_augment.png`)**:
   - แท่งสีทึบคือภาพต้นฉบับ, แท่งลายเฉียงคือภาพที่ Offline Augment เติมให้ — ทุกคลาสควรแตะเส้นประ `Auto Target Floor` เสมอกัน และแผงขวาต้องเห็น `Val` กับ `Test` ครบทั้ง 10 คลาส
3. **กราฟ 2 (`02_anomaly_and_bbox_diagnostics.png`)**:
   - **2A Funnel**: ตรวจยอดภาพที่ถูกตัดซ้ำ (`Dups dropped`) และกรอบจิ๋ว (`Micro-boxes filtered`)
   - **2B Density**: เช็กจำนวนดอกไม้สูงสุดต่อภาพเทียบกับ `max_det=300`
   - **2C Effective BBox Size (640px)**: จุดส่วนใหญ่ควรอยู่เหนือเส้นแดง `16×16 px` (ยืนยันว่า `imgsz=640` คมชัดเพียงพอสำหรับ Hailo-10H AI HAT+ 2 NPU)
   - **2D Spatial Heatmap**: เช็กการกระจายตำแหน่งดอกไม้ในกรอบภาพ
4. **กราฟ 3 (`03_good_vs_bad_and_online_policy.png`)**:
   - แผงซ้าย: แท่งเขียว (`Good`) กับแท่งแดง (`Bad`) ของแต่ละสายพันธุ์ควรสมดุลใกล้เคียงกัน
   - แผงขวา: ยืนยันว่า `hsv_h` และ `hsv_s` ถูกจำกัดอยู่ในโซน `Color-Safe Cap`
5. **กราฟ 4 (`augment_preview_grid.png`)**:
   - ตรวจด้วยตาเปล่าว่าหลังหมุน/พลิก กรอบสีเขียว (`good`) และสีแดง (`bad`) ยังทาบสนิทกับตัวดอกไม้ทุกใบ!

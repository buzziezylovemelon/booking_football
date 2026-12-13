# ⚽ Demo Arena — Smart Pitch Booking (เวอร์ชันทดลอง)

ระบบจองสนามฟุตบอลแบบคุยในแชต + เว็บจองเอง + ตรวจสลิปอัตโนมัติ + แอดมินกดยืนยัน

## วิธีรัน

```powershell
# ติดตั้ง (ครั้งแรกครั้งเดียว) — PyTorch แบบ CPU ก่อน แล้วค่อยแพ็กเกจอื่น
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt

# 1) ทดลองคุยกับบอตใน terminal
.venv\Scripts\python chat_cli.py

# 2) เปิดเว็บ (ลูกค้า + แอดมิน)
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

```powershell
# 3) รันเทสต์ (ใช้ฐานข้อมูลชั่วคราว ไม่แตะข้อมูลจริง)
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

- เว็บลูกค้า: http://localhost:8000 (จองเอง) · http://localhost:8000/chat (แชตแทน LINE)
- เว็บแอดมิน: http://localhost:8000/admin
- AI: ต้องเปิด Ollama และมีโมเดล `qwen2.5:3b` (`ollama pull qwen2.5:3b`) ถ้าไม่มี บอตยังตอบได้ด้วยกฎ

terminal กับเว็บใช้ฐานข้อมูลเดียวกัน (`data/booking.db`) จองใน terminal แล้วไปส่งสลิปที่ลิงก์ในเว็บได้เลย

## วัดผล (eval)

```powershell
.venv\Scripts\python eval\run_eval.py          # กฎอย่างเดียว
.venv\Scripts\python eval\run_eval.py --llm    # กฎ + LLM สำรอง (ต้องเปิด Ollama)
```

ชุดทดสอบ 104 ประโยคภาษาพูดไทย ([eval/dataset.jsonl](eval/dataset.jsonl)) และคำถามกฎ 32 ข้อ
([eval/rag_questions.jsonl](eval/rag_questions.jsonl)) คำตอบที่ถูกเขียนตามความหมายที่คนพูดจริง
ผล baseline อยู่ที่ [eval/results/](eval/results/)

| ตัวชี้วัด | กฎอย่างเดียว | กฎ + LLM (qwen2.5:3b) |
|---|---|---|
| เจตนาถูก | 88.5% | 92.3% |
| ถูกทุกช่อง | 78.8% | 82.7% |
| ค้นกฎ hit@1 / hit@3 | 78.1% / 90.6% | 78.1% / 90.6% |

**ค้นกฎสนาม (RAG):** embedding `multilingual-e5-small` (PyTorch) + ChromaDB แบ่งเอกสารชิ้นละ 2 วลี

| วิธี | hit@1 | hit@3 |
|---|---|---|
| ngram (เดิม) | 78.1% | 90.6% |
| embedding + ChromaDB | 84.4% | 93.8% |

**Agent (LangChain + qwen2.5:3b):** วัดด้วยเกณฑ์เดียวกัน (เลือกทางถูก + วัน/เวลา/สนามถูก)

| ระบบ | เลือกทางถูก | ถูกทุกช่อง |
|---|---|---|
| บอตกฎ (เริ่มต้น) | 90.4% | 80.8% |
| บอตกฎ + LLM จำแนกเจตนา | 95.2% | 85.6% |
| **Agent + บอตกฎรับช่วง** | **95.2%** | **90.4%** |

แชตใช้ Agent เมื่อ `AGENT_MODE=1` (ค่าเริ่มต้น; ตั้งเป็น `0` เพื่อใช้บอตกฎอย่างเดียว) ดูว่าใครตอบและเรียก tool อะไรได้ที่
`/chat?debug=1` หรือ `chat_cli.py --debug`

```powershell
.venv\Scripts\python eval\run_eval.py --agent   # วัด Agent (ต้องเปิด Ollama, ~10 นาที)
```

## ขั้นตอนการจอง

1. **ถามในแชต / เลือกในเว็บ** — "พรุ่งนี้หลัง 2 ทุ่มว่างไหม", "จองสนาม 3 เสาร์นี้ 19:00-21:00 ชื่อบัส"
2. **ยืนยัน** → ระบบล็อกคิว 15 นาที (`PENDING_PAYMENT`) และให้ลิงก์ `/pay/BK-...`
3. **หน้าชำระเงิน** → QR พร้อมเพย์ + อัปโหลดสลิป (มีปุ่มดาวน์โหลดสลิปทดสอบ 7 แบบ)
4. **ตรวจสลิปอัตโนมัติ** → มี QR, ยืนยันกับธนาคาร (จำลอง), บัญชีผู้รับ, ยอดเงิน, เวลาโอน, เลขอ้างอิงซ้ำ
   ผ่าน → `SLIP_VERIFIED` · ไม่ผ่าน → แจ้งเหตุผล + ขึ้นแจ้งเตือนหน้าแอดมิน
5. **แอดมินกดยืนยัน** → `CONFIRMED` → ส่งใบจองกลับเข้าแชต (ตอนนี้: แชตบนเว็บ · ภายหลัง: LINE push)

## โครงสร้าง

| ไฟล์ | หน้าที่ |
|---|---|
| `app/config.py` | ค่าตั้งค่า: สนาม 6 สนาม, เวลาเปิดปิด, ราคา 500/700 |
| `app/db.py` | ตาราง SQLite + ข้อมูลตัวอย่าง |
| `app/booking.py` | ราคา, ตารางว่าง, สร้างการจอง (กันจองซ้อน), สถานะ |
| `app/nlp.py` | แปลภาษาพูดไทยเป็นวัน/เวลา ("ศุกร์หน้า 2 ทุ่ม", "7 เดือน 12") |
| `app/chat.py` | สมองแชตบอต (ใช้ร่วมทุกช่องทาง) |
| `app/llm.py` | เรียก Ollama qwen: แยกเจตนา + เรียบเรียงคำตอบเรื่องกฎ |
| `app/rag.py` + `knowledge/rules.md` | ค้นกฎสนาม (เลือกแบบ vector / ngram) |
| `app/rag_vector.py` | embedding (PyTorch) + ChromaDB |
| `app/agent/tools.py` | LangChain tools 6 ตัว ห่อฟังก์ชันของระบบให้ Agent เรียก |
| `app/agent/agent.py` | LangChain Agent (qwen2.5:3b) + middleware ตรวจอาร์กิวเมนต์ + ตัวกันความผิดพลาด |
| `app/slip.py` | ตรวจสลิป, สร้างสลิปทดสอบ, QR พร้อมเพย์ |
| `app/camera.py` | กล้องจำลอง (จุดเสียบ YOLOv8 ภายหลัง) |
| `app/notify.py` | แจ้งเตือนลูกค้า (จุดเสียบ LINE push ภายหลัง) |
| `app/main.py` | เว็บลูกค้า + เว็บแอดมิน + API |
| `chat_cli.py` | แชตทดสอบใน terminal |

## ข้อจำกัดของเวอร์ชันทดลอง

- **สลิป**: รับได้ 2 แบบ
  - *สลิปธนาคารจริง*: อ่าน QR มาตรฐาน ธปท. → ตรวจว่าเป็นของธนาคารจริง, checksum ไม่ถูกแก้, เลขอ้างอิงไม่ซ้ำ
    แต่ QR ไม่มียอดเงิน/ชื่อ ระบบเลยติดป้าย "ต้องตรวจยอดเอง" ให้แอดมิน
    ถ้าจะตรวจยอดอัตโนมัติ ให้ต่อ API (SlipOK / EasySlip) ใน `real_slip_lookup()` ใน `app/slip.py`
  - *สลิปทดสอบ (ธนาคารจำลอง)*: ตรวจครบทุกข้อ รวมยอดเงิน ผู้รับ และเวลาโอน
- **แอดมิน**: ยังไม่มี login
- **กล้อง**: ภาพจำลองจากตารางจอง
- **LINE**: ยังไม่เชื่อม

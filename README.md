# Demo Arena — Smart Pitch Booking

ระบบจองสนามฟุตบอลหญ้าเทียมที่ลูกค้าคุยกับบอตภาษาไทย (AI Agent) หรือจองบนเว็บ ส่งสลิปให้ระบบตรวจอัตโนมัติ
แล้วแอดมินกดยืนยัน เป็นโปรเจกต์ทดลอง ข้อมูลสนาม ธนาคาร และบัญชีรับเงินเป็นข้อมูลสมมติ

## วิดีโอเดโม

ไฟล์วิดีโอทดสอบอยู่ที่ **[demo/demo.mp4](demo/demo.mp4)** (1 นาที 36 วินาที) — [ดาวน์โหลด](https://github.com/buzziezylovemelon/booking_football/raw/main/demo/demo.mp4) มาเปิดดู ภาพด้านล่างคือตัวอย่างแบบย่อ · รายละเอียดแต่ละช่วงดูที่ [demo/README.md](demo/README.md)

[![ตัวอย่างวิดีโอเดโม](demo/preview.gif)](demo/demo.mp4)

**เทคโนโลยี:** Python · FastAPI · SQLite · LangChain / LangGraph · Ollama (qwen2.5:3b) · PyTorch ·
sentence-transformers · ChromaDB (RAG) · YOLOv8 · OpenCV · pytest

| หน้าแรก | แชตกับ Agent | หน้าชำระเงิน |
|---|---|---|
| ![home](docs/screenshots/home_mobile.png) | ![chat](docs/screenshots/chat_mobile.png) | ![pay](docs/screenshots/pay_mobile.png) |

![admin](docs/screenshots/admin_desktop.png)

## สถาปัตยกรรม

```mermaid
flowchart LR
  U[ลูกค้า: เว็บ / แชต / terminal] --> CH[chat.py ตัวเลือกเส้นทาง]
  CH -->|คำถามเปิด| AG[LangChain Agent<br/>qwen2.5:3b]
  CH -->|ยืนยัน/ชื่อ/ยกเลิก| RB[บอตกฎ]
  AG -->|ไม่มั่นใจ| RB
  AG --> MW[middleware ตรวจอาร์กิวเมนต์<br/>วัน/เวลาจากตัวแปลงภาษาไทย]
  MW --> T[tools 6 ตัว]
  T --> BK[(SQLite<br/>การจอง)]
  T --> RAG[embedding + ChromaDB<br/>กฎสนาม]
  T --> CAM[กล้อง: YOLOv8]
  RB --> BK
  RB --> RAG
  U --> PAY[หน้าชำระเงิน + อัปโหลดสลิป]
  PAY --> SLIP[ตรวจ QR สลิป<br/>ยอด/บัญชี/เวลา/ซ้ำ]
  SLIP --> BK
  BK --> ADM[แอดมินกดยืนยัน] --> U
```

**หลักการออกแบบ**
- LLM ทำหน้าที่ "เข้าใจและเลือกเครื่องมือ" เท่านั้น ตัวเลขทุกตัว (ราคา เวลา สนามว่าง) มาจากโค้ด
- โมเดลเล็กพลาดได้ จึงมีตัวกัน: แปลงวันเวลาด้วยกฎก่อน, ตัดค่าที่ลูกค้าไม่ได้พูด, ตอบไม่มั่นใจให้บอตกฎรับช่วง
- Agent สร้างการจองเองไม่ได้ การจองเกิดเมื่อลูกค้าพิมพ์ "ยืนยัน" และแอดมินกดอนุมัติเป็นด่านสุดท้าย

## ผลวัด

คำตอบที่ถูกเขียนตามความหมายที่คนพูดจริง วันอ้างอิงตายตัว เกณฑ์เดียวกันทุกระบบ = เลือกทางถูก + วัน/ช่วงเวลา/สนามถูก

**ชุดที่ใช้ปรับระบบ** (104 ประโยค, [eval/dataset.jsonl](eval/dataset.jsonl))

| ระบบ | เลือกทางถูก | ถูกทุกช่อง |
|---|---|---|
| บอตกฎ (ตอนเริ่ม) | 90.4% | 80.8% |
| บอตกฎ + LLM จำแนกเจตนา | 95.2% | 85.6% |
| Agent + บอตกฎรับช่วง | **95.2%** | **90.4%** |

**ชุดใหม่ที่ไม่เคยใช้ปรับ** (36 ประโยค, [eval/heldout/](eval/heldout/)) — ตัวเลขที่สะท้อนความจริงกว่า

| ระบบ | เลือกทางถูก | ถูกทุกช่อง |
|---|---|---|
| บอตกฎ | 75.0% | 66.7% |
| บอตกฎ + LLM | 77.8% | 69.4% |
| Agent อย่างเดียว | 77.8% | 69.4% |
| Agent + บอตกฎรับช่วง | **83.3%** | **75.0%** |

ส่วนต่าง 95% กับ 83% คือการ overfit กับชุดที่ใช้ปรับ ประโยคที่ Agent ยังพลาดส่วนใหญ่คือคำถามเรื่องกฎ/สถานะที่โมเดลไม่เรียก tool
(ระบบจริงตกไปใช้บอตกฎเฉพาะเมื่อมีคำสำคัญ) ชุดใหม่มีเพียง 36 ข้อ (1 ข้อ ≈ 2.8%) และผู้เขียนชุดทดสอบคือผู้พัฒนาเอง

**ค้นกฎสนาม (RAG)** embedding `intfloat/multilingual-e5-small` + ChromaDB แบ่งเอกสารชิ้นละ 2 วลี

| วิธี | ชุดปรับ (32) hit@1 / hit@3 | ชุดใหม่ (10) hit@1 / hit@3 |
|---|---|---|
| n-gram ตัวอักษร (เดิม) | 78.1% / 90.6% | 50% / 60% |
| embedding + ChromaDB | 84.4% / 93.8% | 50% / **90%** |

```powershell
.venv\Scripts\python eval\run_eval.py                          # กฎ + RAG
.venv\Scripts\python eval\run_eval.py --agent                  # เพิ่ม Agent (ต้องเปิด Ollama)
.venv\Scripts\python eval\run_eval.py --set heldout --agent    # ชุดใหม่
```

## ติดตั้งและรัน

ต้องมี Python 3.10 (ทดสอบกับ 3.10 บน Windows) และ [Ollama](https://ollama.com) ติดตั้งและเปิดอยู่

```powershell
python -m venv .venv
# ต้องลง typing-extensions ก่อน ไม่อย่างนั้นขั้นลง torch อาจล้ม (หา flit_core ไม่เจอ)
.venv\Scripts\python -m pip install --upgrade pip typing-extensions
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt -r requirements-dev.txt
# YOLOv8 (ทางเลือก): --no-deps เพื่อไม่ให้ลง opencv-python ซ้อนกับ opencv-python-headless
.venv\Scripts\python -m pip install --no-deps ultralytics ultralytics-thop
.venv\Scripts\python -m pip install pyyaml scipy psutil polars matplotlib requests
ollama pull qwen2.5:3b
# โหลดโมเดล embedding ล่วงหน้า (~470 MB ครั้งเดียว) ควรขึ้นว่า vector
.venv\Scripts\python -c "from app import rag; rag.warmup(); print(rag.active_backend())"
```

`pip check` จะเตือนว่า ultralytics ขาด `opencv-python` และ `nvidia-ml-py` — ตั้งใจไม่ลง ระบบใช้ `opencv-python-headless` แทน

```powershell
.venv\Scripts\python -m uvicorn app.main:app --port 8000   # เว็บ
.venv\Scripts\python chat_cli.py --debug                   # คุยใน terminal และดูว่าเรียก tool อะไร
.venv\Scripts\python -m pytest                             # เทสต์ (ใช้ข้อมูลชั่วคราว)
```

- ลูกค้า: http://localhost:8000 · แชต http://localhost:8000/chat (`?debug=1` ดูเส้นทาง/tool)
- แอดมิน: http://localhost:8000/admin
- ตั้งค่าใน `.env` ดูตัวอย่าง [.env.example](.env.example) (`AGENT_MODE`, `RAG_BACKEND`, `CAMERA_SOURCE` ฯลฯ)
- กล้อง: ตั้ง `CAMERA_SOURCE` เป็นวิดีโอของคุณเอง สนาม `CAMERA_FIELD` จะใช้ YOLOv8 ตรวจจับคน สนามอื่นเป็นภาพจำลอง (ครั้งแรกจะดาวน์โหลด `yolov8n.pt` ~6 MB เอง)
- หลังเปิดเครื่องใหม่ คำถามแรกอาจช้า (กำลังโหลดโมเดล) ถ้าเกินเวลาที่กำหนดระบบจะใช้บอตกฎตอบแทน

## โครงสร้าง

| ไฟล์ | หน้าที่ |
|---|---|
| `app/chat.py` | สมองแชต เลือกว่า Agent หรือบอตกฎตอบ |
| `app/agent/` | LangChain tools + Agent + middleware ตรวจอาร์กิวเมนต์ |
| `app/nlp.py` | แปลงภาษาพูดไทยเป็นวัน/เวลา/สนาม |
| `app/booking.py`, `app/db.py` | ราคา ตารางว่าง กันจองซ้อน สถานะ |
| `app/rag.py`, `app/rag_vector.py` | ค้นกฎสนาม (n-gram / embedding + ChromaDB) |
| `app/slip.py` | ตรวจสลิป สลิปทดสอบ QR พร้อมเพย์ |
| `app/camera.py`, `app/vision.py` | กล้องและ YOLOv8 |
| `app/main.py`, `templates/`, `static/` | เว็บลูกค้าและแอดมิน |
| `eval/`, `tests/` | ชุดวัดผลและเทสต์ |
| `demo/` | วิดีโอเดโม (`demo.mp4`) และภาพตัวอย่าง |

## ข้อจำกัดและงานที่ยังไม่ทำ

**ความปลอดภัย (ต้องแก้ก่อนใช้จริง)**
- หน้าแอดมินไม่มี login และรูปสลิปเปิดได้ถ้ารู้ URL
- รหัสการจองในลิงก์จ่ายเงินสั้น เดาได้ ควรใช้ token สุ่มยาว และไม่มี rate limit

**ฟังก์ชันที่ยังไม่มี**
- เชื่อม LINE, deploy (Docker), ยกเลิก/คืนเงินแบบคืนเข้าบัญชีเดิม
- ตรวจยอดเงินของสลิปธนาคารจริง: QR จริงมีแค่เลขอ้างอิง ระบบจึงให้แอดมินตรวจยอดเอง (จุดต่อ API: `real_slip_lookup()`)

**อื่น ๆ**
- กล้องเป็นวิดีโอตัวอย่างวนลูปหรือภาพจำลอง ไม่ใช่กล้องสด จำนวนคนเป็นค่าประมาณ
- บอตยังพลาดคำพิมพ์ผิด ("พุ่งนี้"), "8pm/tmr", "วันคริสต์มาส" และคำถามนอกเรื่องที่มีคำว่า "พรุ่งนี้/ตอนนี้"

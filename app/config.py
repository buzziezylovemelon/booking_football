"""ค่าตั้งค่าทั้งหมดของระบบ (อ่านจากไฟล์ .env ได้)"""
import os
from datetime import timedelta, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_env() -> None:
    env_file = BASE_DIR / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env()

# เวลาไทย (UTC+7) ใช้ offset ตรง ๆ เพราะ Windows ไม่มีฐานข้อมูล timezone ในตัว
TZ = timezone(timedelta(hours=7))

# DATA_DIR สลับได้ (เทสต์ใช้โฟลเดอร์ชั่วคราว จะได้ไม่แตะฐานข้อมูลและรูปสลิปจริง)
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
DB_PATH = Path(os.getenv("DB_PATH", str(DATA_DIR / "booking.db")))
SLIP_DIR = DATA_DIR / "slips"
CAMERA_DIR = DATA_DIR / "camera"
RULES_FILE = BASE_DIR / "knowledge" / "rules.md"

# URL ที่ลูกค้าเปิดได้ (ตอนต่อ LINE ต้องเป็น https เช่น URL จาก ngrok)
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "http://localhost:8000").rstrip("/")

# ---- AI (Ollama) ----
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
USE_LLM = os.getenv("USE_LLM", "1") == "1"
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))
# 1 = ให้ LangChain Agent ตอบก่อน (บอตกฎรับช่วงเมื่อ Agent ไม่มั่นใจ) · 0 = ใช้บอตกฎอย่างเดียว
AGENT_MODE = os.getenv("AGENT_MODE", "1") == "1"

# ---- RAG (ค้นกฎสนาม) ----
RAG_BACKEND = os.getenv("RAG_BACKEND", "vector")          # vector | ngram
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")

# ---- กล้อง / ตรวจจับคน (YOLOv8) ----
# CAMERA_SOURCE = ไฟล์วิดีโอตัวอย่าง (หรือ URL ของสตรีม) ของกล้องสนามหนึ่งตัว ว่าง = ใช้ภาพจำลองทุกสนาม
CAMERA_SOURCE = os.getenv("CAMERA_SOURCE", "")
if CAMERA_SOURCE and "://" not in CAMERA_SOURCE and not Path(CAMERA_SOURCE).is_absolute():
    CAMERA_SOURCE = str(BASE_DIR / CAMERA_SOURCE)          # path สัมพัทธ์ = นับจากโฟลเดอร์โปรเจกต์
CAMERA_FIELD = int(os.getenv("CAMERA_FIELD", "1"))        # วิดีโอนี้คือกล้องของสนามไหน
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolov8n.pt")         # ชื่อไฟล์ใน data/models/ หรือ path เต็ม
YOLO_CONF = float(os.getenv("YOLO_CONF", "0.25"))
YOLO_IMGSZ = int(os.getenv("YOLO_IMGSZ", "960"))
PLAYING_MIN_PEOPLE = int(os.getenv("PLAYING_MIN_PEOPLE", "4"))   # กี่คนขึ้นไปถือว่ากำลังเล่น

# ---- LINE Messaging API ----
LINE_CHANNEL_SECRET = os.getenv("LINE_CHANNEL_SECRET", "")
LINE_CHANNEL_ACCESS_TOKEN = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "")

# ---- ธนาคารจำลอง (ใช้เซ็น QR บนสลิปทดสอบ) ----
DEMO_BANK_SECRET = os.getenv("DEMO_BANK_SECRET", "demo-bank-secret-change-me")

# ---- ข้อมูลสนาม (mock) ----
VENUE_NAME = "Demo Arena สนามฟุตบอลหญ้าเทียม"
OPEN_HOUR = 8          # เปิด 08:00
CLOSE_HOUR = 24        # ปิด 24:00
LIGHT_HOUR = 18        # ตั้งแต่ 18:00 เปิดไฟ ราคากลางคืน
DAY_RATE = 500         # บาท/ชม. ก่อน 18:00
NIGHT_RATE = 700       # บาท/ชม. ตั้งแต่ 18:00
HOLD_MINUTES = 15      # ล็อกคิวรอโอนเงิน
MAX_HOURS = 6          # จองได้สูงสุดต่อครั้ง
MAX_DAYS_AHEAD = 60    # จองล่วงหน้าได้ไม่เกิน

FIELDS = [(i, f"สนาม {i}", "หญ้าเทียม 7 คน") for i in range(1, 7)]

# บัญชีรับเงินของสนาม (mock)
RECEIVER_NAME = "บจก. เดโม่ อารีน่า"
RECEIVER_ACCOUNT = "123-4-56789-0"
# เบอร์สมมติที่ไม่มีใครใช้ได้จริง: QR ในหน้าจ่ายเงินสแกนได้จริง ถ้าใส่เบอร์ที่มีคนใช้ เงินอาจไปหาคนแปลกหน้า
PROMPTPAY_ID = "0000000000"

for _d in (DATA_DIR, SLIP_DIR, CAMERA_DIR, DB_PATH.parent):
    _d.mkdir(parents=True, exist_ok=True)

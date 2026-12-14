"""ตั้งค่าเทสต์: ใช้โฟลเดอร์ข้อมูลชั่วคราว ปิด LLM และล้างฐานข้อมูลก่อนทุกเทสต์

ต้องตั้ง environment ก่อน import app เพราะ app/config.py อ่านค่าตอน import
"""
import os
import shutil
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="booking_test_")
os.environ["DATA_DIR"] = _TMP
os.environ["DB_PATH"] = str(Path(_TMP) / "test.db")
os.environ["USE_LLM"] = "0"          # เทสต์ต้องให้ผลเหมือนเดิมทุกครั้ง ไม่พึ่ง Ollama
os.environ["RAG_BACKEND"] = "ngram"  # เทสต์ทั่วไปไม่ต้องโหลดโมเดล; เทสต์ vector ระบุ backend เอง
os.environ["AGENT_MODE"] = "0"       # เทสต์ที่ต้องการ Agent เปิดเองและใช้ Agent จำลอง
os.environ["CAMERA_SOURCE"] = ""     # ไม่ให้ค่าใน .env ของเครื่องมีผลกับเทสต์
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from app import booking as B  # noqa: E402
from app import chat as chat_mod  # noqa: E402
from app.db import get_conn, init_db  # noqa: E402

init_db(seed=False)


@pytest.fixture(autouse=True)
def clean_db():
    with get_conn() as conn:
        for table in ("bookings", "used_slips", "slip_checks", "notifications"):
            conn.execute(f"DELETE FROM {table}")
    chat_mod._sessions.clear()
    yield


def future(days: int):
    """วันในอนาคต (เลี่ยงวันนี้ที่อาจปิดรับจองแล้ว และเลี่ยงข้อมูลตัวอย่างวัน 0-2)"""
    return B.today() + timedelta(days=days)


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TMP, ignore_errors=True)

"""SQLite: สร้างตาราง + ข้อมูลตัวอย่าง"""
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta

from .config import DB_PATH, FIELDS, TZ

SCHEMA = """
CREATE TABLE IF NOT EXISTS fields (
    id    INTEGER PRIMARY KEY,
    name  TEXT NOT NULL,
    kind  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bookings (
    id            TEXT PRIMARY KEY,
    field_id      INTEGER NOT NULL REFERENCES fields(id),
    date          TEXT NOT NULL,              -- YYYY-MM-DD
    start_hour    INTEGER NOT NULL,           -- 8..23
    end_hour      INTEGER NOT NULL,           -- 9..24
    customer_name TEXT NOT NULL,
    phone         TEXT,
    channel       TEXT NOT NULL,              -- web | chat | line | walk-in
    chat_user     TEXT,                       -- line:Uxxx / web:xxx (ไว้ส่งแจ้งเตือนกลับ)
    amount        INTEGER NOT NULL,
    status        TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    expires_at    TEXT,
    updated_at    TEXT NOT NULL,
    slip_path     TEXT,
    slip_ref      TEXT,
    slip_result   TEXT,
    admin_note    TEXT
);
CREATE INDEX IF NOT EXISTS ix_bookings_day ON bookings(date, field_id, status);
CREATE INDEX IF NOT EXISTS ix_bookings_user ON bookings(chat_user);

-- เลขอ้างอิงสลิปที่ถูกใช้แล้ว (PRIMARY KEY กันสลิปซ้ำในระดับฐานข้อมูล)
CREATE TABLE IF NOT EXISTS used_slips (
    ref        TEXT PRIMARY KEY,
    booking_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- ประวัติการตรวจสลิปทุกครั้ง (ทั้งผ่านและไม่ผ่าน) ให้แอดมินดู
CREATE TABLE IF NOT EXISTS slip_checks (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    booking_id TEXT NOT NULL,
    ok         INTEGER NOT NULL,
    ref        TEXT,
    summary    TEXT,
    result     TEXT,
    slip_path  TEXT,
    created_at TEXT NOT NULL
);

-- ข้อความแจ้งเตือนสำหรับแชตบนเว็บ (LINE ใช้ push แทน)
CREATE TABLE IF NOT EXISTS notifications (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_key   TEXT NOT NULL,
    text       TEXT NOT NULL,
    created_at TEXT NOT NULL,
    delivered  INTEGER NOT NULL DEFAULT 0
);
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, isolation_level=None, timeout=15, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def get_conn():
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def transaction():
    """BEGIN IMMEDIATE = ล็อกการเขียนทันที กันสองคนจองช่องเดียวกันพร้อมกัน"""
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def init_db(seed: bool = True) -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA)
        for fid, name, kind in FIELDS:
            conn.execute(
                "INSERT OR IGNORE INTO fields(id, name, kind) VALUES (?, ?, ?)", (fid, name, kind)
            )
        if seed and conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0:
            _seed_demo(conn)


def _seed_demo(conn: sqlite3.Connection) -> None:
    """ใส่การจองตัวอย่าง (walk-in ที่ยืนยันแล้ว) ให้ตารางดูสมจริง"""
    from .booking import calc_price

    now = datetime.now(TZ)
    today = now.date()
    samples = [
        (0, 1, 18, 20, "ทีมสิงห์เหนือ"),
        (0, 2, 19, 21, "ทีมออฟฟิศ A"),
        (0, 3, 20, 22, "ทีมรุ่นพี่"),
        (0, 5, 17, 19, "ทีมเด็กมหาลัย"),
        (1, 1, 19, 21, "ทีมพนักงานแบงก์"),
        (1, 2, 18, 19, "คุณต้น"),
        (1, 4, 20, 23, "ทีมเตะทุกพฤหัส"),
        (1, 6, 10, 12, "โรงเรียนกีฬา"),
        (2, 3, 18, 20, "ทีมไอที"),
        (2, 1, 20, 22, "ทีมหมูกระทะ"),
    ]
    ts = now.isoformat(timespec="seconds")
    for i, (day_off, fid, s, e, name) in enumerate(samples, start=1):
        d = today + timedelta(days=day_off)
        conn.execute(
            """INSERT INTO bookings(id, field_id, date, start_hour, end_hour, customer_name, phone,
                   channel, chat_user, amount, status, created_at, expires_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, NULL, 'walk-in', NULL, ?, 'CONFIRMED', ?, NULL, ?)""",
            (f"BK-{d:%Y%m%d}-S{i:03d}", fid, d.isoformat(), s, e, name, calc_price(s, e), ts, ts),
        )

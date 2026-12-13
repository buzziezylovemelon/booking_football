"""กฎธุรกิจ: ราคา, ตารางว่าง, สร้างการจอง, เปลี่ยนสถานะ"""
import json
import secrets
from datetime import date, datetime, timedelta

from .config import (CLOSE_HOUR, DAY_RATE, FIELDS, HOLD_MINUTES, LIGHT_HOUR, MAX_DAYS_AHEAD,
                     MAX_HOURS, NIGHT_RATE, OPEN_HOUR, TZ)
from .db import get_conn, transaction

# ---- สถานะการจอง ----
PENDING_PAYMENT = "PENDING_PAYMENT"   # ล็อกคิว รอโอน/รอส่งสลิป (15 นาที)
SLIP_VERIFIED = "SLIP_VERIFIED"       # สลิปผ่านการตรวจอัตโนมัติ รอแอดมินยืนยัน
CONFIRMED = "CONFIRMED"               # แอดมินยืนยันแล้ว
REJECTED = "REJECTED"                 # แอดมินปฏิเสธ
EXPIRED = "EXPIRED"                   # ไม่โอนภายในเวลา ปลดล็อกคิว
CANCELLED = "CANCELLED"               # ยกเลิก

ACTIVE_STATUSES = (PENDING_PAYMENT, SLIP_VERIFIED, CONFIRMED)  # สถานะที่กินช่องเวลา

STATUS_TH = {
    PENDING_PAYMENT: "รอชำระเงิน",
    SLIP_VERIFIED: "สลิปผ่าน รอแอดมินยืนยัน",
    CONFIRMED: "ยืนยันแล้ว",
    REJECTED: "ถูกปฏิเสธ",
    EXPIRED: "หมดเวลาชำระ",
    CANCELLED: "ยกเลิกแล้ว",
}

FIELD_NAMES = {fid: name for fid, name, _ in FIELDS}
FIELD_KINDS = {fid: kind for fid, _, kind in FIELDS}

TH_DAYS = ["จันทร์", "อังคาร", "พุธ", "พฤหัสบดี", "ศุกร์", "เสาร์", "อาทิตย์"]
TH_DAYS_SHORT = ["จ.", "อ.", "พ.", "พฤ.", "ศ.", "ส.", "อา."]
TH_MONTHS = ["ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.",
             "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."]


class BookingError(Exception):
    """ข้อผิดพลาดที่แสดงให้ลูกค้าเห็นได้"""


# ---------- เวลา / รูปแบบข้อความ ----------
def now() -> datetime:
    return datetime.now(TZ)


def today() -> date:
    return now().date()


def iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def th_date(d: date) -> str:
    return f"วัน{TH_DAYS[d.weekday()]}ที่ {d.day} {TH_MONTHS[d.month - 1]} {d.year + 543}"


def hhmm(h: int) -> str:
    return f"{h:02d}:00"


def slot_text(start: int, end: int) -> str:
    return f"{hhmm(start)}–{hhmm(end)} น. ({end - start} ชม.)"


def money(v) -> str:
    return f"{int(v):,}"


# ---------- ราคา ----------
def hour_rate(h: int) -> int:
    return NIGHT_RATE if h >= LIGHT_HOUR else DAY_RATE


def calc_price(start: int, end: int) -> int:
    return sum(hour_rate(h) for h in range(start, end))


def price_breakdown(start: int, end: int) -> list[tuple[int, int]]:
    """[(เรต, จำนวนชั่วโมง)] เช่น 17-20 -> [(500,1),(700,2)]"""
    day = sum(1 for h in range(start, end) if h < LIGHT_HOUR)
    night = (end - start) - day
    out = []
    if day:
        out.append((DAY_RATE, day))
    if night:
        out.append((NIGHT_RATE, night))
    return out


def rate_card() -> str:
    return (f"ก่อน {hhmm(LIGHT_HOUR)} น. ชั่วโมงละ {money(DAY_RATE)} บาท\n"
            f"ตั้งแต่ {hhmm(LIGHT_HOUR)} น. ชั่วโมงละ {money(NIGHT_RATE)} บาท (รวมค่าไฟ)")


# ---------- ตารางว่าง ----------
def expire_stale(conn) -> None:
    ts = iso(now())
    conn.execute(
        "UPDATE bookings SET status = ?, updated_at = ? WHERE status = ? AND expires_at < ?",
        (EXPIRED, ts, PENDING_PAYMENT, ts),
    )


def first_bookable_hour(d: date) -> int | None:
    """ชั่วโมงแรกที่ยังจองได้ของวันนั้น (None = วันผ่านไปแล้ว/ปิดแล้ว)"""
    t = today()
    if d < t:
        return None
    if d == t:
        h = max(OPEN_HOUR, now().hour + 1)
        return h if h < CLOSE_HOUR else None
    return OPEN_HOUR


def taken_hours(d: date) -> dict[int, set[int]]:
    taken: dict[int, set[int]] = {fid: set() for fid, _, _ in FIELDS}
    with get_conn() as conn:
        expire_stale(conn)
        rows = conn.execute(
            f"SELECT field_id, start_hour, end_hour FROM bookings WHERE date = ? "
            f"AND status IN ({','.join('?' * len(ACTIVE_STATUSES))})",
            (d.isoformat(), *ACTIVE_STATUSES),
        ).fetchall()
    for r in rows:
        taken[r["field_id"]].update(range(r["start_hour"], r["end_hour"]))
    return taken


def day_grid(d: date) -> dict[int, dict[int, str]]:
    """{field: {hour: 'free'|'taken'|'past'}}"""
    taken = taken_hours(d)
    first = first_bookable_hour(d)
    grid = {}
    for fid, _, _ in FIELDS:
        row = {}
        for h in range(OPEN_HOUR, CLOSE_HOUR):
            if first is None or h < first:
                row[h] = "past"
            elif h in taken[fid]:
                row[h] = "taken"
            else:
                row[h] = "free"
        grid[fid] = row
    return grid


def to_ranges(hours) -> list[tuple[int, int]]:
    """[8,9,10,13] -> [(8,11),(13,14)]"""
    hours = sorted(hours)
    out: list[tuple[int, int]] = []
    for h in hours:
        if out and out[-1][1] == h:
            out[-1] = (out[-1][0], h + 1)
        else:
            out.append((h, h + 1))
    return out


def free_blocks(d: date, win_start: int = OPEN_HOUR, win_end: int = CLOSE_HOUR,
                min_len: int = 1) -> dict[int, list[tuple[int, int]]]:
    """ช่วงว่างต่อเนื่องของแต่ละสนามในกรอบเวลาที่กำหนด"""
    grid = day_grid(d)
    out = {}
    for fid, row in grid.items():
        free = [h for h, st in row.items() if st == "free" and win_start <= h < win_end]
        out[fid] = [(s, e) for s, e in to_ranges(free) if e - s >= min_len]
    return out


def free_fields_for(d: date, start: int, end: int) -> list[int]:
    grid = day_grid(d)
    return [fid for fid, row in grid.items()
            if all(row.get(h) == "free" for h in range(start, end))]


# ---------- ตรวจความถูกต้อง ----------
def validate_request(d: date, start: int, end: int) -> None:
    t = today()
    if d < t:
        raise BookingError(f"{th_date(d)} ผ่านไปแล้วครับ")
    if d > t + timedelta(days=MAX_DAYS_AHEAD):
        raise BookingError(f"จองล่วงหน้าได้ไม่เกิน {MAX_DAYS_AHEAD} วันครับ")
    if start < OPEN_HOUR or end > CLOSE_HOUR:
        raise BookingError(f"สนามเปิด {hhmm(OPEN_HOUR)}–{hhmm(CLOSE_HOUR)} น. ครับ")
    if end <= start:
        raise BookingError("เวลาสิ้นสุดต้องหลังเวลาเริ่มครับ")
    if end - start > MAX_HOURS:
        raise BookingError(f"จองได้สูงสุดครั้งละ {MAX_HOURS} ชั่วโมงครับ")
    first = first_bookable_hour(d)
    if first is None or start < first:
        raise BookingError("ช่วงเวลานี้ผ่านไปแล้วครับ")


def _new_id(conn, d: date) -> str:
    while True:
        bid = f"BK-{d:%Y%m%d}-{secrets.token_hex(2).upper()}"
        if not conn.execute("SELECT 1 FROM bookings WHERE id = ?", (bid,)).fetchone():
            return bid


def create_booking(field_id: int, d: date, start: int, end: int, name: str,
                   phone: str | None, channel: str, chat_user: str | None = None) -> dict:
    name = (name or "").strip()
    if not name:
        raise BookingError("กรุณาระบุชื่อผู้จองครับ")
    if field_id not in FIELD_NAMES:
        raise BookingError("ไม่พบสนามนี้ครับ (มีสนาม 1–6)")
    validate_request(d, start, end)
    with transaction() as conn:
        expire_stale(conn)
        clash = conn.execute(
            f"SELECT COUNT(*) FROM bookings WHERE field_id = ? AND date = ? "
            f"AND status IN ({','.join('?' * len(ACTIVE_STATUSES))}) "
            f"AND start_hour < ? AND end_hour > ?",
            (field_id, d.isoformat(), *ACTIVE_STATUSES, end, start),
        ).fetchone()[0]
        if clash:
            raise BookingError(f"{FIELD_NAMES[field_id]} ช่วง {slot_text(start, end)} ไม่ว่างแล้วครับ")
        created = now()
        bid = _new_id(conn, d)
        conn.execute(
            """INSERT INTO bookings(id, field_id, date, start_hour, end_hour, customer_name, phone,
                   channel, chat_user, amount, status, created_at, expires_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (bid, field_id, d.isoformat(), start, end, name[:60], (phone or None), channel,
             chat_user, calc_price(start, end), PENDING_PAYMENT, iso(created),
             iso(created + timedelta(minutes=HOLD_MINUTES)), iso(created)),
        )
    return get_booking(bid)


# ---------- อ่าน / เปลี่ยนสถานะ ----------
def _row_to_dict(r) -> dict:
    b = dict(r)
    b["date_obj"] = date.fromisoformat(b["date"])
    b["date_th"] = th_date(b["date_obj"])
    b["field_name"] = FIELD_NAMES.get(b["field_id"], f"สนาม {b['field_id']}")
    b["field_kind"] = FIELD_KINDS.get(b["field_id"], "")
    b["slot"] = slot_text(b["start_hour"], b["end_hour"])
    b["slot_short"] = f"{hhmm(b['start_hour'])}–{hhmm(b['end_hour'])}"
    b["date_short"] = f"{TH_DAYS_SHORT[b['date_obj'].weekday()]} {b['date_obj'].day} {TH_MONTHS[b['date_obj'].month - 1]}"
    b["status_th"] = STATUS_TH.get(b["status"], b["status"])
    b["slip_result_obj"] = json.loads(b["slip_result"]) if b.get("slip_result") else None
    return b


def get_booking(bid: str) -> dict | None:
    with get_conn() as conn:
        expire_stale(conn)
        r = conn.execute("SELECT * FROM bookings WHERE id = ?", (bid,)).fetchone()
    return _row_to_dict(r) if r else None


def list_bookings(status: str | None = None, d: date | None = None,
                  chat_user: str | None = None, limit: int = 300) -> list[dict]:
    sql, args = "SELECT * FROM bookings WHERE 1=1", []
    if status:
        sql += " AND status = ?"
        args.append(status)
    if d:
        sql += " AND date = ?"
        args.append(d.isoformat())
    if chat_user:
        sql += " AND chat_user = ?"
        args.append(chat_user)
    sql += " ORDER BY created_at DESC LIMIT ?"
    args.append(limit)
    with get_conn() as conn:
        expire_stale(conn)
        rows = conn.execute(sql, args).fetchall()
    return [_row_to_dict(r) for r in rows]


def bookings_on(d: date) -> list[dict]:
    with get_conn() as conn:
        expire_stale(conn)
        rows = conn.execute(
            f"SELECT * FROM bookings WHERE date = ? AND status IN "
            f"({','.join('?' * len(ACTIVE_STATUSES))}) ORDER BY field_id, start_hour",
            (d.isoformat(), *ACTIVE_STATUSES),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def change_status(bid: str, new_status: str, allowed_from: tuple[str, ...],
                  note: str | None = None) -> dict:
    with transaction() as conn:
        expire_stale(conn)
        r = conn.execute("SELECT status FROM bookings WHERE id = ?", (bid,)).fetchone()
        if not r:
            raise BookingError("ไม่พบรายการจอง")
        if r["status"] not in allowed_from:
            raise BookingError(f"เปลี่ยนสถานะไม่ได้ (สถานะปัจจุบัน: {STATUS_TH.get(r['status'])})")
        conn.execute(
            "UPDATE bookings SET status = ?, admin_note = COALESCE(?, admin_note), updated_at = ? "
            "WHERE id = ?",
            (new_status, note, iso(now()), bid),
        )
    return get_booking(bid)


def stats() -> dict:
    t = today().isoformat()
    with get_conn() as conn:
        expire_stale(conn)
        q = lambda sql, *a: conn.execute(sql, a).fetchone()[0]
        return {
            "waiting_admin": q("SELECT COUNT(*) FROM bookings WHERE status = ?", SLIP_VERIFIED),
            "pending_payment": q("SELECT COUNT(*) FROM bookings WHERE status = ?", PENDING_PAYMENT),
            "today_confirmed": q("SELECT COUNT(*) FROM bookings WHERE status = ? AND date = ?",
                                 CONFIRMED, t),
            "today_revenue": q("SELECT COALESCE(SUM(amount),0) FROM bookings WHERE status = ? "
                               "AND date = ?", CONFIRMED, t),
            "fraud_alerts": q("SELECT COUNT(*) FROM slip_checks WHERE ok = 0 AND created_at >= ?",
                              iso(now() - timedelta(days=1))),
        }

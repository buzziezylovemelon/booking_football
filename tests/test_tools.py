"""LangChain tools: เรียกตรงด้วย .invoke() โดยไม่ใช้ LLM"""
import pytest

pytest.importorskip("langchain_core")

from app import booking as B  # noqa: E402
from app import chat  # noqa: E402
from app.agent import tools as T  # noqa: E402
from conftest import future  # noqa: E402


def cfg(user="test:A"):
    return {"configurable": {"user_key": user}}


def call(tool, args, user="test:A"):
    """เรียกแบบ tool call (เหมือน agent เรียก) ได้ ToolMessage ที่มี artifact"""
    return tool.invoke({"name": tool.name, "args": args, "id": "call-1", "type": "tool_call"},
                       config=cfg(user))


# ---------------- schema ----------------
def test_six_tools_with_examples_and_no_user_arg():
    assert len(T.ALL_TOOLS) == 6
    for t in T.ALL_TOOLS:
        assert "ตัวอย่าง" in t.description, t.name
        assert "config" not in t.args, t.name          # LLM เลือกผู้ใช้เองไม่ได้


# ---------------- get_availability ----------------
def test_availability_whole_day():
    d = future(5)
    B.create_booking(1, d, 18, 20, "x", None, "web")
    out = T.get_availability.invoke({"date": d.isoformat()})
    assert "สนาม 1: 08:00–18:00, 20:00–24:00" in out
    assert "สนาม 6: 08:00–24:00" in out


def test_availability_slot_lists_free_fields_and_price():
    d = future(5)
    B.create_booking(1, d, 18, 20, "x", None, "web")
    out = T.get_availability.invoke({"date": d.isoformat(), "start": 18, "end": 20})
    assert "สนาม 1" not in out.split("|")[0] and "สนาม 2" in out
    assert "1,400" in out


def test_availability_taken_field_suggests_alternatives():
    d = future(5)
    B.create_booking(2, d, 20, 22, "x", None, "web")
    out = T.get_availability.invoke({"date": d.isoformat(), "start": 20, "end": 22, "field": 2})
    assert "ไม่ว่าง" in out and "ช่วงเวลาเดียวกันยังว่าง" in out


def test_availability_min_hours():
    d = future(5)
    B.create_booking(3, d, 20, 21, "x", None, "web")
    out = T.get_availability.invoke({"date": d.isoformat(), "min_hours": 3, "field": 3})
    assert "08:00–20:00" in out and "21:00–24:00" in out


@pytest.mark.parametrize("args, msg", [
    ({"date": "12/12/2026"}, "YYYY-MM-DD"),
    ({"date": "FUTURE", "start": 7, "end": 9}, "เวลาต้องอยู่ในช่วง"),
    ({"date": "FUTURE", "field": 9}, "มีสนาม 1-6"),
    ({"date": "FUTURE", "start": "สองทุ่ม"}, ""),          # ชนิดผิด -> ข้อความ ไม่ crash
])
def test_bad_args_return_message_not_crash(args, msg):
    args = {k: (future(5).isoformat() if v == "FUTURE" else v) for k, v in args.items()}
    out = call(T.get_availability, args).content
    assert isinstance(out, str) and msg in out


def test_availability_without_date_shows_today_and_says_so():
    out = T.get_availability.invoke({"start": 22, "end": 24})
    assert "ไม่ได้ระบุวัน" in out


def test_past_date_is_closed():
    out = T.get_availability.invoke({"date": future(-1).isoformat()})
    assert "ปิดรับจอง" in out


# ---------------- search_rules / quote_price ----------------
def test_search_rules():
    out = T.search_rules.invoke({"question": "ห้ามใส่ปุ่มเหล็กใช่ไหม"})
    assert "[รองเท้าและการแต่งกาย]" in out


def test_quote_price():
    assert "1,200" in T.quote_price.invoke({"start": 17, "end": 19})
    assert "เวลาต้องอยู่ในช่วง" in call(T.quote_price, {"start": 20, "end": 18}).content


# ---------------- check_camera ----------------
def test_camera_one_field_has_image_artifact():
    msg = call(T.check_camera, {"field": 1})
    assert "สนาม 1" in msg.content
    assert msg.artifact and msg.artifact[0]["type"] == "image"


def test_camera_all_fields_summary():
    msg = call(T.check_camera, {})
    assert len(msg.content.splitlines()) == 6 and msg.artifact == []


# ---------------- check_booking_status ----------------
def test_status_only_shows_own_bookings():
    b = B.create_booking(4, future(5), 18, 20, "บัส", None, "chat", chat_user="test:A")
    mine = call(T.check_booking_status, {}, user="test:A")
    assert b["id"] in mine.content
    assert mine.artifact and mine.artifact[0]["path"] == f"/pay/{b['id']}"   # ยังรอชำระ
    other = call(T.check_booking_status, {}, user="test:B")
    assert b["id"] not in other.content


def test_status_bad_id_format():
    assert "รูปแบบ" in call(T.check_booking_status, {"booking_id": "123"}).content


# ---------------- prepare_booking ----------------
def test_prepare_booking_makes_draft_only_then_user_confirms():
    d = future(5)
    out = call(T.prepare_booking, {"field": 2, "date": d.isoformat(), "start": 20, "end": 22,
                                   "name": "บัส"}).content
    assert "สรุปรายการจอง" in out and "1,400" in out
    assert B.list_bookings(chat_user="test:A") == []                 # ยังไม่ล็อกคิว
    assert chat._get_session("test:A").awaiting == "confirm"
    chat.handle("test:A", "ยืนยัน")                                   # ลูกค้ายืนยันเอง
    [b] = B.list_bookings(chat_user="test:A")
    assert (b["field_id"], b["start_hour"], b["end_hour"]) == (2, 20, 22)


def test_prepare_booking_without_name_asks_for_it():
    out = call(T.prepare_booking, {"field": 2, "date": future(5).isoformat(), "start": 20,
                                   "end": 21}).content
    assert "ขอชื่อผู้จอง" in out
    assert chat._get_session("test:A").awaiting == "name"


def test_prepare_booking_taken_slot():
    d = future(5)
    B.create_booking(2, d, 20, 22, "x", None, "web")
    out = call(T.prepare_booking, {"field": 2, "date": d.isoformat(), "start": 20, "end": 22,
                                   "name": "บัส"}).content
    assert "ไม่ว่าง" in out
    assert chat._get_session("test:A").awaiting != "confirm"


# ---------------- datetime_hint (ใช้ในขั้น 4) ----------------
def test_datetime_hint():
    from datetime import date
    hint = T.datetime_hint("จองสนาม 2 พรุ่งนี้ 2 ทุ่ม ชื่อบัส", today=date(2026, 12, 11))
    assert "2026-12-12" in hint and "เวลาเริ่ม = 20" in hint
    assert "สนาม = 2" in hint and "ชื่อผู้จอง = บัส" in hint

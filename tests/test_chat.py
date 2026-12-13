"""บทสนทนากับบอต (ปิด LLM: ทดสอบเฉพาะส่วนกฎ ซึ่งต้องให้ผลแน่นอน)"""
from app import booking as B
from app import chat
from conftest import future

USER = "test:user1"


def say(msg: str, user: str = USER) -> list[dict]:
    return chat.handle(user, msg, channel="chat")


def text_of(msgs: list[dict]) -> str:
    return "\n".join(m.get("text", "") for m in msgs)


def test_greeting_shows_help():
    assert "พิมพ์ถามได้เลย" in text_of(say("สวัสดี"))


def test_availability_lists_fields():
    out = text_of(say("พรุ่งนี้มีสนามไหนว่างบ้าง"))
    assert B.th_date(future(1)) in out
    assert "สนามว่าง" in out


def test_full_booking_flow_creates_pending_booking():
    out = text_of(say("จองสนาม 2 พรุ่งนี้ 19:00-21:00"))
    assert "ขอชื่อผู้จอง" in out
    out = text_of(say("บัส"))
    assert "1,400" in out and "ยืนยัน" in out
    msgs = say("ยืนยัน")
    links = [m for m in msgs if m["type"] == "link"]
    assert links and links[0]["path"].startswith("/pay/BK-")
    [b] = B.list_bookings(chat_user=USER)
    assert (b["field_id"], b["start_hour"], b["end_hour"], b["status"]) == (2, 19, 21,
                                                                            B.PENDING_PAYMENT)


def test_asks_for_missing_date_then_defaults_one_hour():
    assert "วันไหน" in text_of(say("จองสนาม 2 สองทุ่ม"))
    out = text_of(say("พรุ่งนี้"))
    assert "1 ชั่วโมง" in out
    assert "20:00–21:00" in out


def test_taken_slot_suggests_alternatives():
    B.create_booking(2, future(1), 19, 21, "ทีมอื่น", None, "web")
    out = text_of(say("จองสนาม 2 พรุ่งนี้ 19:00-21:00"))
    assert "ไม่ว่าง" in out
    assert "ช่วงเวลาเดียวกันยังว่าง" in out


def test_cancel_clears_draft():
    say("จองสนาม 2 พรุ่งนี้ 19:00-21:00 ชื่อบัส")
    assert "ยกเลิก" in text_of(say("ยกเลิก"))
    assert not B.list_bookings(chat_user=USER)


def test_rules_question_uses_rule_document():
    assert "รองเท้า" in text_of(say("ห้ามใส่ปุ่มเหล็กใช่ไหม"))


def test_cancel_policy_question_is_not_a_booking():
    out = text_of(say("ยกเลิกการจองได้ไหม คืนเงินไหม"))
    assert "24 ชั่วโมง" in out
    assert "วันไหน" not in out


def test_price_for_range():
    assert "1,200" in text_of(say("17:00-19:00 ราคาเท่าไหร่"))


def test_status_lists_own_bookings():
    say("จองสนาม 3 พรุ่งนี้ 10:00-12:00 ชื่อต้น")
    say("ยืนยัน")
    [b] = B.list_bookings(chat_user=USER)
    assert b["id"] in text_of(say("สถานะการจอง"))
    assert "ยังไม่มีการจอง" in text_of(say("สถานะการจอง", user="test:other"))


def test_camera_returns_image():
    msgs = say("ตอนนี้สนาม 1 มีคนเล่นไหม")
    assert any(m["type"] == "image" for m in msgs)


def test_users_do_not_share_drafts():
    say("จองสนาม 2 พรุ่งนี้ 19:00-21:00", user="test:a")
    assert "วันไหน" in text_of(say("จองสนาม 5", user="test:b"))

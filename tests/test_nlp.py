"""ตัวแปลงภาษาพูดไทย -> วัน/เวลา/สนาม (ใช้วันอ้างอิงตายตัว: ศุกร์ 11 ธ.ค. 2026)"""
from datetime import date

import pytest

from app.nlp import extract

TODAY = date(2026, 12, 11)  # วันศุกร์


@pytest.mark.parametrize("text, exp_date, exp_start, exp_end", [
    ("วันที่ 7 เดือน 12 ว่างไหม", date(2027, 12, 7), None, None),   # ผ่านไปแล้วปีนี้ -> ปีหน้า
    ("ศุกร์หน้า 2 ทุ่มว่างไหม", date(2026, 12, 18), 20, None),
    ("วันจันทร์หน้าว่างไหม", date(2026, 12, 14), None, None),      # สัปดาห์หน้า ไม่ใช่อีก 10 วัน
    ("พฤหัสหน้า 6 โมงเย็น", date(2026, 12, 17), 18, None),
    ("อาทิตย์หน้า", date(2026, 12, 20), None, None),
    ("เสาร์นี้มีสนามไหนว่างบ้าง กี่โมง", date(2026, 12, 12), None, None),
    ("จองสนาม 3 พรุ่งนี้ 19:00-21:00 ชื่อบัส", date(2026, 12, 12), 19, 21),
    ("จองสนามสอง สองทุ่มถึงสี่ทุ่ม", None, 20, 22),
    ("15 ธ.ค. 69 บ่าย 3 โมง 2 ชม", date(2026, 12, 15), 15, 17),
    ("วันนี้ 6 โมงเย็น", date(2026, 12, 11), 18, None),
    ("20/12 18-20", date(2026, 12, 20), 18, 20),
    ("เดือนหน้าวันที่ 3 ช่วงเย็น", date(2027, 1, 3), None, None),
    ("8 โมงเช้า ถึง เที่ยง", None, 8, 12),
    ("ทุ่มนึง ชั่วโมงเดียว", None, 19, 20),
    ("4 ทุ่มถึงเที่ยงคืน", None, 22, 24),
    ("มะรืนนี้ 10 โมง", date(2026, 12, 13), 10, None),
    ("๒๐/๑๒ ๑๙:๐๐", date(2026, 12, 20), 19, None),            # เลขไทย
])
def test_date_and_time(text, exp_date, exp_start, exp_end):
    e = extract(text, TODAY)
    assert (e.date, e.start, e.end) == (exp_date, exp_start, exp_end)


def test_window_after_with_duration():
    e = extract("พรุ่งนี้หลัง 2 ทุ่ม มีสนามไหนว่างติดกัน 2 ชั่วโมงบ้าง", TODAY)
    assert e.date == date(2026, 12, 12)
    assert e.window == (20, 24)
    assert e.duration == 2
    assert e.start is None


def test_window_before_and_weekday():
    e = extract("ก่อน 5 โมงเย็นวันอาทิตย์", TODAY)
    assert e.date == date(2026, 12, 13)
    assert e.window == (8, 17)


def test_period_word():
    assert extract("คืนนี้ว่างไหม", TODAY).window == (18, 24)
    e = extract("มีสนามว่างตอนบ่ายวันอาทิตย์ไหม", TODAY)
    assert e.start is None and e.window == (12, 17)
    assert extract("บ่ายโมงว่างไหม", TODAY).start == 13


def test_field_name_phone():
    e = extract("จองสนาม 3 พรุ่งนี้ 19:00-21:00 ชื่อบัส 081-234-5678", TODAY)
    assert e.field == 3
    assert e.name == "บัส"
    assert e.phone == "0812345678"


def test_booking_id():
    assert extract("เช็คสถานะ bk-20261212-ab12", TODAY).booking_id == "BK-20261212-AB12"


@pytest.mark.parametrize("text", [
    "ห้ามใส่ปุ่มเหล็กใช่ไหม",
    "สามารถจองล่วงหน้าได้กี่วัน",     # "สาม" ใน "สามารถ" ต้องไม่กลายเป็นเลข 3
    "ห้ามสูบบุหรี่ใช่ไหม",            # "ห้า" ใน "ห้าม" ต้องไม่กลายเป็นเลข 5
])
def test_no_false_slot_info(text):
    e = extract(text, TODAY)
    assert not e.has_slot_info

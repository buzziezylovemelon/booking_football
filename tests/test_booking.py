"""ราคา ตารางว่าง การจอง การหมดเวลา และการเปลี่ยนสถานะ"""
from datetime import datetime, timedelta

import pytest

from app import booking as B
from app.db import get_conn
from conftest import future


# ---------- ราคา ----------
def test_hour_rate_boundary():
    assert B.hour_rate(17) == 500
    assert B.hour_rate(18) == 700


@pytest.mark.parametrize("start, end, total", [(8, 10, 1000), (17, 19, 1200), (18, 20, 1400),
                                               (22, 24, 1400)])
def test_calc_price(start, end, total):
    assert B.calc_price(start, end) == total


def test_price_breakdown():
    assert B.price_breakdown(17, 20) == [(500, 1), (700, 2)]


def test_to_ranges():
    assert B.to_ranges([8, 9, 10, 13, 14, 20]) == [(8, 11), (13, 15), (20, 21)]


# ---------- สร้างการจอง ----------
def test_create_booking_locks_slot():
    d = future(5)
    b = B.create_booking(2, d, 18, 20, "บัส", "0812345678", "web")
    assert b["status"] == B.PENDING_PAYMENT
    assert b["amount"] == 1400
    created = datetime.fromisoformat(b["created_at"])
    assert datetime.fromisoformat(b["expires_at"]) - created == timedelta(minutes=15)
    assert 2 not in B.free_fields_for(d, 18, 20)
    assert 2 in B.free_fields_for(d, 20, 22)


def test_overlap_rejected_but_adjacent_and_other_field_ok():
    d = future(5)
    B.create_booking(2, d, 18, 20, "A", None, "web")
    with pytest.raises(B.BookingError):
        B.create_booking(2, d, 19, 21, "B", None, "web")
    B.create_booking(2, d, 20, 22, "C", None, "web")       # ต่อท้ายพอดี ได้
    B.create_booking(3, d, 18, 20, "D", None, "web")       # สนามอื่น ได้


@pytest.mark.parametrize("field, days, start, end, name", [
    (1, -1, 18, 19, "x"),     # วันที่ผ่านไปแล้ว
    (1, 61, 18, 19, "x"),     # เกิน 60 วัน
    (1, 5, 7, 9, "x"),        # ก่อนสนามเปิด
    (1, 5, 23, 25, "x"),      # เลยเที่ยงคืน
    (1, 5, 10, 17, "x"),      # เกิน 6 ชั่วโมง
    (1, 5, 20, 20, "x"),      # เวลาจบไม่หลังเวลาเริ่ม
    (9, 5, 18, 19, "x"),      # ไม่มีสนามนี้
    (1, 5, 18, 19, "  "),     # ไม่มีชื่อ
])
def test_invalid_requests(field, days, start, end, name):
    with pytest.raises(B.BookingError):
        B.create_booking(field, future(days), start, end, name, None, "web")


def test_pending_booking_expires_and_frees_slot():
    d = future(5)
    b = B.create_booking(4, d, 18, 20, "บัส", None, "web")
    past = B.iso(B.now() - timedelta(minutes=1))
    with get_conn() as conn:
        conn.execute("UPDATE bookings SET expires_at = ? WHERE id = ?", (past, b["id"]))
    assert B.get_booking(b["id"])["status"] == B.EXPIRED
    assert 4 in B.free_fields_for(d, 18, 20)


def test_free_blocks_lists_every_long_enough_gap():
    d = future(5)
    B.create_booking(1, d, 20, 21, "x", None, "web")
    assert B.free_blocks(d, 18, 24, min_len=2)[1] == [(18, 20), (21, 24)]
    assert B.free_blocks(d, 18, 24, min_len=3)[1] == [(21, 24)]


# ---------- เปลี่ยนสถานะ ----------
def test_approve_only_after_slip_verified():
    b = B.create_booking(1, future(5), 18, 19, "x", None, "web")
    with pytest.raises(B.BookingError):
        B.change_status(b["id"], B.CONFIRMED, (B.SLIP_VERIFIED,))
    with get_conn() as conn:
        conn.execute("UPDATE bookings SET status = ? WHERE id = ?", (B.SLIP_VERIFIED, b["id"]))
    assert B.change_status(b["id"], B.CONFIRMED, (B.SLIP_VERIFIED,))["status"] == B.CONFIRMED


def test_cancel_releases_slot():
    d = future(5)
    b = B.create_booking(1, d, 18, 19, "x", None, "web")
    B.change_status(b["id"], B.CANCELLED, B.ACTIVE_STATUSES, "test")
    assert 1 in B.free_fields_for(d, 18, 19)

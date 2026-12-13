"""ตรวจสลิป: ธนาคารจำลอง 7 แบบ, สลิปธนาคารไทยจริง (QR มาตรฐาน ธปท.), กันสลิปซ้ำ, QR พร้อมเพย์"""
import io

import pytest

from app import booking as B
from app import slip as S
from conftest import future


@pytest.fixture
def booking():
    return B.create_booking(4, future(5), 18, 20, "บัส", None, "web")


# ---------- สลิปทดสอบ (ธนาคารจำลอง) ----------
@pytest.mark.parametrize("kind, ok, reason", [
    ("valid", True, "ผ่าน"),
    ("wrong_amount", False, "ยอดเงิน"),
    ("wrong_receiver", False, "บัญชี"),
    ("tampered", False, "ถูกแก้ไข"),
    ("duplicate", False, "ซ้ำ"),
    ("old", False, "สลิปเก่า"),
    ("no_qr", False, "QR"),
])
def test_demo_slip_kinds(booking, kind, ok, reason):
    result = S.verify_slip(S.make_test_slip(booking, kind), booking)
    assert result["ok"] is ok
    assert reason in result["summary"]


def test_valid_slip_moves_booking_to_verified(booking):
    result = S.process_slip_upload(booking, S.make_test_slip(booking, "valid"))
    assert result["ok"]
    assert B.get_booking(booking["id"])["status"] == B.SLIP_VERIFIED


def test_same_slip_cannot_pay_two_bookings(booking):
    img = S.make_test_slip(booking, "valid")
    assert S.process_slip_upload(booking, img)["ok"]
    other = B.create_booking(5, future(5), 18, 20, "บัส", None, "web")
    result = S.process_slip_upload(other, img)
    assert not result["ok"]
    assert B.get_booking(other["id"])["status"] == B.PENDING_PAYMENT


def test_failed_checks_are_logged(booking):
    S.process_slip_upload(booking, S.make_test_slip(booking, "wrong_amount"))
    S.process_slip_upload(booking, S.make_test_slip(booking, "tampered"))
    alerts = S.recent_failed_checks()
    assert alerts[0]["booking_id"] == booking["id"]
    assert alerts[0]["count"] == 2                      # รวมเป็นแถวเดียวต่อการจอง


def test_non_image_rejected(booking):
    result = S.verify_slip(b"not an image", booking)
    assert not result["ok"]


def test_promptpay_qr_is_not_a_slip(booking):
    result = S.verify_slip(S.promptpay_png(booking["amount"]), booking)
    assert not result["ok"]


# ---------- สลิปธนาคารไทยจริง (สร้างข้อมูลสังเคราะห์ตามมาตรฐาน ไม่ใช้สลิปจริงของใคร) ----------
def _real_slip_payload(ref="A1234567890BCDEFG", bank="004"):
    inner = S._tlv("00", "000001") + S._tlv("01", bank) + S._tlv("02", ref)
    body = S._tlv("00", inner) + S._tlv("51", "TH") + "9104"
    return body + S._crc16(body)


def _qr_png(text: str) -> bytes:
    buf = io.BytesIO()
    S._qr_image(text, box=6).save(buf, "PNG")
    return buf.getvalue()


def test_parse_real_slip_qr():
    p = S.parse_thai_slip_qr(_real_slip_payload())
    assert p == {"bank_code": "004", "bank_name": "กสิกรไทย", "ref": "A1234567890BCDEFG",
                 "crc_ok": True}


def test_real_slip_qr_tamper_detected():
    payload = _real_slip_payload()
    tampered = payload.replace("A1234567890", "B1234567890")
    assert S.parse_thai_slip_qr(tampered)["crc_ok"] is False


def test_real_slip_passes_basic_checks_and_flags_admin(booking):
    result = S.verify_slip(_qr_png(_real_slip_payload()), booking)
    assert result["ok"]
    assert result["mode"] == "real_unverified"
    assert any("แอดมิน" in w for w in result["warnings"])


def test_real_slip_reuse_rejected(booking):
    img = _qr_png(_real_slip_payload())
    assert S.process_slip_upload(booking, img)["ok"]
    other = B.create_booking(5, future(5), 18, 20, "บัส", None, "web")
    assert not S.process_slip_upload(other, img)["ok"]


# ---------- QR พร้อมเพย์ ----------
def test_promptpay_payload_known_value():
    assert S.promptpay_payload(1400) == (
        "00020101021229370016A00000067701011101130066812345678"
        "530376454071400.005802TH630450BF")

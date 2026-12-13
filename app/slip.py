"""ตรวจสลิปโอนเงิน (โหมด demo) + สร้างสลิปทดสอบ + QR พร้อมเพย์

ข้อจำกัดของสลิปจริง: QR บนสลิปธนาคารจริงมีแค่ "เลขอ้างอิงธุรกรรม" ไม่มียอดเงิน/ชื่อ
การตรวจยอดเงินจริงต้องส่งเลขนั้นไปถาม API ธนาคารหรือผู้ให้บริการตรวจสลิป

ใน demo นี้ "ธนาคารจำลอง" ใส่ข้อมูลธุรกรรมไว้ใน QR พร้อมลายเซ็น HMAC
การตรวจลายเซ็นจึงทำหน้าที่แทน "การยืนยันกับธนาคาร" — ถ้ามีคนแก้ยอดเงินใน QR ลายเซ็นจะไม่ตรง
ถ้าจะต่อ API จริง ให้เปลี่ยนเฉพาะฟังก์ชัน bank_lookup()
"""
import hashlib
import hmac
import io
import json
import secrets
from datetime import datetime, timedelta
from urllib.parse import quote, unquote

import cv2
import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFont

from .booking import PENDING_PAYMENT, SLIP_VERIFIED, iso, now
from .config import (DEMO_BANK_SECRET, PROMPTPAY_ID, RECEIVER_ACCOUNT, RECEIVER_NAME, SLIP_DIR,
                     TZ)
from .db import get_conn, transaction

PREFIX = "DEMOSLIP1"
SIGNED_KEYS = ("ref", "amt", "from", "to", "acct", "ts")
USED_REF_FOR_DEMO = "DEMO-REF-ALREADY-USED-0001"

TEST_SLIP_KINDS = {
    "valid": "สลิปถูกต้อง (ควรผ่าน)",
    "wrong_amount": "ยอดเงินไม่ครบ",
    "wrong_receiver": "โอนผิดบัญชี",
    "tampered": "ตัดต่อแก้ยอดเงิน",
    "duplicate": "สลิปซ้ำ (เคยใช้แล้ว)",
    "old": "สลิปเก่าก่อนจอง",
    "no_qr": "ไม่มี QR Code",
}


# ======================= ธนาคารจำลอง =======================
def _sign(d: dict) -> str:
    msg = "|".join(f"{k}={d[k]}" for k in SIGNED_KEYS)
    return hmac.new(DEMO_BANK_SECRET.encode(), msg.encode(), hashlib.sha256).hexdigest()[:24]


def build_payload(d: dict) -> str:
    d = {k: str(d[k]) for k in SIGNED_KEYS}
    d["sig"] = _sign(d)
    return PREFIX + "|" + "|".join(f"{k}={quote(d[k])}" for k in (*SIGNED_KEYS, "sig"))


def parse_payload(text: str) -> dict | None:
    if not text or not text.startswith(PREFIX + "|"):
        return None
    out = {}
    for part in text.split("|")[1:]:
        if "=" not in part:
            return None
        k, v = part.split("=", 1)
        out[k] = unquote(v)
    if any(k not in out for k in (*SIGNED_KEYS, "sig")):
        return None
    return out


def bank_lookup(data: dict) -> bool:
    """จำลองการถามธนาคารว่าธุรกรรมนี้มีจริงและข้อมูลไม่ถูกแก้ (ตรวจลายเซ็น)"""
    return hmac.compare_digest(_sign(data), data.get("sig", ""))


# ======================= อ่าน QR =======================
def _qr_variants(img):
    """ภาพหลายแบบให้ตัวอ่าน QR ลอง (ตัวอ่านของ OpenCV พลาดบางลาย/บางขนาด)"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    yield img
    yield gray
    for f in (1.5, 2, 3, 0.75):
        interp = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
        yield cv2.resize(gray, None, fx=f, fy=f, interpolation=interp)
    yield cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    yield cv2.copyMakeBorder(gray, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)


def decode_qr(image_bytes: bytes) -> str | None:
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    detectors = [cv2.QRCodeDetector()]
    if hasattr(cv2, "QRCodeDetectorAruco"):   # ตัวอ่านสำรอง จับบางลายที่ตัวแรกพลาด
        detectors.append(cv2.QRCodeDetectorAruco())
    for det in detectors:
        for v in _qr_variants(img):
            try:
                data, _, _ = det.detectAndDecode(v)
            except cv2.error:
                data = ""
            if data:
                return data
    return None


def is_image(data: bytes) -> bool:
    try:
        Image.open(io.BytesIO(data)).verify()
        return True
    except Exception:
        return False



# ======================= สลิปธนาคารจริง (QR มาตรฐาน ธปท.) =======================
# QR มุมสลิปของธนาคารไทยเป็นรูปแบบ TLV เดียวกับ EMVCo:
#   00 = ข้อมูลธุรกรรม -> {00: API ID "000001", 01: รหัสธนาคารผู้โอน, 02: เลขอ้างอิงธุรกรรม}
#   51 = ประเทศ "TH", 91 = CRC16
# ไม่มียอดเงิน/ชื่อผู้โอน/ผู้รับ — ต้องเอาเลขอ้างอิงไปถามธนาคารหรือผู้ให้บริการ (SlipOK, EasySlip)
THAI_BANKS = {
    "002": "กรุงเทพ", "004": "กสิกรไทย", "006": "กรุงไทย", "011": "ทหารไทยธนชาต",
    "014": "ไทยพาณิชย์", "022": "ซีไอเอ็มบี ไทย", "024": "ยูโอบี", "025": "กรุงศรีอยุธยา",
    "030": "ออมสิน", "033": "อาคารสงเคราะห์", "034": "ธ.ก.ส.", "065": "ธนชาต",
    "066": "อิสลามแห่งประเทศไทย", "067": "ทิสโก้", "069": "เกียรตินาคินภัทร",
    "070": "ไอซีบีซี (ไทย)", "071": "ไทยเครดิต", "073": "แลนด์ แอนด์ เฮ้าส์",
}


def _parse_tlv(text: str) -> dict | None:
    out, i = {}, 0
    while i < len(text):
        if i + 4 > len(text) or not text[i + 2:i + 4].isdigit():
            return None
        tag, ln = text[i:i + 2], int(text[i + 2:i + 4])
        if i + 4 + ln > len(text):
            return None
        out[tag] = text[i + 4:i + 4 + ln]
        i += 4 + ln
    return out


def parse_thai_slip_qr(text: str) -> dict | None:
    """คืน {bank_code, bank_name, ref, crc_ok} ถ้าเป็น QR สลิปธนาคารไทย"""
    top = _parse_tlv(text or "")
    if not top or "00" not in top or top.get("51") != "TH":
        return None
    inner = _parse_tlv(top["00"])
    if not inner or inner.get("00") != "000001" or not inner.get("02"):
        return None
    crc_ok = False
    pos = text.rfind("9104")
    if "91" in top and pos != -1 and pos + 8 == len(text):
        crc_ok = _crc16(text[:pos + 4]) == top["91"].upper()
    code = inner.get("01", "")
    return {"bank_code": code, "bank_name": THAI_BANKS.get(code, f"รหัส {code}"),
            "ref": inner["02"], "crc_ok": crc_ok}


def real_slip_lookup(parsed: dict) -> dict | None:
    """จุดเสียบ API ตรวจสลิปจริง (SlipOK / EasySlip)

    ส่ง parsed["ref"] ไปถาม แล้วคืน {"amount": float, "receiver_name": str,
    "receiver_account": str, "sender_name": str, "ts": datetime}
    ตอนนี้ยังไม่ได้เชื่อม -> คืน None = ให้แอดมินตรวจยอดจากรูปสลิปเอง
    """
    return None


def _check_used(ref: str) -> dict | None:
    with get_conn() as conn:
        return conn.execute("SELECT booking_id FROM used_slips WHERE ref = ?", (ref,)).fetchone()


def _verify_real_slip(parsed: dict, booking: dict, add, fail, checks, warnings) -> dict:
    add("QR เป็นสลิปธนาคารไทย (มาตรฐาน ธปท.)", True, f"ธนาคารผู้โอน: {parsed['bank_name']}")
    if not add("QR ไม่ถูกดัดแปลง (checksum)", parsed["crc_ok"],
               "" if parsed["crc_ok"] else "checksum ของ QR ไม่ตรง",
               "QR บนสลิปถูกดัดแปลง"):
        return fail("QR บนสลิปถูกดัดแปลง (checksum ไม่ตรง)")

    ref = f"{parsed['bank_code']}:{parsed['ref']}"
    used = _check_used(ref)
    add("เลขอ้างอิงยังไม่เคยถูกใช้", used is None,
        "" if used is None else f"ถูกใช้กับ {used['booking_id']} แล้ว",
        "สลิปนี้เคยถูกใช้แล้ว (สลิปซ้ำ)")

    info = real_slip_lookup(parsed)
    mode = "real_api" if info else "real_unverified"
    if info:   # มี API: ตรวจยอด/ผู้รับ/เวลาได้ครบเหมือนธนาคารจำลอง
        add("บัญชีผู้รับตรงกับบัญชีสนาม", info["receiver_account"] == RECEIVER_ACCOUNT,
            f"ผู้รับ: {info['receiver_name']}", "โอนเข้าบัญชีที่ไม่ใช่ของสนาม")
        add("ยอดเงินตรงกับยอดจอง", abs(info["amount"] - booking["amount"]) < 0.01,
            f"ในสลิป {info['amount']:,.2f} บาท / ต้องชำระ {booking['amount']:,.2f} บาท",
            "ยอดเงินไม่ตรงกับยอดจอง")
    else:
        warnings.append(f"สลิปธนาคารจริง: ยังไม่ได้ยืนยันยอดเงินกับธนาคาร — แอดมินต้องดูรูปสลิปว่า "
                        f"ยอด {booking['amount']:,} บาท และผู้รับคือ {RECEIVER_NAME} "
                        f"({RECEIVER_ACCOUNT}) ก่อนกดยืนยัน")

    ok = all(c["ok"] for c in checks)
    summary = ("สลิปผ่านการตรวจสอบเบื้องต้น (รอแอดมินตรวจยอด)" if ok and mode == "real_unverified"
               else "สลิปผ่านการตรวจสอบอัตโนมัติ" if ok
               else "สลิปไม่ผ่าน: " + ", ".join(c["fail"] for c in checks if not c["ok"]))
    return {"ok": ok, "ref": ref, "data": {"bank": parsed["bank_name"]}, "checks": checks,
            "warnings": warnings, "summary": summary, "mode": mode}


# ======================= ตรวจสลิป =======================
def _norm(s: str) -> str:
    return "".join((s or "").lower().split())


def verify_slip(image_bytes: bytes, booking: dict) -> dict:
    """คืน {ok, ref, data, checks:[{label, ok, detail}], warnings:[...], summary}"""
    checks, warnings = [], []

    def add(label, ok, detail="", fail_msg=None):
        checks.append({"label": label, "ok": ok, "detail": detail, "fail": fail_msg or label})
        return ok

    def fail(summary):
        return {"ok": False, "ref": None, "data": None, "checks": checks,
                "warnings": warnings, "summary": summary, "mode": None}

    if not is_image(image_bytes):
        add("ไฟล์เป็นรูปภาพ", False, "ไฟล์ไม่ใช่รูปภาพ")
        return fail("ไฟล์ที่อัปโหลดไม่ใช่รูปภาพ")

    raw = decode_qr(image_bytes)
    if not add("พบ QR Code บนสลิป", bool(raw),
               "" if raw else "ไม่พบ QR — สลิปจริงทุกธนาคารต้องมี QR ตรวจสอบ"):
        return fail("ไม่พบ QR Code บนสลิป (อาจเป็นสลิปปลอม/ภาพไม่ชัด)")

    data = parse_payload(raw)
    if data is None:
        real = parse_thai_slip_qr(raw)
        if real:
            return _verify_real_slip(real, booking, add, fail, checks, warnings)
    if not add("QR เป็นข้อมูลสลิปธนาคาร", data is not None,
               "" if data else "QR นี้ไม่ใช่ QR ของสลิปโอนเงิน (เช่น เป็น QR พร้อมเพย์สำหรับจ่าย)"):
        return fail("QR บนรูปไม่ใช่ QR ของสลิปโอนเงิน")

    bank_ok = bank_lookup(data)
    if not add("ยืนยันธุรกรรมกับธนาคาร (จำลอง)", bank_ok,
               "" if bank_ok else "ลายเซ็นธนาคารไม่ตรง — ข้อมูลใน QR ถูกแก้ไข",
               "ข้อมูลในสลิปถูกแก้ไข"):
        return fail("ข้อมูลในสลิปถูกแก้ไข (ยืนยันกับธนาคารไม่ผ่าน)")

    ref = data["ref"]
    receiver_ok = data["acct"] == RECEIVER_ACCOUNT and _norm(data["to"]) == _norm(RECEIVER_NAME)
    add("บัญชีผู้รับตรงกับบัญชีสนาม", receiver_ok,
        f"ผู้รับในสลิป: {data['to']} ({data['acct']})", "โอนเข้าบัญชีที่ไม่ใช่ของสนาม")

    try:
        amt = float(data["amt"])
    except ValueError:
        amt = -1
    add("ยอดเงินตรงกับยอดจอง", abs(amt - booking["amount"]) < 0.01,
        f"ในสลิป {amt:,.2f} บาท / ต้องชำระ {booking['amount']:,.2f} บาท", "ยอดเงินไม่ตรงกับยอดจอง")

    try:
        ts = datetime.fromisoformat(data["ts"])
        created = datetime.fromisoformat(booking["created_at"])
        time_ok = created - timedelta(minutes=5) <= ts <= now() + timedelta(minutes=5)
        add("เวลาโอนอยู่หลังการจอง", time_ok, f"เวลาโอน {ts:%d/%m/%Y %H:%M}",
            "เป็นสลิปเก่าก่อนเวลาจอง")
    except ValueError:
        add("เวลาโอนอยู่หลังการจอง", False, "อ่านเวลาโอนไม่ได้")

    with get_conn() as conn:
        used = conn.execute("SELECT booking_id FROM used_slips WHERE ref = ?", (ref,)).fetchone()
    add("เลขอ้างอิงยังไม่เคยถูกใช้", used is None,
        f"เลขอ้างอิง {ref}" + (f" ถูกใช้กับ {used['booking_id']} แล้ว" if used else ""),
        "สลิปนี้เคยถูกใช้แล้ว (สลิปซ้ำ)")

    if _norm(data["from"]) != _norm(booking["customer_name"]):
        warnings.append(f"ชื่อผู้โอน ({data['from']}) ไม่ตรงกับชื่อผู้จอง "
                        f"({booking['customer_name']}) — อาจโอนแทนกัน ให้แอดมินพิจารณา")

    ok = all(c["ok"] for c in checks)
    if ok:
        summary = "สลิปผ่านการตรวจสอบอัตโนมัติ (ธนาคารจำลอง)"
    else:
        summary = "สลิปไม่ผ่าน: " + ", ".join(c["fail"] for c in checks if not c["ok"])
    return {"ok": ok, "ref": ref, "data": data, "checks": checks,
            "warnings": warnings, "summary": summary, "mode": "demo_bank"}


def process_slip_upload(booking: dict, image_bytes: bytes, ext: str = "png") -> dict:
    """ตรวจ + บันทึกผล ถ้าผ่าน: เปลี่ยนสถานะเป็น SLIP_VERIFIED และจองเลขอ้างอิง"""
    stamp = now().strftime("%Y%m%d%H%M%S")
    fname = f"{booking['id']}_{stamp}_{secrets.token_hex(3)}.{ext}"
    (SLIP_DIR / fname).write_bytes(image_bytes)

    result = verify_slip(image_bytes, booking)
    ts = iso(now())
    with transaction() as conn:
        cur = conn.execute("SELECT status FROM bookings WHERE id = ?", (booking["id"],)).fetchone()
        if result["ok"] and cur["status"] != PENDING_PAYMENT:
            result["ok"] = False
            result["summary"] = "การจองนี้ไม่ได้อยู่ในสถานะรอชำระเงินแล้ว (อาจหมดเวลา)"
        if result["ok"]:
            try:
                conn.execute("INSERT INTO used_slips(ref, booking_id, created_at) VALUES (?, ?, ?)",
                             (result["ref"], booking["id"], ts))
            except Exception:
                result["ok"] = False
                result["summary"] = "สลิปไม่ผ่าน: เลขอ้างอิงถูกใช้ไปแล้ว"
        if result["ok"]:
            conn.execute(
                "UPDATE bookings SET status = ?, slip_path = ?, slip_ref = ?, slip_result = ?, "
                "updated_at = ? WHERE id = ?",
                (SLIP_VERIFIED, fname, result["ref"], json.dumps(result, ensure_ascii=False), ts,
                 booking["id"]),
            )
        conn.execute(
            "INSERT INTO slip_checks(booking_id, ok, ref, summary, result, slip_path, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (booking["id"], int(result["ok"]), result["ref"], result["summary"],
             json.dumps(result, ensure_ascii=False), fname, ts),
        )
    return result


def checks_for(booking_id: str) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM slip_checks WHERE booking_id = ? ORDER BY id DESC",
                            (booking_id,)).fetchall()
    return [_check_row(r) for r in rows]


def recent_failed_checks(limit: int = 20) -> list[dict]:
    """สลิปไม่ผ่านล่าสุด รวมเป็นหนึ่งแถวต่อการจอง (บอกจำนวนครั้งที่ส่งมา)"""
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM slip_checks WHERE ok = 0 ORDER BY id DESC LIMIT 200"
                            ).fetchall()
    out: dict[str, dict] = {}
    for r in rows:
        d = _check_row(r)
        if d["booking_id"] in out:
            out[d["booking_id"]]["count"] += 1
        else:
            d["count"] = 1
            out[d["booking_id"]] = d
    return list(out.values())[:limit]


def _check_row(r) -> dict:
    d = dict(r)
    d["result_obj"] = json.loads(d["result"]) if d["result"] else None
    return d


# ======================= สร้างรูปสลิป =======================
_FONT_CANDIDATES = ["C:/Windows/Fonts/LeelawUI.ttf", "C:/Windows/Fonts/leelawad.ttf",
                    "C:/Windows/Fonts/tahoma.ttf",
                    "/usr/share/fonts/truetype/tlwg/Loma.ttf",
                    "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf"]
_BOLD_CANDIDATES = ["C:/Windows/Fonts/LeelaUIb.ttf", "C:/Windows/Fonts/leelawdb.ttf",
                    "C:/Windows/Fonts/tahomabd.ttf"] + _FONT_CANDIDATES


def font(size: int, bold: bool = False):
    for path in (_BOLD_CANDIDATES if bold else _FONT_CANDIDATES):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _qr_image(text: str, box: int = 6, border: int = 4) -> Image.Image:
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=box,
                       border=border)
    qr.add_data(text)
    qr.make(fit=True)
    return qr.make_image(fill_color="black", back_color="white").convert("RGB")


def render_slip(info: dict, payload: str | None) -> bytes:
    W, H = 640, 980
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 120], fill=(22, 101, 52))
    d.text((32, 26), "Demo Bank", font=font(40, True), fill="white")
    d.text((34, 78), "ธนาคารจำลอง สำหรับทดสอบระบบเท่านั้น", font=font(20), fill=(220, 252, 231))
    d.text((32, 150), "โอนเงินสำเร็จ", font=font(34, True), fill=(22, 101, 52))
    d.text((32, 200), info["ts_text"], font=font(22), fill=(100, 100, 100))

    y = 260
    for title, name, acct in (("จาก", info["from"], "xxx-x-x1234-x"),
                              ("ไปยัง", info["to"], info["acct"])):
        d.text((32, y), title, font=font(22), fill=(120, 120, 120))
        d.text((32, y + 32), name, font=font(28, True), fill=(30, 30, 30))
        d.text((32, y + 72), acct, font=font(22), fill=(90, 90, 90))
        y += 130
    d.line([32, y, W - 32, y], fill=(220, 220, 220), width=2)
    d.text((32, y + 20), "จำนวนเงิน", font=font(22), fill=(120, 120, 120))
    d.text((32, y + 52), f"{info['amt_text']} บาท", font=font(46, True), fill=(30, 30, 30))
    d.text((32, y + 130), "เลขที่รายการ", font=font(22), fill=(120, 120, 120))
    d.text((32, y + 162), info["ref"], font=font(22), fill=(30, 30, 30))

    if payload:
        # ห้ามย่อ/ขยายรูป QR: ช่องต้องกว้างเท่ากันทุกช่อง ไม่งั้นอ่านพลาดเป็นบางครั้ง
        q = _qr_image(payload, box=3)
        img.paste(q, (W - q.width - 28, H - q.height - 70))
        cap, f20 = "สแกนตรวจสอบสลิป", font(20)
        cx = W - 28 - q.width / 2 - d.textlength(cap, font=f20) / 2
        d.text((cx, H - 62), cap, font=f20, fill=(100, 100, 100))
    d.text((32, H - 40), "สลิปทดสอบ (Demo) — ไม่ใช่เอกสารทางการเงินจริง",
           font=font(18), fill=(180, 60, 60))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def make_test_slip(booking: dict, kind: str) -> bytes:
    if kind not in TEST_SLIP_KINDS:
        raise ValueError("unknown kind")
    t = now()
    data = {
        "ref": "DMB" + t.strftime("%Y%m%d%H%M%S") + secrets.token_hex(3).upper(),
        "amt": f"{booking['amount']:.2f}",
        "from": booking["customer_name"],
        "to": RECEIVER_NAME,
        "acct": RECEIVER_ACCOUNT,
        "ts": iso(t),
    }
    shown_amt = booking["amount"]
    if kind == "wrong_amount":
        shown_amt = max(100, booking["amount"] - 200)
        data["amt"] = f"{shown_amt:.2f}"
    elif kind == "wrong_receiver":
        data["to"], data["acct"] = "นายสมมติ ไม่ใช่สนาม", "999-9-99999-9"
    elif kind == "old":
        data["ts"] = iso(datetime.fromisoformat(booking["created_at"]) - timedelta(days=2))
    elif kind == "duplicate":
        data["ref"] = USED_REF_FOR_DEMO
        with get_conn() as conn:
            conn.execute("INSERT OR IGNORE INTO used_slips(ref, booking_id, created_at) "
                         "VALUES (?, 'BK-OLD-DEMO', ?)", (USED_REF_FOR_DEMO, iso(t)))

    payload = build_payload(data)
    if kind == "tampered":
        # ธนาคารออกสลิปยอดน้อยกว่า แล้วมีคนแก้ตัวเลขใน QR + บนรูปให้ตรงยอดจอง (ไม่มีลายเซ็นใหม่)
        real_amt = max(100, booking["amount"] - 300)
        data["amt"] = f"{real_amt:.2f}"
        payload = build_payload(data).replace(f"amt={real_amt:.2f}", f"amt={booking['amount']:.2f}")
    if kind == "no_qr":
        payload = None

    ts_dt = datetime.fromisoformat(data["ts"]).astimezone(TZ)
    info = {**data, "amt_text": f"{shown_amt:,.2f}",
            "ts_text": f"{ts_dt:%d/%m}/{ts_dt.year + 543} {ts_dt:%H:%M} น."}
    return render_slip(info, payload)


# ======================= QR พร้อมเพย์ (มาตรฐาน EMVCo) =======================
def _tlv(tag: str, value: str) -> str:
    return f"{tag}{len(value):02d}{value}"


def _crc16(data: str) -> str:
    crc = 0xFFFF
    for b in data.encode():
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return f"{crc:04X}"


def promptpay_payload(amount: float, target: str = PROMPTPAY_ID) -> str:
    digits = "".join(c for c in target if c.isdigit())
    if len(digits) == 10:
        acc = _tlv("01", "0066" + digits[1:])      # เบอร์มือถือ
    else:
        acc = _tlv("02", digits)                   # เลขบัตรประชาชน/ผู้เสียภาษี
    merchant = _tlv("00", "A000000677010111") + acc
    body = (_tlv("00", "01") + _tlv("01", "12") + _tlv("29", merchant) + _tlv("53", "764")
            + _tlv("54", f"{amount:.2f}") + _tlv("58", "TH") + "6304")
    return body + _crc16(body)


def promptpay_png(amount: float) -> bytes:
    buf = io.BytesIO()
    _qr_image(promptpay_payload(amount), box=8).save(buf, "PNG")
    return buf.getvalue()

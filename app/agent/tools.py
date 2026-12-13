"""เครื่องมือ (LangChain tools) ที่ Agent เรียกใช้ — ห่อฟังก์ชันเดิมของระบบ

หลักการออกแบบ (เพื่อให้โมเดลเล็กอย่าง qwen2.5:3b ใช้ได้)
- มี 6 ตัว หน้าที่ไม่ซ้อนกัน อาร์กิวเมนต์เป็นชนิดพื้นฐาน (str/int) คำอธิบายสั้นและมีตัวอย่าง
- งานที่ต้องแม่น 100% (คำนวณวัน ราคา ตารางว่าง ตรวจการจองซ้อน) ทำในโค้ด ไม่ให้ LLM คิดเอง
- ข้อมูลที่ LLM ห้ามเลือกเอง เช่น "ผู้ใช้คนไหน" มาจาก config ของระบบ (ไม่อยู่ใน schema ของ tool)
  LLM จึงขอดูการจองของคนอื่นไม่ได้
- prepare_booking แค่ "เตรียมร่าง" ไม่ล็อกคิว การจองจริงเกิดเมื่อลูกค้าพิมพ์ "ยืนยัน" เท่านั้น
  (ระบบเดิมจัดการขั้นยืนยันแบบตายตัว LLM ข้ามขั้นนี้ไม่ได้)
- ข้อผิดพลาดของอาร์กิวเมนต์ส่งกลับเป็นข้อความ ให้ LLM แก้แล้วเรียกใหม่ได้
- รูปภาพ/ลิงก์สำหรับหน้าเว็บส่งเป็น artifact แยก ไม่ส่งเข้า LLM (ประหยัด token)
"""
from __future__ import annotations

from datetime import date as Date

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import ToolException, tool

from .. import booking as B
from .. import camera, chat, rag
from ..config import CLOSE_HOUR, FIELDS, MAX_HOURS, OPEN_HOUR
from ..nlp import extract


# ---------------- ตัวช่วย ----------------
def _user(config: RunnableConfig | None) -> str:
    return ((config or {}).get("configurable") or {}).get("user_key", "anon")


def _date(s: str) -> Date:
    try:
        return Date.fromisoformat(str(s).strip())
    except ValueError:
        raise ToolException(f"date ต้องเป็นรูปแบบ YYYY-MM-DD (ได้รับ '{s}')")


def _hours(start: int, end: int) -> None:
    if not (OPEN_HOUR <= start < end <= CLOSE_HOUR):
        raise ToolException(f"เวลาต้องอยู่ในช่วง {OPEN_HOUR}-{CLOSE_HOUR} และ start < end "
                            f"(ได้รับ start={start}, end={end})")
    if end - start > MAX_HOURS:
        raise ToolException(f"จองได้สูงสุด {MAX_HOURS} ชั่วโมงต่อครั้ง")


def _field(field: int | None) -> None:
    if field is not None and field not in B.FIELD_NAMES:
        raise ToolException(f"มีสนาม 1-{len(FIELDS)} เท่านั้น (ได้รับ {field})")


def _texts(msgs: list[dict]) -> str:
    return "\n".join(m["text"] for m in msgs if m.get("type") == "text")


def datetime_hint(message: str, today: Date | None = None) -> str:
    """แปลงวัน/เวลาในข้อความด้วยตัวแปลงกฎ (แม่นกว่า LLM) แล้วเขียนเป็นข้อความสั้นให้ LLM อ่าน

    ใช้ในขั้น 4: แนบไปกับ prompt เพื่อให้ LLM ไม่ต้องคำนวณวันเอง (ไม่ใช่ tool)
    """
    today = today or B.today()
    e = extract(message, today)
    parts = [f"วันนี้คือ {today.isoformat()} ({B.th_date(today)})"]
    if e.date:
        parts.append(f"วันที่ในข้อความ = {e.date.isoformat()} ({B.th_date(e.date)})")
    if e.start is not None:
        parts.append(f"เวลาเริ่ม = {e.start}" + (f", เวลาจบ = {e.end}" if e.end else ""))
    elif e.window:
        parts.append(f"ช่วงเวลา = {e.window[0]}-{e.window[1]}")
    if e.duration:
        parts.append(f"จำนวนชั่วโมง = {e.duration}")
    if e.field:
        parts.append(f"สนาม = {e.field}")
    if e.name:
        parts.append(f"ชื่อผู้จอง = {e.name}")
    return " | ".join(parts)


# ---------------- tools ----------------
@tool
def get_availability(date: str, start: int | None = None, end: int | None = None,
                     min_hours: int = 1, field: int | None = None) -> str:
    """ดูสนามว่าง. date = YYYY-MM-DD. start/end = ชั่วโมง 8-24 (ไม่ใส่ = ดูทั้งวัน).
    min_hours = ต้องว่างติดกันกี่ชั่วโมง. field = เลขสนาม 1-6 (ไม่ใส่ = ทุกสนาม).
    ตัวอย่าง: get_availability(date="2026-12-12", start=20, end=22)"""
    d = _date(date)
    _field(field)
    if B.first_bookable_hour(d) is None:
        return f"{B.th_date(d)} ปิดรับจองแล้ว (วันผ่านไปแล้วหรือเลยเวลาปิด)"
    if start is not None:
        end = end or start + max(1, min_hours)
        _hours(start, end)
        try:
            B.validate_request(d, start, end)
        except B.BookingError as e:
            return f"จองช่วงนี้ไม่ได้: {e}"
        free = B.free_fields_for(d, start, end)
        when = f"{B.th_date(d)} {B.slot_text(start, end)}"
        price = chat._price_text(start, end)
        if field is not None:
            if field in free:
                return f"{B.FIELD_NAMES[field]} ว่าง {when} | ราคา {price}"
            return (f"{B.FIELD_NAMES[field]} ไม่ว่าง {when}\n"
                    + chat._alternatives(d, start, end, field))
        if not free:
            return f"เต็มทุกสนาม {when}\n" + chat._alternatives(d, start, end, None)
        return (f"ว่าง {when}: " + ", ".join(B.FIELD_NAMES[f] for f in free)
                + f" | ราคา {price}")
    lo, hi = OPEN_HOUR, CLOSE_HOUR
    blocks = B.free_blocks(d, lo, hi, max(1, min_hours))
    fields = [field] if field else [f for f, _, _ in FIELDS]
    lines = [f"ช่วงว่าง {B.th_date(d)}" + (f" (ติดกันอย่างน้อย {min_hours} ชม.)"
                                            if min_hours > 1 else "")]
    for f in fields:
        lines.append(f"{B.FIELD_NAMES[f]}: " + (chat._fmt_ranges(blocks[f]) or "เต็ม"))
    lines.append(B.rate_card().replace("\n", " | "))
    return "\n".join(lines)


@tool
def search_rules(question: str) -> str:
    """ค้นกฎ/ข้อมูลสนาม เช่น รองเท้า ที่จอดรถ ห้องน้ำ การยกเลิก คืนเงิน ข้อห้าม เวลาเปิดปิด.
    ใส่คำถามของลูกค้าตรง ๆ. ตัวอย่าง: search_rules(question="ใส่สตั๊ดเหล็กได้ไหม")"""
    hits = rag.search(question, k=2)
    if not hits:
        return "ไม่พบข้อมูลในเอกสารของสนาม ให้แนะนำติดต่อแอดมิน 081-234-5678"
    return "\n\n".join(f"[{h['title']}] {h['body']}" for h in hits)


@tool
def quote_price(start: int, end: int) -> str:
    """คิดค่าสนามตามช่วงเวลา start-end (ชั่วโมง 8-24). ก่อน 18:00 = 500 บาท/ชม.,
    ตั้งแต่ 18:00 = 700 บาท/ชม. ตัวอย่าง: quote_price(start=17, end=19)"""
    _hours(start, end)
    return f"{B.slot_text(start, end)}: {chat._price_text(start, end)}"


@tool(response_format="content_and_artifact")
def check_camera(field: int | None = None) -> tuple[str, list[dict]]:
    """ดูกล้องว่าตอนนี้มีคนเล่นอยู่ไหม. field = เลขสนาม 1-6 (ไม่ใส่ = สรุปทุกสนาม).
    ตัวอย่าง: check_camera(field=1)"""
    _field(field)
    if field is None:
        lines = []
        for f, name, _ in FIELDS:
            snap = camera.snapshot(f)
            lines.append(f"{name}: " + (f"มีคนเล่น ~{snap['people']} คน" if snap["playing"]
                                        else "ว่าง"))
        return "\n".join(lines), []
    snap = camera.snapshot(field)
    image = {"type": "image", "path": f"/media/camera/{snap['image_file']}?v={snap['version']}",
             "caption": f"ภาพกล้อง {snap['field_name']} เวลา {snap['taken_at']} น."}
    return camera.describe(snap), [image]


@tool(response_format="content_and_artifact")
def check_booking_status(booking_id: str | None = None,
                         config: RunnableConfig = None) -> tuple[str, list[dict]]:
    """ดูสถานะการจองของลูกค้าคนนี้ (ไม่ต้องใส่อะไร) หรือระบุรหัส booking_id เช่น
    "BK-20261212-AB12". ตัวอย่าง: check_booking_status()"""
    ent = extract(booking_id or "", B.today())
    if booking_id and not ent.booking_id:
        raise ToolException(f"รหัสการจองต้องเป็นรูปแบบ BK-YYYYMMDD-XXXX (ได้รับ '{booking_id}')")
    msgs = chat._status(_user(config), ent)
    links = [m for m in msgs if m["type"] == "link"]
    return _texts(msgs), links


@tool
def prepare_booking(field: int, date: str, start: int, end: int, name: str | None = None,
                    config: RunnableConfig = None) -> str:
    """เตรียมร่างการจอง (ยังไม่ล็อกคิว) แล้วสรุปให้ลูกค้ายืนยัน. ต้องรู้สนาม วัน เวลา ครบ.
    name = ชื่อผู้จอง (ถ้ายังไม่รู้ไม่ต้องใส่ ระบบจะถามเอง).
    ตัวอย่าง: prepare_booking(field=2, date="2026-12-12", start=20, end=22, name="บัส")"""
    d = _date(date)
    _hours(start, end)
    _field(field)
    s = chat._get_session(_user(config))
    s.date, s.start, s.end, s.field = d, start, end, field
    if name and name.strip():
        s.name = chat._clean_name(name)
    return _texts(chat._progress(s))


ALL_TOOLS = [get_availability, search_rules, quote_price, check_camera, check_booking_status,
             prepare_booking]

for _t in ALL_TOOLS:   # ส่งข้อผิดพลาดกลับเป็นข้อความให้ LLM แก้เอง แทนการ crash
    _t.handle_tool_error = True
    _t.handle_validation_error = True

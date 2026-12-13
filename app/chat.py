"""สมองของแชตบอต: รับข้อความ -> ตอบกลับเป็นรายการข้อความ

ใช้ได้กับทุกช่องทาง (terminal, แชตบนเว็บ, LINE ในอนาคต) ผลลัพธ์เป็น list ของ dict:
  {"type": "text",  "text": "..."}
  {"type": "image", "path": "/media/camera/field1.jpg?v=..", "caption": "..."}
  {"type": "link",  "path": "/pay/BK-...", "label": "...", "text": "..."}
path เป็น path ภายในเว็บ ช่องทางแต่ละแบบเติมโดเมนเอง
"""
from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import date

from . import booking as B
from . import camera, llm, rag
from .config import AGENT_MODE, CLOSE_HOUR, FIELDS, HOLD_MINUTES, OPEN_HOUR
from .nlp import Entities, extract, normalize

log = logging.getLogger("chat")

YES = {"ยืนยัน", "ยืนยันครับ", "ยืนยันค่ะ", "ตกลง", "ตกลงครับ", "โอเค", "ok", "okay", "ใช่",
       "ใช่ครับ", "ได้", "ได้เลย", "จองเลย", "จองเลยครับ", "คอนเฟิร์ม", "confirm", "yes", "y",
       "เอา", "เอาเลย", "ครับ", "ค่ะ", "จอง"}
NO = {"ไม่", "ไม่เอา", "ไม่ครับ", "no", "n", "ยกเลิก"}

KEYWORDS = {
    "cancel": ["ยกเลิก", "ไม่เอาแล้ว", "ไม่จองแล้ว", "เริ่มใหม่"],
    "status": ["สถานะ", "เช็คการจอง", "เช็กการจอง", "การจองของ", "จองไว้", "ใบจอง", "booking"],
    "camera": ["กล้อง", "มีคนเล่น", "มีคนเตะ", "คนเล่นอยู่", "คนเตะอยู่", "ภาพสด", "live",
               "คนเยอะ", "มีใครเล่น", "มีใครเตะ", "ไลฟ์", "ชั่วโมงก่อนหน้า"],
    "rules": ["กฎ", "ห้าม", "รองเท้า", "ปุ่ม", "สตั๊ด", "จอดรถ", "ที่จอด", "อาบน้ำ", "ห้องน้ำ",
              "เหล้า", "แอลกอฮอล์", "เบียร์", "บุหรี่", "สูบ", "นโยบาย", "คืนเงิน", "เลื่อน",
              "เอี๊ยม", "ลูกบอล", "ยืมบอล", "ให้เช่า", "ล็อกเกอร์", "ล็อคเกอร์", "wifi", "ไวไฟ",
              "เปิดกี่โมง", "ปิดกี่โมง", "เปิดถึง", "ปิดตอน", "เปิดวัน", "อยู่ที่ไหน", "ติดต่อ",
              "เบอร์โทร", "ฝนตก", "สนับแข้ง", "อาหาร", "ขนม", "ชดใช้", "มาก่อน", "เกินเวลา",
              "จองล่วงหน้า", "สลิปปลอม", "สิ่งอำนวย", "กี่สนาม", "ขนาดสนาม",
              "วันหยุด", "เปิดไหม", "เปิดมั้ย", "เปิดทุกวัน", "ห้องอาบ", "ฝากของ",
              "โอนเงิน", "ชำระเงิน", "จ่ายเงิน", "กี่นาที", "พร้อมเพย์"],
    "price": ["ราคา", "กี่บาท", "เท่าไหร่", "เท่าไร", "ค่าสนาม", "เรท", "เรต", "ค่าเช่า"],
    "book": ["จอง"],
    "availability": ["ว่าง", "เหลือ", "คิว", "ตาราง"],
    "greeting": ["สวัสดี", "หวัดดี", "hello", "hi", "เมนู", "ช่วยด้วย", "ทำอะไรได้", "help",
                 "เริ่มต้น", "วิธีจอง"],
}
CANCEL_IS_POLICY = ["ได้ไหม", "ได้มั้ย", "ยังไง", "อย่างไร", "คืนเงิน", "นโยบาย", "ล่วงหน้า", "กี่วัน"]

HELP_TEXT = (
    "สวัสดีครับ แอดมิน Demo Arena ยินดีให้บริการ\n"
    "พิมพ์ถามได้เลยครับ เช่น\n"
    "• \"พรุ่งนี้มีสนามไหนว่างบ้าง\"\n"
    "• \"เสาร์นี้หลัง 2 ทุ่ม ว่างติดกัน 2 ชั่วโมงไหม\"\n"
    "• \"จองสนาม 3 พรุ่งนี้ 19:00-21:00 ชื่อบัส\"\n"
    "• \"ราคาเท่าไหร่\" / \"ห้ามใส่ปุ่มเหล็กใช่ไหม\"\n"
    "• \"ตอนนี้สนาม 1 มีคนเล่นไหม\"\n"
    "• \"สถานะการจอง\""
)


# ---------------- session ----------------
@dataclass
class Session:
    date: date | None = None
    start: int | None = None
    end: int | None = None
    duration: int | None = None
    field: int | None = None
    name: str | None = None
    phone: str | None = None
    awaiting: str | None = None      # date | time | field | name | confirm
    updated: float = 0.0

    def reset_draft(self) -> None:
        self.date = self.start = self.end = self.duration = self.field = None
        self.awaiting = None

    @property
    def has_draft(self) -> bool:
        return any(v is not None for v in (self.date, self.start, self.field)) or bool(self.awaiting)


_sessions: dict[str, Session] = {}
_locks: dict[str, threading.Lock] = {}
_global_lock = threading.Lock()
SESSION_TTL = 30 * 60


def _get_session(user_key: str) -> Session:
    s = _sessions.get(user_key)
    if s is None:
        s = _sessions[user_key] = Session()
    if s.updated and time.time() - s.updated > SESSION_TTL:
        s.reset_draft()
    s.updated = time.time()
    return s


def _lock_for(user_key: str) -> threading.Lock:
    with _global_lock:
        return _locks.setdefault(user_key, threading.Lock())


def reset_session(user_key: str) -> None:
    _sessions.pop(user_key, None)
    _last.pop(user_key, None)
    if AGENT_MODE:
        try:
            from .agent import agent
            agent.reset(user_key)
        except ImportError:
            pass


# ---------------- helpers ----------------
def text(t: str) -> dict:
    return {"type": "text", "text": t}


def _fmt_ranges(ranges: list[tuple[int, int]]) -> str:
    return ", ".join(f"{B.hhmm(s)}–{B.hhmm(e)}" for s, e in ranges)


def _price_text(start: int, end: int) -> str:
    total = B.money(B.calc_price(start, end))
    if end - start == 1:
        return f"{total} บาท"
    parts = [f"{B.money(rate)}×{n}" for rate, n in B.price_breakdown(start, end)]
    return f"{' + '.join(parts)} = {total} บาท"


def _clean_name(t: str) -> str:
    t = re.sub(r"^(ชื่อ|คุณ|ผม|ฉัน|หนู)\s*", "", t.strip())
    t = re.sub(r"(ครับ|ค่ะ|คะ|นะ|จ้า)$", "", t).strip()
    return t[:40]


def _is_yes(t: str) -> bool:
    t = t.lower().strip().rstrip("!. ")
    return t in YES or t.startswith("ยืนยัน") or t.startswith("จองเลย")


def detect_intents(raw: str, ent: Entities) -> list[str]:
    t = raw.lower()
    found = [name for name, kws in KEYWORDS.items() if any(k in t for k in kws)]
    if "cancel" in found and any(k in t for k in CANCEL_IS_POLICY):
        found.remove("cancel")
        if "rules" not in found:
            found.append("rules")
    if ent.booking_id and "status" not in found:
        found.insert(0, "status")
    if "book" in found and "availability" in found:
        found.remove("availability")
    if "rules" in found and "book" in found and not ent.has_slot_info:
        found.remove("book")   # เช่น "ยกเลิกการจองได้ไหม" = ถามนโยบาย ไม่ได้จะจอง
    # มีทั้งเรื่องจอง/ว่าง และเรื่องกฎ -> ตอบเรื่องจองก่อน แล้วต่อด้วยกฎ
    if "rules" in found and any(x in found for x in ("book", "availability", "price", "camera")):
        found.remove("rules")
        found.append("rules")
    if "price" in found and ("book" in found or "availability" in found):
        found.remove("price")
        found.append("price")
    return found


# ---------------- ตีความข้อความเดี่ยว (ใช้วัดผลใน eval/) ----------------
def understand(msg: str, today: date, use_llm: bool = True) -> dict:
    """ตีความข้อความเดียว โดยไม่มีบริบทบทสนทนาก่อนหน้า

    ใช้ขั้นตอนเดียวกับ _handle() ตอนผู้ใช้ไม่ได้อยู่กลางการจอง:
    กฎคำสำคัญก่อน -> มีวัน/เวลา/สนามถือว่าถามตารางว่าง -> ไม่งั้นถาม LLM -> ไม่ได้ก็ "other"
    """
    ent = extract(msg, today)
    intents = detect_intents(msg, ent)
    source = "rules"
    if not intents:
        if ent.has_slot_info:
            intents = ["availability"]
        else:
            guessed = llm.classify_intent(msg) if use_llm else None
            intents = [guessed] if guessed else ["other"]
            source = "llm" if guessed else "none"
    return {"intent": intents[0], "intents": intents, "source": source,
            "date": ent.date.isoformat() if ent.date else None, "start": ent.start,
            "end": ent.end, "field": ent.field, "duration": ent.duration,
            "window": list(ent.window) if ent.window else None}


# ---------------- entry point ----------------
_last: dict[str, dict] = {}     # ข้อความล่าสุดของแต่ละคนตอบโดยใคร (ไว้ดู/ดีบัก)


def last_route(user_key: str) -> dict:
    return _last.get(user_key, {})


_QUESTION = re.compile(r"ไหม|มั้ย|กี่|อะไร|ยังไง|อย่างไร|เท่าไ|หรือเปล่า|หรือยัง|ได้ป่าว|\?|ที่ไหน|ใคร|เมื่อไร")
_FIELD_ANSWER = re.compile(r"\s*(?:ที่|สนาม)?\s*\d\s*(?:ครับ|ค่ะ)?\s*")


def _use_agent(s: Session, msg: str) -> bool:
    """ส่งให้ Agent เฉพาะคำถามเปิด ขั้นตอนจองที่ต้องแม่น 100% ให้บอตกฎทำ

    บอตกฎ: คำสั่งชัด ๆ (ยกเลิก/ทักทาย), คำตอบของขั้นที่รออยู่ (ชื่อ/เลขสนาม/ยืนยัน),
           "จองสนาม N" หรือ "จอง/ยืนยัน" ที่ต่อจากร่างเดิม
    Agent: นอกนั้น รวมถึงคำถามใหม่ที่ลูกค้าถามแทรกระหว่างรอคำตอบ
    """
    if not AGENT_MODE:
        return False
    low = msg.lower().strip()
    ent = extract(msg, B.today())
    intents = detect_intents(msg, ent)
    if intents and intents[0] in ("cancel", "greeting"):
        return False
    if _is_yes(low) and s.has_draft:
        return False
    asks = bool(_QUESTION.search(msg))
    if s.awaiting == "confirm":
        return low not in NO and (asks or bool(intents))
    if s.awaiting == "name":
        return asks or bool(intents) or ent.has_slot_info
    if s.awaiting == "field":
        return not _FIELD_ANSWER.fullmatch(normalize(msg))
    if s.awaiting in ("date", "time"):
        return asks and not ent.has_slot_info
    if s.date and intents and intents[0] == "book" and ent.date is None and ent.start is None:
        return False          # "จองสนาม 3" ต่อจากที่เพิ่งถามตารางว่าง
    return True


def handle(user_key: str, message: str, channel: str = "chat") -> list[dict]:
    message = (message or "").strip()
    if not message:
        return [text("พิมพ์ข้อความได้เลยครับ")]
    with _lock_for(user_key):
        s = _get_session(user_key)
        t0 = time.perf_counter()
        try:
            if _use_agent(s, message):
                from .agent import agent
                r = agent.run(user_key, message)
                if r is not None:
                    _last[user_key] = {"route": "agent", "tools": r.used_tools,
                                       "trace": r.trace, "note": r.note, "ms": r.ms}
                    return r.messages
                fallback = "agent ไม่มั่นใจ ส่งให้บอตกฎ"
            else:
                fallback = ""
            out = _handle(s, user_key, message, channel)
            _last[user_key] = {"route": "rules", "tools": [], "trace": [], "note": fallback,
                               "ms": int((time.perf_counter() - t0) * 1000)}
            return out
        except Exception:  # noqa: BLE001
            log.exception("chat error")
            return [text("ขออภัยครับ ระบบขัดข้องชั่วคราว ลองใหม่อีกครั้งนะครับ")]


def _handle(s: Session, user_key: str, msg: str, channel: str) -> list[dict]:
    ent = extract(msg, B.today())
    intents = detect_intents(msg, ent)
    low = msg.lower().strip()

    if ent.name:
        s.name = ent.name
    if ent.phone:
        s.phone = ent.phone

    # ---- ตอบตามขั้นตอนที่รออยู่ ----
    if s.awaiting == "confirm" and _is_yes(low) and not ent.has_slot_info:
        return _confirm(s, user_key, channel)
    if s.awaiting == "confirm" and low in NO:
        s.reset_draft()
        return [text("ยกเลิกรายการนี้แล้วครับ ถ้าต้องการจองใหม่พิมพ์บอกได้เลย")]
    if s.awaiting == "name" and not intents and not ent.has_slot_info and not ent.booking_id:
        s.name = _clean_name(msg)
        if s.name:
            return _progress(s)
    if s.awaiting == "field":
        m = re.fullmatch(r"\s*(?:ที่|สนาม)?\s*(\d)\s*(?:ครับ|ค่ะ)?\s*", normalize(msg))
        if m:
            ent.field = int(m.group(1))
            intents = ["book"]

    if not intents:
        if ent.has_slot_info or (ent.name and s.awaiting):
            intents = ["book"] if s.awaiting else ["availability"]
        elif _is_yes(low) and s.has_draft:
            intents = ["book"]
        else:
            guessed = llm.classify_intent(msg)
            intents = [guessed] if guessed else ["other"]

    primary = intents[0]
    handlers = {
        "cancel": lambda: _cancel(s),
        "status": lambda: _status(user_key, ent),
        "camera": lambda: _camera(s, user_key, ent),
        "rules": lambda: _rules(msg),
        "price": lambda: _price(s, ent),
        "book": lambda: _book(s, ent),
        "availability": lambda: _availability(s, ent),
        "greeting": lambda: [text(HELP_TEXT)],
        "other": lambda: _other(msg),
    }
    out = handlers.get(primary, handlers["other"])()
    for extra in intents[1:]:
        if extra in ("rules", "price"):
            out += handlers[extra]()
    return out


# ---------------- การจอง ----------------
def _merge(s: Session, ent: Entities) -> None:
    if ent.date:
        s.date = ent.date
    if ent.duration:
        s.duration = ent.duration
    if ent.start is not None:
        s.start, s.end = ent.start, ent.end
    elif ent.duration and s.start is not None:
        s.end = s.start + ent.duration
    if s.start is not None and s.end is None and s.duration:
        s.end = s.start + s.duration
    if ent.field:
        s.field = ent.field


def _book(s: Session, ent: Entities) -> list[dict]:
    _merge(s, ent)
    return _progress(s, window=ent.window)


def _progress(s: Session, window: tuple[int, int] | None = None) -> list[dict]:
    """ถามข้อมูลที่ยังขาดทีละอย่าง จนครบแล้วสรุปให้ยืนยัน"""
    if s.date is None:
        s.awaiting = "date"
        return [text("ต้องการจองวันไหนครับ? เช่น \"วันนี้\", \"พรุ่งนี้\", \"เสาร์นี้\" หรือ \"20 ธ.ค.\"")]

    if B.first_bookable_hour(s.date) is None:
        d = s.date
        s.date = None
        s.awaiting = "date"
        return [text(f"{B.th_date(d)} ปิดรับจองแล้วครับ ต้องการวันอื่นไหมครับ?")]

    if s.start is None:
        s.awaiting = "time"
        lo, hi = window or (OPEN_HOUR, CLOSE_HOUR)
        out = [_availability_text(s.date, lo, hi, s.duration or 1, s.field)]
        dur = f" {s.duration} ชั่วโมง" if s.duration else ""
        out.append(text(f"ต้องการเริ่มกี่โมงครับ{dur}? เช่น \"2 ทุ่ม 2 ชั่วโมง\" หรือ \"18:00-20:00\""))
        return out

    notes = []
    if s.end is None:
        s.end = s.start + 1
        notes.append("(ยังไม่ได้บอกจำนวนชั่วโมง ขอตั้งไว้ 1 ชั่วโมงก่อนนะครับ)")

    try:
        B.validate_request(s.date, s.start, s.end)
    except B.BookingError as e:
        s.start = s.end = None
        s.awaiting = "time"
        return [text(f"{e} ลองระบุเวลาใหม่ได้เลยครับ")]

    free = B.free_fields_for(s.date, s.start, s.end)
    when = f"{B.th_date(s.date)} เวลา {B.slot_text(s.start, s.end)}"

    if s.field is None:
        if not free:
            alt = _alternatives(s.date, s.start, s.end, None)
            s.start = s.end = None
            s.awaiting = "time"
            return [text(f"ขออภัยครับ {when} เต็มทุกสนาม\n{alt}")]
        s.awaiting = "field"
        names = ", ".join(B.FIELD_NAMES[f] for f in free)
        return [text(f"{when} ว่าง {len(free)} สนาม: {names}\n"
                     f"ราคา {_price_text(s.start, s.end)}\n"
                     f"ต้องการสนามไหนครับ? (พิมพ์เลขสนาม เช่น \"{free[0]}\")")]

    if s.field not in B.FIELD_NAMES:
        s.field = None
        s.awaiting = "field"
        return [text("มีสนาม 1–6 ครับ ต้องการสนามไหนครับ?")]

    if s.field not in free:
        alt = _alternatives(s.date, s.start, s.end, s.field)
        fname = B.FIELD_NAMES[s.field]
        s.field = None
        s.awaiting = "field" if free else "time"
        if not free:
            s.start = s.end = None
        return [text(f"ขออภัยครับ {fname} {when} ไม่ว่าง\n{alt}")]

    if not s.name:
        s.awaiting = "name"
        return [text("\n".join(notes + [f"{B.FIELD_NAMES[s.field]} {when} ว่างครับ ",
                                        "ขอชื่อผู้จองด้วยครับ"]))]

    s.awaiting = "confirm"
    summary = [
        "สรุปรายการจอง",
        f"สนาม: {B.FIELD_NAMES[s.field]} ({B.FIELD_KINDS[s.field]})",
        f"วันที่: {B.th_date(s.date)}",
        f"เวลา: {B.slot_text(s.start, s.end)}",
        f"ผู้จอง: {s.name}" + (f" ({s.phone})" if s.phone else ""),
        f"ค่าสนาม: {_price_text(s.start, s.end)}",
        "",
        f"พิมพ์ \"ยืนยัน\" เพื่อจองและรับลิงก์ชำระเงิน (ล็อกคิวให้ {HOLD_MINUTES} นาที)",
        "หรือพิมพ์ \"ยกเลิก\"",
    ]
    return [text("\n".join(notes + summary))]


def _alternatives(d: date, start: int, end: int, field: int | None) -> str:
    length = end - start
    lines = []
    others = [f for f in B.free_fields_for(d, start, end) if f != field]
    if others:
        lines.append(f"ช่วงเวลาเดียวกันยังว่าง: {', '.join(B.FIELD_NAMES[f] for f in others)}")
    blocks = B.free_blocks(d, min_len=length)
    target = [field] if field else [f for f, _, _ in FIELDS]
    cands = []
    for f in target:
        for bs, be in blocks[f]:
            for st in range(bs, be - length + 1):
                cands.append((abs(st - start), st, f))
    cands.sort()
    seen, sugg = set(), []
    for _, st, f in cands:
        if (st, f) in seen or st == start:
            continue
        seen.add((st, f))
        sugg.append(f"{B.FIELD_NAMES[f]} {B.hhmm(st)}–{B.hhmm(st + length)}")
        if len(sugg) == 3:
            break
    if sugg:
        lines.append("เวลาใกล้เคียงที่ว่าง: " + " / ".join(sugg))
    if not lines:
        lines.append("วันนี้ไม่มีช่วงว่างที่ยาวพอครับ ลองวันอื่นได้ไหมครับ")
    return "\n".join(lines)


def _confirm(s: Session, user_key: str, channel: str) -> list[dict]:
    if None in (s.date, s.start, s.end, s.field) or not s.name:
        return _progress(s)
    try:
        b = B.create_booking(s.field, s.date, s.start, s.end, s.name, s.phone,
                             channel=channel, chat_user=user_key)
    except B.BookingError as e:
        s.awaiting = None
        s.start = s.end = s.field = None
        return [text(f"จองไม่สำเร็จครับ: {e}\nลองเลือกเวลาหรือสนามใหม่ได้เลยครับ")]
    s.reset_draft()
    msg = (f"ล็อกคิวให้แล้วครับ\n"
           f"รหัสการจอง: {b['id']}\n"
           f"{b['field_name']} | {b['date_th']}\n"
           f"เวลา {b['slot']}\n"
           f"ยอดชำระ {B.money(b['amount'])} บาท\n\n"
           f"กรุณาโอนและส่งสลิปภายใน {HOLD_MINUTES} นาที ไม่เช่นนั้นคิวจะถูกปลดอัตโนมัติ")
    return [text(msg),
            {"type": "link", "path": f"/pay/{b['id']}", "label": "ชำระเงิน / ส่งสลิป",
             "text": "กดลิงก์เพื่อดูยอด สแกน QR พร้อมเพย์ และอัปโหลดสลิป"}]


def _cancel(s: Session) -> list[dict]:
    if s.has_draft:
        s.reset_draft()
        return [text("ยกเลิกรายการที่กำลังคุยแล้วครับ ต้องการจองใหม่พิมพ์บอกได้เลย")]
    return [text("ตอนนี้ไม่มีรายการที่กำลังจองอยู่ครับ\n"
                 "ถ้าต้องการยกเลิกการจองที่ชำระเงินแล้ว ต้องแจ้งแอดมินล่วงหน้าอย่างน้อย 24 ชั่วโมง "
                 "โทร 081-234-5678 ครับ")]


# ---------------- ตารางว่าง ----------------
def _availability_text(d: date, lo: int, hi: int, min_len: int = 1,
                       only_field: int | None = None) -> dict:
    blocks = B.free_blocks(d, lo, hi, min_len)
    first = B.first_bookable_hour(d)
    header = f"สนามว่าง {B.th_date(d)}"
    if (lo, hi) != (OPEN_HOUR, CLOSE_HOUR):
        header += f" (ช่วง {B.hhmm(lo)}–{B.hhmm(hi)})"
    if min_len > 1:
        header += f" ว่างติดกัน ≥ {min_len} ชม."
    lines = [header]
    if first is None:
        return text(f"{B.th_date(d)} ปิดรับจองแล้วครับ")
    if d == B.today() and first > OPEN_HOUR:
        lines.append(f"(วันนี้จองได้ตั้งแต่ {B.hhmm(first)} เป็นต้นไป)")
    fields = [only_field] if only_field else [f for f, _, _ in FIELDS]
    distinct = {tuple(blocks[f]) for f in fields}
    if len(fields) > 1 and len(distinct) == 1:
        rng = blocks[fields[0]]
        lines.append(f"ทุกสนาม (1–6): {_fmt_ranges(rng) if rng else 'เต็ม'}")
    else:
        for f in fields:
            rng = blocks[f]
            lines.append(f"{B.FIELD_NAMES[f]}: {_fmt_ranges(rng) if rng else 'เต็ม'}")
    lines.append("")
    lines.append("" + B.rate_card().replace("\n", "\n    "))
    return text("\n".join(lines))


def _availability(s: Session, ent: Entities) -> list[dict]:
    notes = []
    d = ent.date or s.date
    if d is None:
        d = B.today()
        notes.append("(ไม่ได้ระบุวัน ขอแสดงของวันนี้นะครับ)")
    s.date = d
    if ent.field:
        s.field = ent.field
    if ent.duration:
        s.duration = ent.duration
    if B.first_bookable_hour(d) is None:
        return [text(f"{B.th_date(d)} ปิดรับจองแล้วครับ ลองถามวันอื่นได้เลยครับ")]

    if ent.start is not None:
        start = ent.start
        end = ent.end or start + (ent.duration or 1)
        try:
            B.validate_request(d, start, end)
        except B.BookingError as e:
            return [text(str(e))]
        s.start, s.end = start, end
        when = f"{B.th_date(d)} {B.slot_text(start, end)}"
        free = B.free_fields_for(d, start, end)
        if ent.field:
            if ent.field in free:
                s.awaiting = None
                return [text("\n".join(notes + [
                    f"{B.FIELD_NAMES[ent.field]} {when} ว่างครับ",
                    f"ราคา {_price_text(start, end)}",
                    "ต้องการจองเลยไหมครับ? พิมพ์ \"จอง\" ได้เลย"]))]
            s.field = None
            return [text("\n".join(notes + [f"{B.FIELD_NAMES[ent.field]} {when} ไม่ว่างครับ",
                                            _alternatives(d, start, end, ent.field)]))]
        if not free:
            return [text("\n".join(notes + [f"{when} เต็มทุกสนามครับ",
                                            _alternatives(d, start, end, None)]))]
        names = ", ".join(B.FIELD_NAMES[f] for f in free)
        return [text("\n".join(notes + [f"{when} ว่าง {len(free)} สนาม: {names}",
                                        f"ราคา {_price_text(start, end)}",
                                        f"สนใจจองพิมพ์ เช่น \"จองสนาม {free[0]}\" ได้เลยครับ"]))]

    lo, hi = ent.window or (OPEN_HOUR, CLOSE_HOUR)
    out = [_availability_text(d, lo, hi, ent.duration or 1, ent.field)]
    hint = "สนใจจองพิมพ์บอกสนามและเวลาได้เลยครับ เช่น \"จองสนาม 1 เวลา 20:00-22:00\""
    if notes:
        out.insert(0, text(notes[0]))
    out.append(text(hint))
    return out


# ---------------- ราคา / กฎ / กล้อง / สถานะ ----------------
def _price(s: Session, ent: Entities) -> list[dict]:
    start = ent.start if ent.start is not None else s.start
    end = ent.end if ent.start is not None else s.end
    if start is not None and end is None:
        end = start + (ent.duration or s.duration or 1)
    if start is not None and end and OPEN_HOUR <= start < end <= CLOSE_HOUR:
        return [text(f"{B.slot_text(start, end)}: {_price_text(start, end)}")]
    return [text("อัตราค่าสนาม (ทุกสนาม หญ้าเทียม 7 คน)\n" + B.rate_card() +
                 "\nตัวอย่าง: 17:00–19:00 = 500 + 700 = 1,200 บาท")]


def _rules(question: str) -> list[dict]:
    hits = rag.search(question, k=2)
    if not hits:
        return [text("ขออภัยครับ เรื่องนี้ไม่มีในข้อมูลของสนาม รบกวนสอบถามแอดมินโดยตรงที่ "
                     "081-234-5678 ครับ")]
    answer = (llm.answer_from_rules(question, hits) or "").strip()
    if len(answer) < 8 or answer.rstrip("?ครับ ") in question:
        answer = ""     # ไม่มี LLM / LLM ทวนคำถามกลับมา -> ตอบด้วยเนื้อหากฎที่ค้นเจอตรง ๆ
    if not answer:
        answer = f"{hits[0]['title']}\n{hits[0]['body']}"
    else:
        answer = f"{answer}\n(อ้างอิง: {hits[0]['title']})"
    return [text(answer)]


def _camera(s: Session, user_key: str, ent: Entities) -> list[dict]:
    fid = ent.field or s.field
    if not fid:
        lines = ["สถานะสนามตอนนี้ (จากกล้อง)"]
        for f, name, _ in FIELDS:
            snap = camera.snapshot(f)
            lines.append(f"• {name}: " + (f"มีคนเล่น ~{snap['people']} คน" if snap["playing"]
                                         else "ว่าง"))
        lines.append("พิมพ์ \"กล้องสนาม 1\" เพื่อดูภาพสดของสนามนั้นครับ")
        return [text("\n".join(lines))]
    if fid not in B.FIELD_NAMES:
        return [text("มีสนาม 1–6 ครับ")]
    snap = camera.snapshot(fid)
    out = [text(camera.describe(snap) + _before_my_slot(user_key, fid)),
           {"type": "image", "path": f"/media/camera/{snap['image_file']}?v={snap['version']}",
            "caption": f"ภาพกล้อง {snap['field_name']} เวลา {snap['taken_at']} น."}]
    return out


def _before_my_slot(user_key: str, fid: int) -> str:
    """ถ้าลูกค้ามีคิววันนี้ในสนามนี้ บอกว่าชั่วโมงก่อนหน้ามีใครจองไหม"""
    t = B.today()
    mine = [b for b in B.list_bookings(chat_user=user_key, d=t)
            if b["field_id"] == fid and b["status"] in B.ACTIVE_STATUSES]
    if not mine:
        return ""
    my = min(mine, key=lambda b: b["start_hour"])
    prev = [b for b in B.bookings_on(t)
            if b["field_id"] == fid and b["end_hour"] == my["start_hour"]]
    if prev:
        p = prev[0]
        return (f"\n\nก่อนคิวของคุณ ({B.hhmm(my['start_hour'])}) มีทีมจองช่วง "
                f"{B.hhmm(p['start_hour'])}–{B.hhmm(p['end_hour'])} อยู่ จะออกจากสนามตรงเวลาครับ")
    return f"\n\nชั่วโมงก่อนคิวของคุณ ({B.hhmm(my['start_hour'])}) ไม่มีใครจอง มาวอร์มได้ก่อนเลยครับ"


def _status(user_key: str, ent: Entities) -> list[dict]:
    if ent.booking_id:
        b = B.get_booking(ent.booking_id)
        if not b:
            return [text(f"ไม่พบรหัสการจอง {ent.booking_id} ครับ")]
        items = [b]
    else:
        items = B.list_bookings(chat_user=user_key, limit=5)
        if not items:
            return [text("ยังไม่มีการจองจากแชตนี้ครับ ต้องการจองสนามพิมพ์บอกได้เลย")]
    out = []
    lines = ["สถานะการจอง"]
    for b in items:
        lines.append(f"• {b['id']} | {b['field_name']} | {b['date_th']} {b['slot']}\n"
                     f"  ยอด {B.money(b['amount'])} บาท — {b['status_th']}")
    out.append(text("\n".join(lines)))
    pending = [b for b in items if b["status"] == B.PENDING_PAYMENT]
    for b in pending[:1]:
        out.append({"type": "link", "path": f"/pay/{b['id']}", "label": "ชำระเงิน / ส่งสลิป",
                    "text": f"{b['id']} ยังรอชำระเงิน"})
    return out


def _other(msg: str) -> list[dict]:
    reply = llm.small_talk(msg)
    if reply:
        return [text(reply)]
    return [text("ขออภัยครับ ยังไม่เข้าใจคำถาม\n\n" + HELP_TEXT)]

"""แปลงข้อความภาษาไทยเป็นข้อมูลการจอง: วันที่ เวลา จำนวนชั่วโมง สนาม ชื่อ

ทำด้วยกฎ (regex) เพราะการคำนวณวันที่ต้องแม่นยำ 100% — โมเดลเล็กอย่าง qwen 3B มักนับวันพลาด
ส่วน LLM ใช้แยกเจตนาเวลาที่กฎตีความไม่ออก และใช้เรียบเรียงคำตอบเรื่องกฎสนาม
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field as dc_field
from datetime import date, timedelta

THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")

_NUM_WORDS = [("สิบเอ็ด", 11), ("สิบสอง", 12), ("สิบ", 10), ("หนึ่ง", 1), ("สอง", 2),
              ("สาม(?!ารถ)", 3), ("สี่", 4), ("ห้า(?!ม)", 5), ("หก", 6), ("เจ็ด", 7),
              ("แปด", 8), ("เก้า(?!อี้)", 9)]
_NUM_RE = re.compile("|".join(f"({w})" for w, _ in _NUM_WORDS))

_MONTHS = [
    ["มกราคม", "มกรา", "ม.ค.", "มค"], ["กุมภาพันธ์", "กุมภา", "ก.พ.", "กพ"],
    ["มีนาคม", "มีนา", "มี.ค.", "มีค"], ["เมษายน", "เมษา", "เม.ย.", "เมย"],
    ["พฤษภาคม", "พฤษภา", "พ.ค.", "พค"], ["มิถุนายน", "มิถุนา", "มิ.ย.", "มิย"],
    ["กรกฎาคม", "กรกฎา", "ก.ค.", "กค"], ["สิงหาคม", "สิงหา", "ส.ค.", "สค"],
    ["กันยายน", "กันยา", "ก.ย.", "กย"], ["ตุลาคม", "ตุลา", "ต.ค.", "ตค"],
    ["พฤศจิกายน", "พฤศจิกา", "พ.ย.", "พย"], ["ธันวาคม", "ธันวา", "ธ.ค.", "ธค"],
]
_MONTH_LOOKUP = {name: i + 1 for i, names in enumerate(_MONTHS) for name in names}
_MONTH_RE = "|".join(re.escape(n) for n in sorted(_MONTH_LOOKUP, key=len, reverse=True))

_WEEKDAYS = {"จันทร์": 0, "อังคาร": 1, "พุธ": 2, "พฤหัสบดี": 3, "พฤหัส": 3, "ศุกร์": 4,
             "เสาร์": 5, "อาทิตย์": 6}
_WD_RE = "|".join(sorted(_WEEKDAYS, key=len, reverse=True))

PERIODS = {  # ช่วงเวลากว้าง ๆ -> (เริ่ม, สิ้นสุด)
    "ช่วงเช้า": (8, 12), "ตอนเช้า": (8, 12), "เช้า": (8, 12),
    "ช่วงบ่าย": (12, 17), "ตอนบ่าย": (12, 17),
    "ช่วงเย็น": (17, 20), "ตอนเย็น": (17, 20), "เย็น": (17, 20),
    "หัวค่ำ": (18, 21), "ช่วงค่ำ": (18, 24), "ตอนค่ำ": (18, 24), "กลางคืน": (18, 24),
    "ดึก": (21, 24), "คืนนี้": (18, 24),
}


@dataclass
class Entities:
    date: date | None = None
    date_explicit: bool = False
    start: int | None = None
    end: int | None = None
    duration: int | None = None
    after: int | None = None
    before: int | None = None
    period: tuple[int, int] | None = None
    field: int | None = None
    name: str | None = None
    phone: str | None = None
    booking_id: str | None = None
    notes: list[str] = dc_field(default_factory=list)

    @property
    def has_slot_info(self) -> bool:
        return any(v is not None for v in (self.date, self.start, self.duration, self.field,
                                           self.after, self.before, self.period))

    @property
    def window(self) -> tuple[int, int] | None:
        if self.after is None and self.before is None and self.period is None:
            return None
        lo, hi = self.period or (8, 24)
        if self.after is not None:
            lo = max(lo, self.after) if self.period else self.after
        if self.before is not None:
            hi = min(hi, self.before) if self.period else self.before
        return lo, hi


def normalize(text: str) -> str:
    t = text.translate(THAI_DIGITS).strip()
    t = t.replace("：", ":")
    t = _NUM_RE.sub(lambda m: f" {_NUM_WORDS[m.lastindex - 1][1]} ", t)
    t = re.sub(r"ทุ่มนึง|ทุ่มหนึ่ง", "1 ทุ่ม", t)
    t = re.sub(r"[ \t]+", " ", t)
    return t


# ---------------- วันที่ ----------------
def _year(y: str | None, base: date) -> int | None:
    if not y:
        return None
    y_i = int(y)
    if y_i >= 2400:
        return y_i - 543
    if y_i >= 1900:
        return y_i
    if y_i >= 50:            # 69 -> พ.ศ. 2569
        return 2500 + y_i - 543
    return 2000 + y_i


def _safe_date(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _roll_forward(d: date | None, today: date, year_given: bool) -> date | None:
    if d and not year_given and d < today:
        return _safe_date(d.year + 1, d.month, d.day)
    return d


def parse_date(t: str, today: date) -> tuple[date | None, str]:
    """คืน (วันที่, ข้อความที่ตัดส่วนวันที่ออกแล้ว)"""
    def cut(m):
        return t[:m.start()] + " " + t[m.end():]

    # 15/12, 15/12/2569, 15-12-26
    m = re.search(r"(?<!\d)(\d{1,2})\s*/\s*(\d{1,2})(?:\s*/\s*(\d{2,4}))?(?!\d)", t)
    if m:
        y = _year(m.group(3), today)
        d = _safe_date(y or today.year, int(m.group(2)), int(m.group(1)))
        if d:
            return _roll_forward(d, today, y is not None), cut(m)

    # 15 ธ.ค. 69 / วันที่ 15 ธันวาคม 2569 / 15 เดือนธันวา
    m = re.search(rf"(?:วันที่\s*)?(\d{{1,2}})\s*(?:เดือน\s*)?({_MONTH_RE})\s*(?:ปี\s*)?(\d{{2,4}})?", t)
    if m:
        y = _year(m.group(3), today)
        d = _safe_date(y or today.year, _MONTH_LOOKUP[m.group(2)], int(m.group(1)))
        if d:
            return _roll_forward(d, today, y is not None), cut(m)

    # วันที่ 7 เดือน 12 (ปี 2569)
    m = re.search(r"(?:วันที่\s*)?(\d{1,2})\s*เดือน\s*(?:ที่\s*)?(\d{1,2})(?:\s*(?:ปี\s*)?(\d{4}))?", t)
    if m:
        y = _year(m.group(3), today)
        d = _safe_date(y or today.year, int(m.group(2)), int(m.group(1)))
        if d:
            return _roll_forward(d, today, y is not None), cut(m)

    # วันที่ 20 (เดือนหน้า)
    m = re.search(r"วันที่\s*(\d{1,2})(?!\s*(?:โมง|ทุ่ม|:|ชั่วโมง|ชม))", t)
    if m:
        day = int(m.group(1))
        if "เดือนหน้า" in t:
            y, mo = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
            d = _safe_date(y, mo, day)
            t2 = cut(m).replace("เดือนหน้า", " ")
            return d, t2
        d = _safe_date(today.year, today.month, day)
        if d and d < today:
            y, mo = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
            d = _safe_date(y, mo, day)
        if d:
            return d, cut(m)

    for word, off in (("มะรืนนี้", 2), ("มะรืน", 2), ("พรุ่งนี้", 1), ("พรุ้งนี้", 1),
                      ("วันนี้", 0), ("คืนนี้", 0), ("เย็นนี้", 0), ("ตอนนี้", 0)):
        if word in t:
            keep = word if word in ("คืนนี้", "เย็นนี้") else ""   # ให้ช่วงเวลายังถูกอ่านได้
            return today + timedelta(days=off), t.replace(word, f" {keep} ", 1)

    # (วัน)เสาร์นี้ / เสาร์หน้า / วันศุกร์
    m = re.search(rf"(?:วัน)?({_WD_RE})\s*(นี้|หน้า)?", t)
    if m:
        wd = _WEEKDAYS[m.group(1)]
        if m.group(2) == "หน้า":
            # "X หน้า" = วัน X ของสัปดาห์หน้า (สัปดาห์เริ่มวันจันทร์)
            # เช่น วันศุกร์ที่ 11: จันทร์หน้า = 14, ศุกร์หน้า = 18, อาทิตย์หน้า = 20
            next_monday = today + timedelta(days=7 - today.weekday())
            d = next_monday + timedelta(days=wd)
        else:
            d = today + timedelta(days=(wd - today.weekday()) % 7)   # วัน X ที่จะถึง
        return d, cut(m)

    if re.search(r"สัปดาห์หน้า|อาทิตย์หน้า|เดือนหน้า", t):
        return None, t
    return None, t


# ---------------- เวลา ----------------
_TIME_PATTERNS = [
    # (regex, ฟังก์ชันแปลงเป็นชั่วโมง)
    (r"เที่ยงคืน", lambda m: 24),
    (r"(\d{1,2})\s*[:.]\s*(\d{2})\s*(?:น\.?|นาฬิกา)?", lambda m: int(m.group(1))),
    (r"(\d)\s*ทุ่ม", lambda m: 18 + int(m.group(1)) if 1 <= int(m.group(1)) <= 5 else None),
    (r"ตี\s*(\d)", lambda m: None),
    (r"บ่ายโมง", lambda m: 13),
    (r"บ่าย\s*(\d{1,2})\s*(?:โมง)?", lambda m: 12 + int(m.group(1))   # "ตอนบ่าย" เฉย ๆ = ช่วง
     if int(m.group(1)) <= 5 else None),
    (r"เที่ยง(?:วัน)?", lambda m: 12),
    (r"(\d{1,2})\s*โมง\s*(เช้า|เย็น)?", lambda m: _mong(int(m.group(1)), m.group(2))),
    (r"(\d{1,2})\s*(?:น\.|นาฬิกา)", lambda m: int(m.group(1))),
]


def _mong(n: int, suffix: str | None) -> int | None:
    if suffix == "เย็น":
        return n + 12 if 1 <= n <= 6 else None
    if suffix == "เช้า":
        return n if 5 <= n <= 11 else None
    if 7 <= n <= 11:
        return n
    if n == 12:
        return 12
    if 1 <= n <= 6:
        return n + 12
    return None


def parse_times(t: str) -> list[tuple[int, int, int]]:
    """[(ตำแหน่ง, ชั่วโมง, ความยาว)] ไม่ทับซ้อนกัน เรียงตามตำแหน่ง"""
    found: list[tuple[int, int, int]] = []
    taken = [False] * (len(t) + 1)
    for pat, conv in _TIME_PATTERNS:
        for m in re.finditer(pat, t):
            if any(taken[m.start():m.end()]):
                continue
            h = conv(m)
            for i in range(m.start(), m.end()):
                taken[i] = True
            if h is not None and 0 <= h <= 24:
                found.append((m.start(), h, m.end() - m.start()))
    # 18-20 / 18 ถึง 20 (ตัวเลขเปล่า)
    for m in re.finditer(r"(?<![\d:.])(\d{1,2})\s*(?:-|–|ถึง)\s*(\d{1,2})(?![\d:.]|\s*(?:ชั่วโมง|ชม|โมง|ทุ่ม))", t):
        if any(taken[m.start():m.end()]):
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if 6 <= a <= 24 and 6 <= b <= 24:
            found += [(m.start(), a, 1), (m.start(2), b, 1)]
    return sorted(found)


def parse_duration(t: str) -> tuple[int | None, str]:
    if re.search(r"ชั่วโมงเดียว|ชม\.?\s*เดียว", t):
        return 1, re.sub(r"ชั่วโมงเดียว|ชม\.?\s*เดียว", " ", t)
    m = re.search(r"(\d{1,2})\s*(?:ชั่วโมง|ชม\.?|hr|hours?)", t)
    if m:
        return int(m.group(1)), t[:m.start()] + " " + t[m.end():]
    return None, t


def extract(text: str, today: date) -> Entities:
    e = Entities()
    t = normalize(text)

    m = re.search(r"BK-\d{8}-[0-9A-Z]{3,5}", text.upper())
    if m:
        e.booking_id = m.group(0)
        t = t.replace(m.group(0), " ").replace(m.group(0).lower(), " ")

    m = re.search(r"(?<!\d)(0\d{1,2}[- ]?\d{3}[- ]?\d{4})(?!\d)", t)
    if m:
        e.phone = re.sub(r"\D", "", m.group(1))
        t = t.replace(m.group(1), " ")

    m = re.search(r"ชื่อ(?:ผู้จอง|คนจอง)?\s*(?:คือ|:)?\s*(?:คุณ)?\s*([^\s,\d]{1,30}(?:\s+[^\s,\d]{1,30})?)", t)
    if m and not re.match(r"(อะไร|ใคร)", m.group(1)):
        e.name = m.group(1).strip()
        t = t[:m.start()] + " " + t[m.end():]

    m = re.search(r"สนาม\s*(?:ที่|เบอร์|หมายเลข|no\.?)?\s*(\d)(?!\d)", t, re.I)
    if m:
        e.field = int(m.group(1))
        t = t[:m.start()] + " " + t[m.end():]

    e.date, t = parse_date(t, today)
    e.date_explicit = e.date is not None
    e.duration, t = parse_duration(t)

    # หลัง 2 ทุ่ม / ตั้งแต่ 6 โมงเย็น / ก่อน 5 โมงเย็น
    for kw, attr in (("หลัง", "after"), ("ตั้งแต่", "after"), ("ก่อน", "before")):
        m = re.search(kw, t)
        if not m:
            continue
        tail = t[m.end():m.end() + 16]
        times = parse_times(tail)
        if times and tail[:times[0][0]].strip() == "":
            setattr(e, attr, times[0][1])
            t = t[:m.start()] + " " + t[m.end() + times[0][0] + times[0][2]:]

    for word, rng in sorted(PERIODS.items(), key=lambda x: -len(x[0])):
        if word in t:
            e.period = rng
            break

    times = parse_times(t)
    if times:
        e.start = times[0][1]
        if len(times) >= 2 and times[1][1] > e.start:
            e.end = times[1][1]
        if e.start == 24:
            e.start, e.end = None, None
    if e.start is not None and e.end is None and e.duration:
        e.end = e.start + e.duration
    return e

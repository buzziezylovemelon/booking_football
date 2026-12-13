"""ค้นกฎสนามสำหรับ RAG มี 2 แบบ เลือกด้วย RAG_BACKEND ใน .env

- vector (ค่าเริ่มต้น): embedding (sentence-transformers บน PyTorch) + ChromaDB ดู rag_vector.py
  ค้นตาม "ความหมาย" เจอแม้คำในคำถามไม่ตรงกับเอกสาร
- ngram: เทียบตัวอักษร 2-3 ตัวติดกัน ไม่ต้องโหลดโมเดล ใช้เป็นตัวสำรอง
  ถ้าโหลดแบบ vector ไม่ได้ (ไม่ได้ติดตั้งไลบรารี / ไม่มีอินเทอร์เน็ตตอนโหลดโมเดลครั้งแรก)
  ระบบจะตกมาใช้แบบนี้เอง

ผลลัพธ์ทั้งสองแบบเป็นรูปแบบเดียวกัน: [{"title", "body", "score"}]
"""
import logging
import math
import re
from collections import Counter
from functools import lru_cache

from .config import RAG_BACKEND, RULES_FILE

log = logging.getLogger("rag")
_vector_failed = False

STOP_RE = re.compile("ใช่ไหม|หรือเปล่า|ไหม|มั้ย|ครับ|ค่ะ|คะ|นะ|จ้า|บ้าง|อะไร|ยังไง|อย่างไร")

# คำพ้องที่ลูกค้าชอบใช้ -> คำในเอกสาร
SYNONYMS = {
    "ปุ่มเหล็ก": "สตั๊ดปุ่มเหล็ก รองเท้า", "สตั๊ด": "รองเท้า สตั๊ด", "ร้องเท้า": "รองเท้า",
    "จอดรถ": "ที่จอดรถ", "รถ": "ที่จอดรถ", "อาบน้ำ": "ห้องอาบน้ำ", "ฝากของ": "ล็อกเกอร์",
    "เหล้า": "แอลกอฮอล์", "เบียร์": "แอลกอฮอล์", "บุหรี่": "สูบบุหรี่", "ยกเลิก": "ยกเลิกเลื่อน คืนเงิน",
    "เลื่อน": "เลื่อนการจอง", "คืนเงิน": "คืนเงิน ยกเลิก", "บอล": "ลูกฟุตบอล อุปกรณ์",
    "เอี๊ยม": "เสื้อเอี๊ยม", "เปิด": "เวลาเปิด-ปิด", "ปิด": "เวลาเปิด-ปิด", "โทร": "ติดต่อแอดมิน",
    "ฝน": "ฝนตก เลื่อน", "สลิป": "สลิป ชำระเงิน", "โอน": "ชำระเงิน พร้อมเพย์",
}


def _ngrams(text: str) -> Counter:
    t = re.sub(r"\s+", "", STOP_RE.sub("", text.lower()))
    grams = Counter()
    for n in (2, 3):
        for i in range(len(t) - n + 1):
            grams[t[i:i + n]] += 1
    return grams


@lru_cache(maxsize=1)
def _docs() -> list[dict]:  # แบ่งเอกสารตามหัวข้อ "## " หนึ่งหัวข้อ = หนึ่งชิ้น
    text = RULES_FILE.read_text(encoding="utf-8")
    docs = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        title, _, body = block.partition("\n")
        body = body.strip()
        docs.append({"title": title.strip(), "body": body,
                     "grams": _ngrams(title + " " + title + " " + body)})
    return docs


def _cosine(a: Counter, b: Counter) -> float:
    common = set(a) & set(b)
    num = sum(a[k] * b[k] for k in common)
    den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return num / den if den else 0.0


def search(query: str, k: int = 3, backend: str | None = None) -> list[dict]:
    """ค้นหัวข้อกฎที่เกี่ยวข้องที่สุด k อันดับ"""
    global _vector_failed
    backend = backend or RAG_BACKEND
    if backend == "vector" and not _vector_failed:
        try:
            from . import rag_vector
            return rag_vector.search(query, k)
        except Exception as exc:  # noqa: BLE001
            _vector_failed = True
            log.warning("ค้นแบบ vector ไม่ได้ (%s) ใช้แบบ ngram แทน", exc)
    return search_ngram(query, k)


def active_backend() -> str:
    return "ngram" if RAG_BACKEND != "vector" or _vector_failed else "vector"


def warmup() -> None:
    """โหลดโมเดล embedding + สร้างดัชนีล่วงหน้า คำถามแรกจะได้ไม่ช้า"""
    if RAG_BACKEND == "vector":
        search("เวลาเปิดปิด", 1)


def search_ngram(query: str, k: int = 3) -> list[dict]:
    q = query
    for word, extra in SYNONYMS.items():
        if word in query:
            q += " " + extra
    qg = _ngrams(q)
    scored = []
    for d in _docs():
        s = _cosine(qg, d["grams"])
        if d["title"] in q:
            s += 0.3
        scored.append((s, d))
    scored.sort(key=lambda x: -x[0])
    return [{"title": d["title"], "body": d["body"], "score": round(s, 3)}
            for s, d in scored[:k] if s > 0.05]


def all_sections() -> list[dict]:
    return [{"title": d["title"], "body": d["body"]} for d in _docs()]

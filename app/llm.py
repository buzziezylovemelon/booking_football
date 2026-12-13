"""เรียก Ollama (โมเดล qwen ในเครื่อง) — ถ้า Ollama ไม่ทำงาน ระบบยังตอบได้ด้วยกฎ"""
import json
import logging
import time

import httpx

from .config import LLM_TIMEOUT, OLLAMA_MODEL, OLLAMA_URL, USE_LLM

log = logging.getLogger("llm")
_status = {"ok": None, "checked": 0.0}

INTENTS = ["availability", "book", "price", "rules", "camera", "status", "cancel", "greeting",
           "other"]


def available() -> bool:
    if not USE_LLM:
        return False
    if time.time() - _status["checked"] < 30 and _status["ok"] is not None:
        return _status["ok"]
    try:
        r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        names = [m["name"] for m in r.json().get("models", [])]
        _status["ok"] = any(n == OLLAMA_MODEL or n.startswith(OLLAMA_MODEL + ":") for n in names)
        if not _status["ok"]:
            log.warning("Ollama ทำงานแต่ไม่มีโมเดล %s (ollama pull %s)", OLLAMA_MODEL, OLLAMA_MODEL)
    except Exception:
        _status["ok"] = False
    _status["checked"] = time.time()
    return _status["ok"]


def chat(messages: list[dict], fmt=None, max_tokens: int = 300,
         temperature: float = 0.2) -> str | None:
    if not available():
        return None
    body = {"model": OLLAMA_MODEL, "messages": messages, "stream": False, "keep_alive": "30m",
            "options": {"temperature": temperature, "num_predict": max_tokens}}
    if fmt is not None:
        body["format"] = fmt
    try:
        r = httpx.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=LLM_TIMEOUT)
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
    except Exception as exc:  # noqa: BLE001
        log.warning("Ollama error: %s", exc)
        _status["ok"] = None
        return None


def classify_intent(text: str) -> str | None:
    """ใช้เมื่อกฎคำสำคัญตีความไม่ออก"""
    schema = {"type": "object",
              "properties": {"intent": {"type": "string", "enum": INTENTS}},
              "required": ["intent"]}
    system = (
        "คุณคือตัวจำแนกเจตนาของแชตจองสนามฟุตบอล ตอบเป็น JSON เท่านั้น\n"
        "availability = ถามว่าสนามว่างไหม/ว่างกี่โมง\n"
        "book = ต้องการจองสนาม\n"
        "price = ถามราคา/ค่าสนาม\n"
        "rules = ถามกฎ ข้อห้าม รองเท้า ที่จอดรถ สิ่งอำนวยความสะดวก การยกเลิก\n"
        "camera = ถามว่าตอนนี้มีคนเล่นอยู่ไหม/ขอดูกล้อง\n"
        "status = ถามสถานะการจองของตัวเอง\n"
        "cancel = ต้องการยกเลิกสิ่งที่กำลังคุย\n"
        "greeting = ทักทาย/ขอความช่วยเหลือ\n"
        "other = เรื่องอื่น"
    )
    out = chat([{"role": "system", "content": system}, {"role": "user", "content": text}],
               fmt=schema, max_tokens=30, temperature=0)
    if not out:
        return None
    try:
        intent = json.loads(out).get("intent")
        return intent if intent in INTENTS else None
    except json.JSONDecodeError:
        return None


def answer_from_rules(question: str, snippets: list[dict]) -> str | None:
    context = "\n\n".join(f"[{s['title']}]\n{s['body']}" for s in snippets)
    system = (
        "คุณคือแอดมินสนามฟุตบอล Demo Arena ตอบลูกค้าเป็นภาษาไทย สุภาพ กระชับ 1-3 ประโยค "
        "ลงท้ายด้วย 'ครับ' ใช้เฉพาะข้อมูลในเอกสารด้านล่างเท่านั้น "
        "ถ้าเอกสารไม่มีคำตอบ ให้ตอบว่า 'ขออภัยครับ เรื่องนี้ต้องสอบถามแอดมินโดยตรงที่ 081-234-5678'\n\n"
        f"เอกสาร:\n{context}"
    )
    return chat([{"role": "system", "content": system}, {"role": "user", "content": question}],
                max_tokens=220, temperature=0.1)


def small_talk(text: str) -> str | None:
    system = (
        "คุณคือแอดมินแชตของสนามฟุตบอล Demo Arena ตอบภาษาไทยสั้น ๆ 1-2 ประโยค สุภาพ ลงท้าย 'ครับ' "
        "ห้ามแต่งข้อมูลราคา เวลาว่าง หรือกฎขึ้นเอง ถ้าลูกค้าถามเรื่องอื่นที่ไม่เกี่ยวกับสนาม "
        "ให้ตอบสั้น ๆ แล้วชวนกลับมาเรื่องการจองสนาม"
    )
    return chat([{"role": "system", "content": system}, {"role": "user", "content": text}],
                max_tokens=120, temperature=0.5)


def warmup() -> None:
    """โหลดโมเดลเข้าหน่วยความจำล่วงหน้า (ครั้งแรกอาจใช้เวลาเกือบนาที)"""
    if not available():
        return
    try:
        httpx.post(f"{OLLAMA_URL}/api/generate",
                   json={"model": OLLAMA_MODEL, "prompt": "", "keep_alive": "30m"}, timeout=180)
    except Exception as exc:  # noqa: BLE001
        log.warning("warmup failed: %s", exc)

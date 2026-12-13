"""LangChain Agent บน qwen2.5:3b (Ollama ในเครื่อง)

โครงสร้าง: create_agent (LangChain 1.x บน LangGraph) + tools 6 ตัว + middleware ตรวจอาร์กิวเมนต์

    ข้อความลูกค้า + [ข้อมูลจากระบบ: วัน/เวลาที่ตัวแปลงกฎอ่านได้]
      -> LLM เลือก tool + อาร์กิวเมนต์          (หน้าที่ของ LLM: "เข้าใจ" และ "เลือก")
      -> middleware แก้อาร์กิวเมนต์ที่เดาเอง     (วัน/เวลาจากตัวแปลงกฎ, ตัดเลขสนามที่ลูกค้าไม่ได้พูด)
      -> tool ทำงานและตอบลูกค้าโดยตรง           (return_direct: ตัวเลขทุกตัวมาจากโค้ด)
      -> คำถามเรื่องกฎ: LLM ตอบจากข้อความที่ RAG ค้นมา ด้วย prompt เฉพาะ

ทำไมไม่ให้ LLM เรียบเรียงคำตอบเอง: วัดผลรอบแรก (eval/results/stage4_agent_v1.md) แล้ว
โมเดล 3B ทำข้อมูลหาย แต่งตัวเลข และเติมเลขสนามเอง จึงให้ LLM ทำเฉพาะส่วนที่เก่ง

ตัวกันความผิดพลาด
1. วันที่/เวลา: ถ้าตัวแปลงกฎอ่านได้ ใช้ค่านั้นแทนค่าที่ LLM ใส่
2. เลขสนาม: ใส่ได้เฉพาะเลขที่ลูกค้าพูดถึงจริงในบทสนทนา
3. การจอง: prepare_booking แค่ตั้งร่าง จองจริงเมื่อลูกค้าพิมพ์ "ยืนยัน"
4. ไม่เรียก tool แต่คำถามเป็นเรื่องสนาม (ดูจากคำสำคัญ) -> ให้บอตกฎตอบแทน
5. คำตอบแบบไม่ใช้ tool ต้องไม่มีตัวเลขที่ไม่มีในข้อความ (กันแต่งราคา/เวลา)
6. tool ผิดพลาด / LLM ช้า / Ollama ล่ม -> คืน None ให้บอตกฎตอบแทน
"""
from __future__ import annotations

import contextvars
import dataclasses
import logging
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import date

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from .. import booking as B
from .. import chat, rag
from .. import llm as llm_status
from ..config import LLM_TIMEOUT, MAX_HOURS, OLLAMA_MODEL, OLLAMA_URL
from ..nlp import extract
from .tools import ALL_TOOLS, datetime_hint

log = logging.getLogger("agent")

MAX_TOOL_ROUNDS = 3
RECENT_TURNS = 3   # ข้อความลูกค้าล่าสุดที่ใช้ตรวจเลขสนาม (ไม่ส่งให้ LLM ดูประวัติ ดูหมายเหตุใน run)
HINT_MARK = "\n\n[ข้อมูลจากระบบ:"
TOOL_INTENTS = {"availability", "book", "price", "rules", "camera", "status"}

SYSTEM_PROMPT = """คุณคือแอดมินแชตของสนามฟุตบอล Demo Arena (หญ้าเทียม 7 คน 6 สนาม เปิด 08:00-24:00)
ตอบภาษาไทย สั้น สุภาพ ลงท้าย "ครับ" ไม่ใช้อิโมจิ

กฎ
1. เรื่องตารางว่าง ราคา กฎสนาม สิ่งอำนวยความสะดวก กล้อง สถานะการจอง หรือการจอง ต้องเรียก tool เสมอ
2. วันที่และเวลาให้ใช้ตาม [ข้อมูลจากระบบ] ท้ายข้อความลูกค้า วันที่ส่งให้ tool เป็น YYYY-MM-DD
3. ใส่ field เฉพาะเมื่อลูกค้าบอกเลขสนามเอง ห้ามเดา
4. ลูกค้าอยากจอง (จอง บุ๊ค ล็อคสนาม) และรู้วันกับเวลา -> prepare_booking
   ถามว่างไหมเฉย ๆ -> get_availability
5. ถ้าไม่รู้วันหรือเวลาที่จะจอง ให้ถามลูกค้าสั้น ๆ
6. เรื่องที่ไม่เกี่ยวกับสนาม ตอบสั้น ๆ แล้วชวนกลับมาเรื่องจองสนาม"""

_today: contextvars.ContextVar[date | None] = contextvars.ContextVar("agent_today", default=None)
_humans: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar("agent_humans",
                                                                         default=None)


@dataclass
class AgentResult:
    messages: list[dict]
    trace: list[dict] = field(default_factory=list)
    used_tools: list[str] = field(default_factory=list)
    note: str = ""
    ms: int = 0


# ---------------- ตรวจ/แก้อาร์กิวเมนต์ที่ LLM ส่งมา ----------------
_ARGS = {t.name: set(t.args) for t in ALL_TOOLS}


def _strip_hint(text: str) -> str:
    return text.split(HINT_MARK)[0]


def sanitize_args(name: str, args: dict, human_texts: list[str], today: date) -> dict:
    """แก้ค่าที่โมเดลเล็กมักเดาเอง โดยยึดสิ่งที่ลูกค้าพูดจริง (อ่านด้วยตัวแปลงกฎ)

    - วัน/เวลา/ช่วงเวลา/ชื่อ: ถ้าตัวแปลงกฎอ่านได้ ใช้ค่านั้น
    - เวลาที่ลูกค้าไม่ได้พูดเลย: ตัดทิ้ง (วัดแล้วโมเดลชอบเติม 16-20, 8-18 เอง)
    - วันที่ลูกค้าไม่ได้พูด: ตัดทิ้ง (จอง -> ระบบถามกลับ, ดูตารางว่าง -> แสดงวันนี้พร้อมบอกชัด)
    - เลขสนาม: ใช้ได้เฉพาะเลขที่ลูกค้าพูดถึงในบทสนทนา และเติมให้ถ้าลูกค้าพูดแต่โมเดลไม่ใส่
    """
    allowed = _ARGS.get(name, set())
    a = {k: v for k, v in args.items() if k in allowed and v is not None}
    if not human_texts:
        return a
    cur = extract(human_texts[-1], today)
    said = [extract(t, today) for t in human_texts]
    if "date" in allowed:
        if cur.date:
            a["date"] = cur.date.isoformat()
        elif not any(e.date for e in said):
            a.pop("date", None)          # ไม่ให้เดาว่าเป็นวันนี้ (tool จะบอกเองว่าใช้ค่าเริ่มต้น)
    if "start" in allowed:
        if cur.start is not None:
            a["start"] = cur.start
            if cur.end is not None:
                a["end"] = cur.end
            elif cur.duration:
                a["end"] = cur.start + cur.duration
            elif "end" in a and name != "get_availability":
                a.pop("end")
        elif cur.window and name == "get_availability":
            a["start"], a["end"] = cur.window
        elif not any(e.start is not None or e.window for e in said):
            a.pop("start", None)
            a.pop("end", None)
    if "min_hours" in allowed:
        if cur.duration and cur.start is None:
            a["min_hours"] = cur.duration
        elif not isinstance(a.get("min_hours", 1), int) or not 1 <= a.get("min_hours", 1) <= MAX_HOURS:
            a.pop("min_hours", None)     # เช่นเอา "30 นาที" มาใส่เป็น 30 ชั่วโมง
    if "field" in allowed:
        fields_said = [e.field for e in said if e.field]
        if a.get("field") is not None and a["field"] not in fields_said:
            a.pop("field")
        if cur.field and a.get("field") is None:
            a["field"] = cur.field
    if "name" in allowed and cur.name:
        a["name"] = cur.name
    return a


def _sanitize_middleware():
    from langchain.agents.middleware import wrap_tool_call

    @wrap_tool_call
    def sanitize(request, handler):
        humans = _humans.get() or [_strip_hint(str(m.content)) for m in request.state["messages"]
                                   if isinstance(m, HumanMessage)]
        call = request.tool_call
        fixed = sanitize_args(call["name"], call["args"], humans, _today.get() or B.today())
        if fixed != call["args"]:
            log.info("แก้อาร์กิวเมนต์ %s: %s -> %s", call["name"], call["args"], fixed)
            request = dataclasses.replace(request, tool_call={**call, "args": fixed})
        return handler(request)

    return sanitize


# ---------------- agent ----------------
_agent = None
_agent_lock = threading.Lock()
_recent: dict[str, deque] = {}


def _model():
    from langchain_ollama import ChatOllama

    return ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_URL, temperature=0, num_predict=200,
                      keep_alive="30m", client_kwargs={"timeout": LLM_TIMEOUT})


def _build():
    global _agent
    if _agent is not None:
        return _agent
    with _agent_lock:
        if _agent is None:
            from langchain.agents import create_agent

            _agent = create_agent(_model(), tools=ALL_TOOLS, system_prompt=SYSTEM_PROMPT,
                                  middleware=[_sanitize_middleware()])
    return _agent


def reset(user_key: str) -> None:
    _recent.pop(user_key, None)


def with_hint(message: str, today: date | None = None) -> str:
    # โมเดลเล็กทำตามข้อความล่าสุดได้ดีกว่า system prompt -> ย้ำกฎสำคัญทุกครั้ง
    return (f"{message}{HINT_MARK} {datetime_hint(message, today)} | "
            f"ถ้าเป็นคำถามเรื่องสนาม (ว่าง ราคา กฎ สิ่งอำนวยความสะดวก กล้อง สถานะ จอง) "
            f"ต้องเรียก tool]")


_NUM = re.compile(r"\d[\d,]*(?:[.:]\d+)?")


def _numbers(text: str) -> set[str]:
    out = set()
    for n in _NUM.findall(text or ""):
        n = n.replace(",", "")
        out.add(n)
        if n.endswith((".00", ":00")) and len(n) > 3:
            out.add(n[:-3])
    return out


def grounded(answer: str, sources: str) -> bool:
    """ตัวเลขทุกตัวในคำตอบต้องมีอยู่ในแหล่งข้อมูล"""
    src = _numbers(sources)
    return all(n in src or n.split(":")[0] in src for n in _numbers(answer))


def _keyword_intent(message: str, today: date) -> str:
    return chat.understand(message, today, use_llm=False)["intent"]


def run(user_key: str, message: str, today: date | None = None) -> AgentResult | None:
    """คืน None เมื่อ Agent ตอบไม่ได้อย่างมั่นใจ ให้ผู้เรียกใช้บอตกฎเดิมแทน"""
    if not llm_status.available():
        return None
    today = today or B.today()
    t0 = time.perf_counter()
    recent = _recent.setdefault(user_key, deque(maxlen=RECENT_TURNS))
    prompt = with_hint(message, today)
    # ไม่ส่งประวัติแชตให้ LLM: วัดแล้วโมเดล 3B เห็นคำตอบเก่าที่เป็นข้อความ แล้วเลียนแบบ
    # ตอบเองโดยไม่เรียก tool ความต่อเนื่องของการจอง (สนาม/วัน/ชื่อ) ระบบเดิมจำไว้ใน Session แทน
    tokens = (_today.set(today), _humans.set([*recent, message]))
    try:
        state = _build().invoke(
            {"messages": [HumanMessage(prompt)]},
            config={"configurable": {"user_key": user_key},
                    "recursion_limit": MAX_TOOL_ROUNDS * 2 + 1},
        )
    except Exception as exc:  # noqa: BLE001  timeout / รอบเกิน / Ollama พัง
        log.warning("agent failed: %s", exc)
        return None
    finally:
        _today.reset(tokens[0])
        _humans.reset(tokens[1])
    recent.append(message)

    new = state["messages"][1:]
    trace, tool_msgs = [], []
    for m in new:
        if isinstance(m, AIMessage) and m.tool_calls:
            for c in m.tool_calls:
                trace.append({"tool": c["name"], "args": c["args"]})
        elif isinstance(m, ToolMessage):
            tool_msgs.append(m)
            for t in trace:
                if t["tool"] == m.name and "output" not in t:
                    t["output"] = str(m.content)[:300]
                    break
    used = [m.name for m in tool_msgs]

    if any(getattr(m, "status", "") == "error" for m in tool_msgs):
        log.info("tool error -> fallback: %s", [str(m.content)[:80] for m in tool_msgs])
        return None

    note = ""
    if tool_msgs:
        parts = []
        for m in tool_msgs:
            if m.name == "search_rules":
                hits = rag.search(message, k=2)
                answer = (llm_status.answer_from_rules(message, hits) or "").strip()
                if len(answer) < 8 or answer.rstrip("?ครับ ") in message:   # ทวนคำถาม/ว่าง
                    answer = f"{hits[0]['title']}: {hits[0]['body']}" if hits else str(m.content)
                parts.append(answer)
            else:
                parts.append(str(m.content))
        reply = "\n\n".join(parts)
        artifacts = [a for m in tool_msgs for a in (m.artifact or [])]
    else:
        final = next((m.content for m in reversed(new) if isinstance(m, AIMessage)), "").strip()
        intent = _keyword_intent(message, today)
        if intent in TOOL_INTENTS:
            log.info("ไม่เรียก tool แต่เป็นเรื่องสนาม (%s) -> บอตกฎตอบ", intent)
            return None
        if not final or not grounded(final, prompt):
            return None
        if final.rstrip("?ครับค่ะ ") in message:       # ทวนคำถามกลับมา = ตอบไม่ได้
            return None
        reply, artifacts, note = final, [], "ตอบเองโดยไม่ใช้ tool"

    msgs = [{"type": "text", "text": reply}] + artifacts
    return AgentResult(msgs, trace, used, note, int((time.perf_counter() - t0) * 1000))


def plan(message: str, today: date) -> list[dict]:
    """ขั้นแรกของ Agent อย่างเดียว (ใช้วัดผล): LLM เลือก tool อะไร + อาร์กิวเมนต์หลังผ่านตัวตรวจ"""
    from langchain_core.messages import SystemMessage

    r = _model().bind_tools(ALL_TOOLS).invoke([SystemMessage(SYSTEM_PROMPT),
                                               HumanMessage(with_hint(message, today))])
    return [{"name": c["name"], "raw_args": c["args"],
             "args": sanitize_args(c["name"], c["args"], [message], today)}
            for c in r.tool_calls]

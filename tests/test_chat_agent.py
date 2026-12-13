"""แชตที่ต่อกับ Agent (ขั้น 5): เลือกเส้นทาง, ส่งต่อให้บอตกฎ, จองต่อเนื่องข้าม Agent กับบอตกฎ

ใช้ Agent จำลองที่เรียก tool จริง (ไม่ใช้ LLM) เพื่อให้ผลแน่นอน
"""
import pytest

pytest.importorskip("langchain")

from app import booking as B  # noqa: E402
from app import chat  # noqa: E402
from app.agent import agent  # noqa: E402
from app.agent import tools as T  # noqa: E402
from conftest import future  # noqa: E402

USER = "test:flow"


@pytest.fixture
def fake_agent(monkeypatch):
    """เปิด AGENT_MODE และแทน agent.run ด้วยตัวที่เรียก tool จริงตามข้อความ"""
    calls = []

    def run(user_key, message, today=None):
        calls.append(message)
        cfg = {"configurable": {"user_key": user_key}}
        if "ว่างไหม" in message:
            out = T.get_availability.invoke(
                {"date": future(5).isoformat(), "start": 20, "end": 22}, config=cfg)
            return agent.AgentResult([{"type": "text", "text": out}],
                                     used_tools=["get_availability"])
        if message.startswith("จองสนาม"):
            out = T.prepare_booking.invoke({"field": 2}, config=cfg)   # ไม่บอกวัน/เวลา
            return agent.AgentResult([{"type": "text", "text": out}],
                                     used_tools=["prepare_booking"])
        return None                                                   # ไม่มั่นใจ

    monkeypatch.setattr(chat, "AGENT_MODE", True)
    monkeypatch.setattr(agent, "run", run)
    return calls


def text_of(msgs):
    return "\n".join(m.get("text", "") for m in msgs)


def test_agent_off_uses_rules_only(monkeypatch):
    called = []
    monkeypatch.setattr(agent, "run", lambda *a, **k: called.append(a))
    chat.handle(USER, "พรุ่งนี้มีสนามไหนว่างบ้าง")
    assert called == [] and chat.last_route(USER)["route"] == "rules"


def test_booking_flow_across_agent_and_rules(fake_agent):
    out = text_of(chat.handle(USER, "วันนั้น 2 ทุ่มถึง 4 ทุ่มว่างไหม"))
    assert "ว่าง" in out and chat.last_route(USER)["route"] == "agent"

    out = text_of(chat.handle(USER, "จองสนาม 2"))            # ต่อร่างเดิม -> บอตกฎ
    assert "ขอชื่อผู้จอง" in out                              # วัน/เวลายังจำจากคำถามก่อน
    s = chat._get_session(USER)
    assert (s.date, s.start, s.end, s.field) == (future(5), 20, 22, 2)

    out = text_of(chat.handle(USER, "บัส"))                   # รอชื่อ -> บอตกฎ
    assert "สรุปรายการจอง" in out and chat.last_route(USER)["route"] == "rules"

    msgs = chat.handle(USER, "ยืนยัน")                         # รอยืนยัน -> บอตกฎ
    assert any(m["type"] == "link" for m in msgs)
    [b] = B.list_bookings(chat_user=USER)
    assert (b["field_id"], b["start_hour"], b["end_hour"], b["customer_name"]) == (2, 20, 22, "บัส")
    assert fake_agent == ["วันนั้น 2 ทุ่มถึง 4 ทุ่มว่างไหม"]   # Agent แค่ตอบคำถาม ไม่ได้จอง/ยืนยัน


def test_agent_prepare_booking_merges_into_draft(fake_agent):
    s = chat._get_session(USER)
    s.date, s.start, s.end = future(5), 20, 22
    out = text_of(chat.handle(USER, "จองสนามให้หน่อย สนาม 2 นะ"))  # มีคำถามแบบเปิด -> Agent
    assert "ขอชื่อผู้จอง" in out
    assert (s.date, s.start, s.end, s.field) == (future(5), 20, 22, 2)


def test_agent_unsure_falls_back_to_rules(fake_agent):
    out = text_of(chat.handle(USER, "ห้ามใส่ปุ่มเหล็กใช่ไหม"))
    assert "รองเท้า" in out
    r = chat.last_route(USER)
    assert r["route"] == "rules" and "agent" in r["note"]


@pytest.mark.parametrize("msg", ["ยกเลิก", "สวัสดีครับ"])
def test_simple_commands_skip_agent(fake_agent, msg):
    chat.handle(USER, msg)
    assert fake_agent == []


def test_api_returns_route_meta(fake_agent):
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        j = c.post("/api/chat", json={"user": "metauser", "message": "พรุ่งนี้ว่างไหม"}).json()
    assert j["meta"]["route"] == "agent" and j["meta"]["tools"] == ["get_availability"]


def test_book_field_after_availability_continues_draft_with_rules(fake_agent):
    chat.handle(USER, "วันนั้น 2 ทุ่มถึง 4 ทุ่มว่างไหม")                 # Agent จำวัน/เวลาในร่าง
    s = chat._get_session(USER)
    s.awaiting = None
    out = text_of(chat.handle(USER, "จองสนาม 3"))                         # บอตกฎต่อร่างเดิม
    assert chat.last_route(USER)["route"] == "rules"
    assert (s.date, s.start, s.end, s.field) == (future(5), 20, 22, 3)
    assert "ขอชื่อผู้จอง" in out


def test_question_while_waiting_for_name_goes_to_agent(fake_agent):
    s = chat._get_session(USER)
    s.date, s.start, s.end, s.field, s.awaiting = future(5), 20, 22, 2, "name"
    chat.handle(USER, "สนามยังว่างไหม")                                  # คำถาม -> Agent
    assert fake_agent == ["สนามยังว่างไหม"]
    chat.handle(USER, "บัส")                                              # คำตอบชื่อ -> บอตกฎ
    assert fake_agent == ["สนามยังว่างไหม"] and s.awaiting == "confirm"


def test_availability_without_date_does_not_overwrite_draft_date():
    s = chat._get_session(USER)
    s.date = future(5)
    T.get_availability.invoke({"start": 20, "end": 22}, config={"configurable": {"user_key": USER}})
    assert s.date == future(5)

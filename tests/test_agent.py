"""ตัวกันความผิดพลาดของ Agent (ไม่ใช้ LLM จริง: จำลองผลลัพธ์ของ agent)"""
from datetime import date

import pytest

pytest.importorskip("langchain")

from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402

from app.agent import agent  # noqa: E402
from app.agent.tools import ALL_TOOLS  # noqa: E402

USER = "test:agent"
TODAY = date(2026, 12, 11)   # ศุกร์


class FakeAgent:
    """แทน create_agent: คืน state ตามข้อความที่กำหนด หรือโยนข้อผิดพลาด"""

    def __init__(self, new_messages=None, error=None):
        self.new_messages = new_messages or []
        self.error = error
        self.calls = []

    def invoke(self, state, config=None):
        self.calls.append((state, config))
        if self.error:
            raise self.error
        return {"messages": state["messages"] + self.new_messages}


def tool_call(name, args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "c1", "type": "tool_call"}])


def tool_msg(name, content, artifact=None, status="success"):
    return ToolMessage(content, name=name, tool_call_id="c1", artifact=artifact, status=status)


@pytest.fixture(autouse=True)
def llm_up(monkeypatch):
    monkeypatch.setattr(agent.llm_status, "available", lambda: True)
    agent.reset(USER)
    yield
    agent.reset(USER)


def use(monkeypatch, fake):
    monkeypatch.setattr(agent, "_build", lambda: fake)
    return fake


# ---------------- ตัวตรวจอาร์กิวเมนต์ ----------------
def test_tools_answer_customer_directly():
    assert all(t.return_direct for t in ALL_TOOLS)


def test_sanitize_uses_rule_parsed_date_and_time():
    args = agent.sanitize_args("get_availability", {"date": "2026-12-11", "start": 19},
                               ["พรุ่งนี้ 2 ทุ่มถึง 4 ทุ่มว่างไหม"], TODAY)
    assert args == {"date": "2026-12-12", "start": 20, "end": 22}


def test_sanitize_drops_field_customer_never_said():
    args = agent.sanitize_args("get_availability", {"date": "2026-12-12", "field": 6},
                               ["พฤหัสหน้า 6 โมงเย็นว่างไหม"], TODAY)
    assert "field" not in args and args["date"] == "2026-12-17" and args["start"] == 18


def test_sanitize_keeps_field_said_earlier_in_chat():
    args = agent.sanitize_args("prepare_booking",
                               {"date": "2026-12-12", "start": 20, "end": 22, "field": 3},
                               ["สนาม 3 พรุ่งนี้ว่างไหม", "งั้นจอง 2 ทุ่มถึง 4 ทุ่ม"], TODAY)
    assert args["field"] == 3


def test_sanitize_window_and_duration():
    args = agent.sanitize_args("get_availability", {"date": "2026-12-12"},
                               ["พรุ่งนี้หลัง 2 ทุ่ม ว่างติดกัน 2 ชั่วโมงไหม"], TODAY)
    assert (args["start"], args["end"], args["min_hours"]) == (20, 24, 2)


def test_sanitize_drops_impossible_min_hours():
    args = agent.sanitize_args("get_availability", {"min_hours": 30},
                               ["ต้องมาก่อนเวลากี่นาที"], TODAY)
    assert "min_hours" not in args


def test_sanitize_ignores_unknown_args():
    assert agent.sanitize_args("quote_price", {"start": 17, "end": 19, "foo": 1},
                               ["17:00-19:00 ราคาเท่าไหร่"], TODAY) == {"start": 17, "end": 19}


def test_sanitize_drops_times_customer_never_said():
    assert agent.sanitize_args("quote_price", {"start": 8, "end": 18},
                               ["ค่าสนามชั่วโมงละกี่บาท"], TODAY) == {}
    args = agent.sanitize_args("get_availability", {"date": "2026-12-20", "start": 16, "end": 20,
                                                    "field": 5},
                               ["วันที่ 20 ธันวา สนาม 5 ว่างไหม"], TODAY)
    assert args == {"date": "2026-12-20", "field": 5}


def test_sanitize_booking_without_date_lets_system_ask():
    args = agent.sanitize_args("prepare_booking", {"date": "2026-12-11", "start": 20, "end": 22},
                               ["ขอจองตอนสองทุ่มครับ"], TODAY)
    assert "date" not in args and args["start"] == 20


def test_sanitize_adds_field_customer_said():
    args = agent.sanitize_args("get_availability", {"date": "2026-12-12", "start": 20},
                               ["จองสนาม 2 พรุ่งนี้ 2 ทุ่ม"], TODAY)
    assert args["field"] == 2


def test_hint_has_resolved_date_and_tool_reminder():
    h = agent.with_hint("จองสนาม 2 พรุ่งนี้ 2 ทุ่ม", today=TODAY)
    assert "2026-12-12" in h and "ต้องเรียก tool" in h


@pytest.mark.parametrize("answer, ok", [
    ("ว่างช่วง 20:00–22:00 ราคา 1,400 บาทครับ", True),
    ("ราคา 1,500 บาทครับ", False),
    ("ว่างครับ", True),
])
def test_grounded(answer, ok):
    src = "ว่าง 20:00–22:00 น. (2 ชม.): สนาม 2 | ราคา 700×2 = 1,400 บาท"
    assert agent.grounded(answer, src) is ok


# ---------------- run(): ประกอบคำตอบ ----------------
def test_tool_output_is_the_reply(monkeypatch):
    use(monkeypatch, FakeAgent([
        tool_call("quote_price", {"start": 17, "end": 19}),
        tool_msg("quote_price", "17:00–19:00 น. (2 ชม.): 500×1 + 700×1 = 1,200 บาท"),
    ]))
    r = agent.run(USER, "17:00-19:00 ราคาเท่าไหร่", TODAY)
    assert r.messages[0]["text"] == "17:00–19:00 น. (2 ชม.): 500×1 + 700×1 = 1,200 บาท"
    assert r.used_tools == ["quote_price"] and r.trace[0]["tool"] == "quote_price"


def test_rules_answer_written_from_retrieved_text(monkeypatch):
    use(monkeypatch, FakeAgent([
        tool_call("search_rules", {"question": "ใส่สตั๊ดเหล็กได้ไหม"}),
        tool_msg("search_rules", "[รองเท้าและการแต่งกาย] ห้ามใส่รองเท้าสตั๊ดปุ่มเหล็ก"),
    ]))
    monkeypatch.setattr(agent.llm_status, "answer_from_rules",
                        lambda q, hits: "ใส่สตั๊ดเหล็กไม่ได้ครับ")
    r = agent.run(USER, "ใส่สตั๊ดเหล็กได้ไหม", TODAY)
    assert r.messages[0]["text"] == "ใส่สตั๊ดเหล็กไม่ได้ครับ"


def test_artifacts_become_messages(monkeypatch):
    img = {"type": "image", "path": "/media/camera/field1.jpg?v=1", "caption": "ภาพ"}
    use(monkeypatch, FakeAgent([
        tool_call("check_camera", {"field": 1}),
        tool_msg("check_camera", "สนาม 1 ตอนนี้ว่าง", artifact=[img]),
    ]))
    assert agent.run(USER, "สนาม 1 มีคนเล่นไหม", TODAY).messages[1] == img


def test_tool_error_falls_back(monkeypatch):
    use(monkeypatch, FakeAgent([
        tool_call("get_availability", {"date": "x"}),
        tool_msg("get_availability", "date ต้องเป็นรูปแบบ YYYY-MM-DD", status="error"),
    ]))
    assert agent.run(USER, "ว่างไหม", TODAY) is None


def test_no_tool_on_venue_question_falls_back(monkeypatch):
    use(monkeypatch, FakeAgent([AIMessage("มีไวไฟฟรีครับ")]))
    assert agent.run(USER, "ห้ามใส่ปุ่มเหล็กใช่ไหม", TODAY) is None   # คำสำคัญเรื่องกฎ


def test_made_up_numbers_without_tool_fall_back(monkeypatch):
    use(monkeypatch, FakeAgent([AIMessage("มีโปรลด 150 บาทครับ")]))   # 150 ไม่มีที่มา
    assert agent.run(USER, "เล่าเรื่องตลกหน่อย", TODAY) is None


def test_echoed_question_falls_back(monkeypatch):
    use(monkeypatch, FakeAgent([AIMessage("ต้องโอนเงินภายในกี่นาที")]))
    assert agent.run(USER, "ต้องโอนเงินภายในกี่นาที", TODAY) is None


def test_sanitize_drops_date_customer_never_said():
    args = agent.sanitize_args("get_availability", {"date": "2026-12-11", "start": 20},
                               ["สองทุ่มว่างไหม"], TODAY)
    assert "date" not in args and args["start"] == 20


def test_small_talk_without_tool_is_fine(monkeypatch):
    use(monkeypatch, FakeAgent([AIMessage("สวัสดีครับ ต้องการจองสนามไหมครับ")]))
    r = agent.run(USER, "อากาศดีนะ", TODAY)
    assert r.messages[0]["text"].startswith("สวัสดี") and r.note


def test_errors_and_llm_down_fall_back(monkeypatch):
    use(monkeypatch, FakeAgent(error=TimeoutError("slow")))
    assert agent.run(USER, "พรุ่งนี้ว่างไหม", TODAY) is None
    monkeypatch.setattr(agent.llm_status, "available", lambda: False)
    assert agent.run(USER, "พรุ่งนี้ว่างไหม", TODAY) is None


def test_no_chat_history_sent_and_user_in_config(monkeypatch):
    fake = use(monkeypatch, FakeAgent([AIMessage("สวัสดีครับ")]))
    agent.run(USER, "สวัสดี", TODAY)
    agent.run(USER, "ขอบคุณ", TODAY)
    state, config = fake.calls[-1]
    assert config["configurable"]["user_key"] == USER
    assert len(state["messages"]) == 1                   # เฉพาะข้อความล่าสุด (กันโมเดลเลียนแบบ)
    assert state["messages"][0].content.startswith("ขอบคุณ")

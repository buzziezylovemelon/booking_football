"""ค้นกฎแบบ embedding + ChromaDB (ข้ามอัตโนมัติถ้าไม่ได้ติดตั้งไลบรารี)"""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("sentence_transformers")
pytest.importorskip("chromadb")

from app import rag  # noqa: E402
from app import rag_vector  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def top(query: str) -> str:
    return rag.search(query, k=3, backend="vector")[0]["title"]


@pytest.mark.parametrize("query, title", [
    ("มีไวไฟไหม", "สิ่งอำนวยความสะดวก"),                  # คำในคำถามไม่ตรงกับเอกสาร (Wi-Fi)
    ("ใส่สตั๊ดปุ่มเหล็กได้ไหม", "รองเท้าและการแต่งกาย"),
    ("ฝนตกหนักทำยังไง", "การยกเลิกและเลื่อนการจอง"),
    ("ดื่มเบียร์ในสนามได้ไหม", "ข้อห้ามในสนาม"),
])
def test_semantic_search(query, title):
    assert top(query) == title


def test_returns_full_section_body_for_llm_context():
    hit = rag.search("มีไวไฟไหม", k=1, backend="vector")[0]
    full = {d["title"]: d["body"] for d in rag._docs()}
    assert hit["body"] == full[hit["title"]]
    assert 0 < hit["score"] <= 1


def test_chunking_sliding_window():
    assert rag_vector.chunk_section("ก ข ค ง", size=2) == ["ก ข", "ข ค", "ค ง"]
    assert rag_vector.chunk_section("ก", size=2) == ["ก"]


def test_falls_back_to_ngram_when_vector_breaks(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model missing")
    monkeypatch.setattr(rag_vector, "search", boom)
    monkeypatch.setattr(rag, "_vector_failed", False)
    monkeypatch.setattr(rag, "RAG_BACKEND", "vector")
    hits = rag.search("ห้ามใส่ปุ่มเหล็กใช่ไหม", k=1)
    assert hits[0]["title"] == "รองเท้าและการแต่งกาย"
    assert rag.active_backend() == "ngram"


def test_vector_beats_ngram_baseline():
    sys.path.insert(0, str(ROOT / "eval"))
    import run_eval
    qs = run_eval.load_jsonl(ROOT / "eval" / "rag_questions.jsonl")
    base = json.loads((ROOT / "eval" / "results" / "baseline_rules.json")
                      .read_text(encoding="utf-8"))["rag"]
    r = run_eval.eval_rag(qs, backend="vector")
    assert r["hit@1"] > base["hit@1"]
    assert r["hit@3"] >= base["hit@3"]

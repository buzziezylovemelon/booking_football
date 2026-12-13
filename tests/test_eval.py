"""ชุดวัดผลต้องถูกรูปแบบ และผลแบบกฎอย่างเดียวต้องไม่ต่ำกว่าตัวเลขฐาน (กันแก้แล้วถอยหลัง)"""
import json
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

import run_eval  # noqa: E402

INTENTS = {"availability", "book", "price", "rules", "camera", "status", "cancel", "greeting",
           "other"}
DATASET = run_eval.load_jsonl(ROOT / "eval" / "dataset.jsonl")
RAG_QS = run_eval.load_jsonl(ROOT / "eval" / "rag_questions.jsonl")


def test_dataset_is_well_formed():
    ids = [i["id"] for i in DATASET]
    assert len(ids) == len(set(ids)) and len(ids) >= 100
    for item in DATASET:
        assert item["intent"] in INTENTS, item["id"]
        assert set(item.get("also", [])) <= INTENTS
        if item.get("date"):
            date.fromisoformat(item["date"])
        for k in ("start", "end"):
            if item.get(k) is not None:
                assert 8 <= item[k] <= 24, item["id"]


def test_rag_questions_point_to_real_sections():
    rules = (ROOT / "knowledge" / "rules.md").read_text(encoding="utf-8")
    titles = {line[3:].strip() for line in rules.splitlines() if line.startswith("## ")}
    for q in RAG_QS:
        assert set(q["accept"]) <= titles, q["id"]


def test_rules_only_not_worse_than_baseline():
    base = json.loads((ROOT / "eval" / "results" / "baseline_rules.json")
                      .read_text(encoding="utf-8"))
    u = run_eval.eval_understanding(DATASET, use_llm=False)
    assert u["intent_acc"] >= base["understanding"]["intent_acc"]
    assert u["exact_acc"] >= base["understanding"]["exact_acc"]


@pytest.mark.parametrize("backend", ["ngram"])
def test_rag_not_worse_than_baseline(backend):
    base = json.loads((ROOT / "eval" / "results" / "baseline_rules.json")
                      .read_text(encoding="utf-8"))
    r = run_eval.eval_rag(RAG_QS, backend=backend)
    assert r["hit@3"] >= base["rag"]["hit@3"]

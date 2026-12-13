"""วัดผลบอต: (1) ตีความข้อความ (เจตนา วัน เวลา สนาม) (2) ค้นกฎสนาม (RAG)

รัน (จากโฟลเดอร์โปรเจกต์):
  .venv\\Scripts\\python eval\\run_eval.py                    กฎอย่างเดียว ไม่ใช้ LLM
  .venv\\Scripts\\python eval\\run_eval.py --llm              กฎ + LLM สำรอง (ต้องเปิด Ollama)
  .venv\\Scripts\\python eval\\run_eval.py --save baseline    บันทึกผลไว้ที่ eval/results/

คำตอบที่ถูกใน dataset เขียนตามความหมายที่คนพูดจริง ไม่ได้เขียนตามสิ่งที่ระบบตอบ
วันอ้างอิงตายตัว: ศุกร์ 11 ธ.ค. 2026 เพื่อให้ผลเหมือนเดิมทุกครั้งที่รัน
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
TODAY = date(2026, 12, 11)
SLOT_INTENTS = {"availability", "book", "price"}
SLOT_KEYS = ["date", "start", "end", "field"]         # ให้คะแนนเสมอสำหรับเจตนาเรื่องจอง
OPTIONAL_KEYS = ["duration", "window"]               # ให้คะแนนเฉพาะข้อที่ระบุไว้


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def expected_keys(item: dict) -> dict:
    keys = {}
    if item["intent"] in SLOT_INTENTS:
        for k in SLOT_KEYS:
            keys[k] = item.get(k)
    for k in SLOT_KEYS + OPTIONAL_KEYS:
        if k in item:
            keys[k] = item[k]
    return keys


def eval_understanding(items: list[dict], use_llm: bool) -> dict:
    from app.chat import understand

    rows = []
    for item in items:
        t0 = time.perf_counter()
        pred = understand(item["text"], TODAY, use_llm=use_llm)
        ms = (time.perf_counter() - t0) * 1000
        exp = expected_keys(item)
        slots = {k: pred.get(k) == v for k, v in exp.items()}
        also = item.get("also", [])
        also_ok = all(a in pred["intents"] for a in also) if also else None
        intent_ok = pred["intent"] == item["intent"]
        rows.append({
            "id": item["id"], "text": item["text"], "tags": item.get("tags", []),
            "expected": {"intent": item["intent"], "also": also, **exp},
            "predicted": pred, "intent_ok": intent_ok, "also_ok": also_ok, "slots": slots,
            "exact": intent_ok and all(slots.values()) and also_ok is not False,
            "ms": round(ms, 1),
        })

    n = len(rows)
    slot_tot, slot_ok = Counter(), Counter()
    for r in rows:
        for k, ok in r["slots"].items():
            slot_tot[k] += 1
            slot_ok[k] += ok
    by_tag = defaultdict(lambda: [0, 0])
    for r in rows:
        for t in r["tags"]:
            by_tag[t][0] += r["exact"]
            by_tag[t][1] += 1
    by_intent = defaultdict(lambda: [0, 0])
    confusion = Counter()
    for r in rows:
        e = r["expected"]["intent"]
        by_intent[e][0] += r["intent_ok"]
        by_intent[e][1] += 1
        if not r["intent_ok"]:
            confusion[f'{e} -> {r["predicted"]["intent"]}'] += 1
    multi = [r for r in rows if r["also_ok"] is not None]
    lat = sorted(r["ms"] for r in rows)
    return {
        "n": n,
        "intent_acc": sum(r["intent_ok"] for r in rows) / n,
        "exact_acc": sum(r["exact"] for r in rows) / n,
        "slot_acc": {k: slot_ok[k] / slot_tot[k] for k in slot_tot},
        "slot_n": dict(slot_tot),
        "multi_intent_acc": (sum(r["also_ok"] for r in multi) / len(multi)) if multi else None,
        "by_tag": {t: {"acc": v[0] / v[1], "n": v[1]} for t, v in sorted(by_tag.items())},
        "by_intent": {t: {"acc": v[0] / v[1], "n": v[1]} for t, v in sorted(by_intent.items())},
        "confusion": dict(confusion.most_common()),
        "source": dict(Counter(r["predicted"]["source"] for r in rows)),
        "latency_ms": {"median": lat[n // 2], "p95": lat[int(n * 0.95) - 1], "max": lat[-1]},
        "rows": rows,
    }


def eval_rag(questions: list[dict], backend: str = "ngram") -> dict:
    from app import rag

    rag.search(questions[0]["text"], k=3, backend=backend)   # โหลดโมเดลก่อน ไม่นับเวลา
    rows = []
    for q in questions:
        t0 = time.perf_counter()
        hits = [h["title"] for h in rag.search(q["text"], k=3, backend=backend)]
        ms = (time.perf_counter() - t0) * 1000
        rank = next((i + 1 for i, h in enumerate(hits) if h in q["accept"]), None)
        rows.append({"id": q["id"], "text": q["text"], "accept": q["accept"], "top3": hits,
                     "rank": rank, "ms": round(ms, 1)})
    n = len(rows)
    return {
        "n": n,
        "hit@1": sum(r["rank"] == 1 for r in rows) / n,
        "hit@3": sum(r["rank"] is not None for r in rows) / n,
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        "latency_ms_median": sorted(r["ms"] for r in rows)[n // 2],
        "backend": backend,
        "rows": rows,
    }


def pct(x) -> str:
    return "-" if x is None else f"{x * 100:.1f}%"


def report_md(name: str, meta: dict, u: dict, rags: dict) -> str:
    lines = [f"# ผลวัด: {name}", "",
             f"- เวลา: {meta['time']} · commit: `{meta['commit']}` · โหมด: {meta['mode']}", "",
             "## 1. ตีความข้อความ", "",
             "| ตัวชี้วัด | ค่า |", "|---|---|",
             f"| จำนวนประโยค | {u['n']} |",
             f"| เจตนาถูก | {pct(u['intent_acc'])} |",
             f"| ถูกทุกช่อง (exact) | {pct(u['exact_acc'])} |",
             f"| ถามหลายเรื่องในประโยคเดียว | {pct(u['multi_intent_acc'])} |"]
    for k, v in u["slot_acc"].items():
        lines.append(f"| {k} ถูก (n={u['slot_n'][k]}) | {pct(v)} |")
    lines += [f"| เวลาต่อประโยค (median / p95) | {u['latency_ms']['median']:.0f} / "
              f"{u['latency_ms']['p95']:.0f} ms |", "",
              "### แยกตามประเภทประโยค (exact)", "", "| ประเภท | n | ถูก |", "|---|---|---|"]
    for t, v in sorted(u["by_tag"].items(), key=lambda x: x[1]["acc"]):
        lines.append(f"| {t} | {v['n']} | {pct(v['acc'])} |")
    lines += ["", "### เจตนาที่ตีความผิด", ""]
    lines += [f"- {k}: {v}" for k, v in u["confusion"].items()] or ["- ไม่มี"]
    lines += ["", "### ประโยคที่ผิด", "", "| id | ประโยค | ผิดตรงไหน |", "|---|---|---|"]
    for row in u["rows"]:
        if row["exact"]:
            continue
        wrong = []
        if not row["intent_ok"]:
            wrong.append(f"เจตนา {row['predicted']['intent']} (ควรเป็น {row['expected']['intent']})")
        if row["also_ok"] is False:
            wrong.append(f"ไม่เห็นเรื่อง {row['expected']['also']}")
        for k, ok in row["slots"].items():
            if not ok:
                wrong.append(f"{k}={row['predicted'].get(k)} (ควรเป็น {row['expected'][k]})")
        lines.append(f"| {row['id']} | {row['text']} | {'; '.join(wrong)} |")
    names = list(rags)
    lines += ["", "## 2. ค้นกฎสนาม (RAG)", "",
              "| ตัวชี้วัด | " + " | ".join(names) + " |", "|---|" + "---|" * len(names),
              "| จำนวนคำถาม | " + " | ".join(str(rags[k]["n"]) for k in names) + " |",
              "| hit@1 | " + " | ".join(pct(rags[k]["hit@1"]) for k in names) + " |",
              "| hit@3 | " + " | ".join(pct(rags[k]["hit@3"]) for k in names) + " |",
              "| MRR | " + " | ".join(f"{rags[k]['mrr']:.3f}" for k in names) + " |",
              "| เวลาค้น (median) | " + " | ".join(f"{rags[k]['latency_ms_median']:.1f} ms"
                                                    for k in names) + " |"]
    for k in names:
        lines += ["", f"### {k}: คำถามที่อันดับ 1 ไม่ตรง", "",
                  "| id | คำถาม | ควรได้ | ได้ (top 3) |", "|---|---|---|---|"]
        for row in rags[k]["rows"]:
            if row["rank"] != 1:
                lines.append(f"| {row['id']} | {row['text']} | {' / '.join(row['accept'])} | "
                             f"{' / '.join(row['top3']) or '-'} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="ใช้ LLM สำรองเมื่อกฎตีความไม่ออก")
    ap.add_argument("--save", metavar="NAME", help="บันทึกผลที่ eval/results/NAME.json และ .md")
    ap.add_argument("--rag", default="ngram,vector",
                    help="แบบการค้นกฎที่จะวัด คั่นด้วยจุลภาค (ngram, vector)")
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    os.environ["USE_LLM"] = "1" if args.llm else "0"
    os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="booking_eval_"))
    sys.path.insert(0, str(ROOT))

    from app import llm
    from app.config import OLLAMA_MODEL

    if args.llm and not llm.available():
        sys.exit(f"เปิด Ollama และโหลดโมเดล {OLLAMA_MODEL} ก่อน (หรือรันโดยไม่ใส่ --llm)")
    if args.llm:
        print(f"กำลังโหลดโมเดล {OLLAMA_MODEL} ...")
        llm.warmup()

    u = eval_understanding(load_jsonl(EVAL_DIR / "dataset.jsonl"), use_llm=args.llm)
    qs = load_jsonl(EVAL_DIR / "rag_questions.jsonl")
    rags = {b: eval_rag(qs, backend=b) for b in args.rag.split(",") if b}
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip() or "-"
    except OSError:
        commit = "-"
    meta = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "commit": commit,
            "mode": f"rules + LLM ({OLLAMA_MODEL})" if args.llm else "rules only",
            "today": TODAY.isoformat()}

    name = args.save or "latest"
    md = report_md(name, meta, u, rags)
    print(md)
    if args.save:
        out = EVAL_DIR / "results"
        out.mkdir(exist_ok=True)
        (out / f"{name}.json").write_text(
            json.dumps({"meta": meta, "understanding": u, "rag": rags}, ensure_ascii=False,
                       indent=1),
            encoding="utf-8")
        (out / f"{name}.md").write_text(md, encoding="utf-8")
        print(f"บันทึกแล้ว: eval/results/{name}.json และ .md")


if __name__ == "__main__":
    main()

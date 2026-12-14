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


# ---------------- Agent (ขั้น 4) ----------------
TOOL_INTENT = {"get_availability": "availability", "prepare_booking": "book",
               "quote_price": "price", "search_rules": "rules", "check_camera": "camera",
               "check_booking_status": "status", None: "none"}
# เจตนา -> กลุ่มคำตอบที่ยอมรับ (ใช้เกณฑ์เดียวกันกับทั้ง baseline และ Agent เพื่อให้เทียบกันได้)
ACCEPT = {"availability": {"availability"}, "book": {"book", "availability"},
          "price": {"price", "availability"}, "rules": {"rules"}, "camera": {"camera"},
          "status": {"status"}, "cancel": {"none"}, "greeting": {"none"}, "other": {"none"}}
GROUP = {"cancel": "none", "greeting": "none", "other": "none"}


def _time_range(args: dict):
    """ช่วงเวลาที่ถาม: (start, end) หรือ None = ทั้งวัน (ถือว่า 8-24 กับไม่ระบุเป็นอันเดียวกัน)"""
    st, en = args.get("start"), args.get("end")
    if st is None and args.get("window"):
        st, en = args["window"]
    if st in (None, 8) and en in (None, 24):
        return None
    return (st, en)


def score_route(item: dict, group: str, args: dict) -> dict:
    """ให้คะแนนแบบเดียวกันทั้ง baseline และ Agent: เลือกทางถูกไหม + วัน/ช่วงเวลา/สนามถูกไหม"""
    accept = set(ACCEPT[item["intent"]])
    if item["intent"] == "book" and item.get("date") is None:
        accept.add("none")                       # ข้อมูลไม่ครบ การถามกลับก็ถูก
    if item["intent"] == "price":
        accept.add("rules")                      # เอกสารกฎมีหัวข้อราคาด้วย
    slots = {}
    if item["intent"] in SLOT_INTENTS and group != "none":
        slots["date"] = args.get("date") == item.get("date")
        if item.get("start") is not None:
            exp = (item["start"], item.get("end"))
        elif item.get("window"):
            exp = tuple(item["window"])
        else:
            exp = None
        got = _time_range(args)
        if exp is None:
            slots["time"] = got is None
        else:
            slots["time"] = got is not None and got[0] == exp[0] and (
                exp[1] is None or got[1] == exp[1])
        slots["field"] = args.get("field") == item.get("field")
    ok = group in accept
    return {"route_ok": ok, "slots": slots, "exact": ok and all(slots.values())}


def summarize_routes(rows: list[dict]) -> dict:
    n = len(rows)
    slot_tot, slot_ok = Counter(), Counter()
    for r in rows:
        for k, v in r["slots"].items():
            slot_tot[k] += 1
            slot_ok[k] += v
    lat = sorted(r.get("ms", 0) for r in rows)
    return {"n": n, "route_acc": sum(r["route_ok"] for r in rows) / n,
            "exact_acc": sum(r["exact"] for r in rows) / n,
            "slot_acc": {k: slot_ok[k] / slot_tot[k] for k in slot_tot},
            "latency_ms": {"median": lat[n // 2], "p95": lat[int(n * 0.95) - 1]}}


TOOL_INTENTS = {"availability", "book", "price", "rules", "camera", "status"}


def eval_agent_routes(items: list[dict]) -> dict:
    from app.agent import agent
    from app.chat import understand

    rows, hybrid = [], []
    for item in items:
        t0 = time.perf_counter()
        try:
            calls = agent.plan(item["text"], TODAY)
        except Exception as exc:  # noqa: BLE001
            calls, err = [], str(exc)
        else:
            err = ""
        ms = (time.perf_counter() - t0) * 1000
        first = calls[0] if calls else {"name": None, "args": {}}
        group = TOOL_INTENT.get(first["name"], "unknown")
        sc = score_route(item, group, first["args"])
        rows.append({"id": item["id"], "text": item["text"], "expected": item["intent"],
                     "calls": calls, "group": group, "error": err, "ms": round(ms), **sc})
        # ระบบจริง (ขั้น 5): คำสั่งชัด ๆ ให้บอตกฎทำ, Agent ไม่เรียก tool ในเรื่องสนาม -> บอตกฎตอบ
        kw = understand(item["text"], TODAY, use_llm=False)
        if kw["intent"] in ("cancel", "greeting") or (not calls and kw["intent"] in TOOL_INTENTS):
            hrow = score_route(item, GROUP.get(kw["intent"], kw["intent"]), kw)
            hrow["by"] = "rules"
        else:
            hrow = {**sc, "by": "agent"}
        hybrid.append({"id": item["id"], "ms": round(ms), **hrow})
    return {**summarize_routes(rows), "rows": rows,
            "hybrid": {**summarize_routes(hybrid),
                       "by_rules": sum(h["by"] == "rules" for h in hybrid)}}


def baseline_routes(path: Path, items: list[dict]) -> dict:
    """คิดคะแนนแบบเดียวกันจากผล baseline ที่บันทึกไว้ (ไม่ต้องรันใหม่)"""
    by_id = {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))
             ["understanding"]["rows"]}
    rows = []
    for item in items:
        p = by_id[item["id"]]["predicted"]
        group = GROUP.get(p["intent"], p["intent"])
        rows.append({"id": item["id"], **score_route(item, group, p)})
    return summarize_routes(rows)


def eval_answers(questions: list[dict]) -> dict:
    """คำตอบเรื่องกฎ: มีข้อเท็จจริงที่ต้องมี และไม่ปัดไปให้ "ติดต่อแอดมิน" ทั้งที่เอกสารมีคำตอบ"""
    from app import chat
    from app.agent import agent

    refusal = ("สอบถามแอดมิน", "ติดต่อแอดมิน")
    out = {}
    for name in ("rules_bot", "agent"):
        rows = []
        for q in questions:
            t0 = time.perf_counter()
            if name == "agent":
                agent.reset("eval:answers")
                r = agent.run("eval:answers", q["text"], TODAY)
                text = r.messages[0]["text"] if r else "(fallback)"
            else:
                text = chat._rules(q["text"])[0]["text"]
            ms = (time.perf_counter() - t0) * 1000
            has = any(k.lower() in text.lower() for k in q["must_any"])
            refused = any(k in text for k in refusal)
            rows.append({"id": q["id"], "text": q["text"], "answer": text, "ok": has and not refused,
                         "refused": refused, "ms": round(ms)})
        n = len(rows)
        out[name] = {"n": n, "acc": sum(r["ok"] for r in rows) / n,
                     "refusals": sum(r["refused"] for r in rows),
                     "latency_ms_median": sorted(r["ms"] for r in rows)[n // 2], "rows": rows}
    return out


def agent_md(routes: dict, base: dict, answers: dict | None) -> str:
    lines = ["", "## 3. Agent (LangChain + qwen2.5:3b)", "",
             "เกณฑ์เดียวกันทุกระบบ: เลือกทางถูก (tool / ถามกลับ) และวัน เวลา สนามถูก", "",
             "| ตัวชี้วัด | " + " | ".join(base) + " | Agent | ระบบจริง (Agent+กฎ) |",
             "|---|" + "---|" * (len(base) + 2)]
    allr = {**base, "Agent": routes, "ระบบจริง (Agent+กฎ)": routes["hybrid"]}
    lines.append("| เลือกทางถูก | " + " | ".join(pct(v["route_acc"]) for v in allr.values()) + " |")
    lines.append("| ถูกทุกช่อง | " + " | ".join(pct(v["exact_acc"]) for v in allr.values()) + " |")
    for k in ("date", "time", "field"):
        lines.append(f"| {k} | " + " | ".join(pct(v["slot_acc"].get(k)) for v in allr.values())
                     + " |")
    lines.append(f"| เวลาเลือก tool (median / p95) | " + " | ".join("-" for _ in base)
                 + f" | {routes['latency_ms']['median']} / {routes['latency_ms']['p95']} ms | - |")
    lines.append(f"| ข้อที่บอตกฎรับช่วงต่อ | " + " | ".join("-" for _ in base)
                 + f" | - | {routes['hybrid']['by_rules']} |")
    lines += ["", "### Agent ผิดตรงไหน", "", "| id | ประโยค | ควรเป็น | Agent เรียก |",
              "|---|---|---|---|"]
    for r in routes["rows"]:
        if not r["exact"]:
            calls = "; ".join(f"{c['name']}({c['args']})" for c in r["calls"]) or "ไม่เรียก tool"
            wrong = [k for k, v in r["slots"].items() if not v]
            if r["route_ok"] and wrong:
                calls += f" (ผิด: {', '.join(wrong)})"
            lines.append(f"| {r['id']} | {r['text']} | {r['expected']} | {calls} |")
    if answers:
        lines += ["", "## 4. คำตอบเรื่องกฎสนาม (ถูกข้อเท็จจริง และไม่ปัดให้ติดต่อแอดมิน)", "",
                  "| ระบบ | ถูก | ปัดให้ติดต่อแอดมิน | เวลา (median) |", "|---|---|---|---|"]
        for k, v in answers.items():
            lines.append(f"| {k} | {pct(v['acc'])} | {v['refusals']} | "
                         f"{v['latency_ms_median']} ms |")
        for k, v in answers.items():
            bad = [r for r in v["rows"] if not r["ok"]]
            if bad:
                lines += ["", f"### {k}: ข้อที่ผิด", ""]
                lines += [f"- {r['id']} {r['text']} -> {r['answer'][:120]}".replace("\n", " ")
                          for r in bad]
    return "\n".join(lines) + "\n"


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
    ap.add_argument("--agent", action="store_true",
                    help="วัด Agent: เลือก tool บน dataset + คำตอบเรื่องกฎ (ต้องเปิด Ollama)")
    ap.add_argument("--set", default="", help="โฟลเดอร์ย่อยของ eval/ ที่เก็บชุดทดสอบอื่น เช่น heldout")
    ap.add_argument("--rag", default="ngram,vector",
                    help="แบบการค้นกฎที่จะวัด คั่นด้วยจุลภาค (ngram, vector)")
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    os.environ["USE_LLM"] = "1" if (args.llm or args.agent) else "0"
    os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="booking_eval_"))
    sys.path.insert(0, str(ROOT))

    from app import llm
    from app.config import OLLAMA_MODEL

    need_llm = args.llm or args.agent
    if need_llm and not llm.available():
        sys.exit(f"เปิด Ollama และโหลดโมเดล {OLLAMA_MODEL} ก่อน (หรือรันโดยไม่ใส่ --llm)")
    if need_llm:
        print(f"กำลังโหลดโมเดล {OLLAMA_MODEL} ...")
        llm.warmup()
    if args.agent:
        from app.db import init_db
        init_db(seed=False)

    data_dir = EVAL_DIR / args.set if args.set else EVAL_DIR
    items = load_jsonl(data_dir / "dataset.jsonl")
    u = eval_understanding(items, use_llm=args.llm)
    qs = load_jsonl(data_dir / "rag_questions.jsonl")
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
    extra = {}
    if args.agent:
        print("วัด Agent (ประโยคละ 1 ครั้งเรียก LLM) ...")
        routes = eval_agent_routes(items)
        base = {}
        cur_rows = []
        for item, row in zip(items, u["rows"]):
            p = row["predicted"]
            cur_rows.append({"id": item["id"], **score_route(item, GROUP.get(p["intent"],
                                                                             p["intent"]), p)})
        if args.set:     # ชุดใหม่ไม่มีผลเก่าให้เทียบ -> รันกฎ+LLM สดบนชุดนี้
            llm_u = eval_understanding(items, use_llm=True)
            base["กฎ+LLM"] = summarize_routes([
                {"id": r["id"], **score_route(it, GROUP.get(r["predicted"]["intent"],
                                                            r["predicted"]["intent"]),
                                              r["predicted"])}
                for it, r in zip(items, llm_u["rows"])])
        for label, fname in (() if args.set else (("กฎ (ขั้น 1)", "baseline_rules.json"),
                             ("กฎ+LLM (ขั้น 1)", "baseline_llm.json"))):
            f = EVAL_DIR / "results" / fname
            if f.exists():
                base[label] = baseline_routes(f, items)
        base["กฎ (ตอนนี้)"] = summarize_routes(cur_rows)
        answers = eval_answers(load_jsonl(data_dir / "answer_questions.jsonl"))
        md += agent_md(routes, base, answers)
        meta["mode"] += f" + agent ({OLLAMA_MODEL})"
        extra = {"agent_routes": routes, "baseline_routes": base, "answers": answers}
    print(md)
    if args.save:
        out = EVAL_DIR / "results"
        out.mkdir(exist_ok=True)
        (out / f"{name}.json").write_text(
            json.dumps({"meta": meta, "understanding": u, "rag": rags, **extra},
                       ensure_ascii=False, indent=1),
            encoding="utf-8")
        (out / f"{name}.md").write_text(md, encoding="utf-8")
        print(f"บันทึกแล้ว: eval/results/{name}.json และ .md")


if __name__ == "__main__":
    main()

"""ทดลองคุยกับบอตผ่าน terminal (ใช้สมองเดียวกับที่จะต่อ LINE)

รัน:  .venv\\Scripts\\python chat_cli.py            (ใส่ --debug เพื่อดูว่า Agent เรียก tool อะไร)
คำสั่งพิเศษ: /reset = เริ่มคุยใหม่, /user ชื่อ = สลับเป็นลูกค้าอีกคน, /quit = ออก
"""
import logging
import sys

from app import chat, llm, rag
from app.config import AGENT_MODE, CAMERA_DIR, OLLAMA_MODEL, PUBLIC_BASE_URL
from app.db import init_db


def show(msgs):
    for m in msgs:
        if m["type"] == "text":
            print("\nบอต: " + m["text"].replace("\n", "\n   "))
        elif m["type"] == "link":
            print(f"\nลิงก์: {m['text']}\n   {PUBLIC_BASE_URL}{m['path']}")
        elif m["type"] == "image":
            fname = m["path"].split("/")[-1].split("?")[0]
            print(f"\nรูป: {m['caption']}\n   ไฟล์ภาพ: {CAMERA_DIR / fname}")


def main():
    debug = "--debug" in sys.argv
    for stream in (sys.stdout, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    logging.basicConfig(level=logging.WARNING)
    init_db()
    print("กำลังโหลดโมเดลค้นกฎสนาม ...")
    rag.warmup()
    user = "cli:tester"
    if llm.available():
        print(f"กำลังโหลดโมเดล {OLLAMA_MODEL} ... (ครั้งแรกอาจใช้เวลาสักครู่)")
        llm.warmup()
        ai = f"เปิด ({OLLAMA_MODEL}, Agent {'เปิด' if AGENT_MODE else 'ปิด'})"
    else:
        ai = "ปิด/ไม่พบ Ollama — ใช้กฎอย่างเดียว"
    print("=" * 60)
    print(" Demo Arena — ทดลองแชตจองสนาม (terminal)")
    print(f" AI: {ai}")
    print(f" ค้นกฎสนาม: {rag.active_backend()}")
    print(" /reset เริ่มใหม่ | /user ชื่อ สลับลูกค้า | /quit ออก")
    print("=" * 60)
    show([{"type": "text", "text": chat.HELP_TEXT}])
    while True:
        try:
            msg = input(f"\nคุณ [{user}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not msg:
            continue
        if msg in ("/quit", "/exit", "/q"):
            break
        if msg == "/reset":
            chat.reset_session(user)
            print("   (เริ่มบทสนทนาใหม่)")
            continue
        if msg.startswith("/user"):
            user = "cli:" + (msg[5:].strip() or "tester")
            print(f"   (ตอนนี้คุยในนาม {user})")
            continue
        show(chat.handle(user, msg, channel="chat"))
        if debug:
            r = chat.last_route(user)
            print(f"   [{'AI Agent' if r.get('route') == 'agent' else 'บอตกฎ'} · {r.get('ms')} ms"
                  + (f" · {r['note']}" if r.get("note") else "") + "]")
            for t in r.get("trace", []):
                print(f"   [เรียก {t['tool']}({t['args']})]")


if __name__ == "__main__":
    main()

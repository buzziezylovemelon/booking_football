"""ส่งข้อความแจ้งเตือนกลับหาลูกค้า

ตอนนี้: เก็บลงตาราง notifications ให้หน้าแชตบนเว็บดึงไปแสดง
อนาคต (LINE): ถ้า chat_user ขึ้นต้นด้วย "line:" ให้เรียก LINE Push API ตรงนี้
"""
import logging

from . import booking as B
from .db import get_conn

log = logging.getLogger("notify")


def send(user_key: str | None, message: str) -> None:
    if not user_key:
        return
    if user_key.startswith("line:"):
        log.info("LINE push (ยังไม่ได้เชื่อม) -> %s: %s", user_key, message)
        return
    with get_conn() as conn:
        conn.execute("INSERT INTO notifications(user_key, text, created_at) VALUES (?, ?, ?)",
                     (user_key, message, B.iso(B.now())))


def pull(user_key: str) -> list[str]:
    with get_conn() as conn:
        rows = conn.execute("SELECT id, text FROM notifications WHERE user_key = ? AND delivered = 0 "
                            "ORDER BY id", (user_key,)).fetchall()
        if rows:
            conn.execute(f"UPDATE notifications SET delivered = 1 WHERE id IN "
                         f"({','.join('?' * len(rows))})", [r["id"] for r in rows])
    return [r["text"] for r in rows]


def slip_received(b: dict) -> None:
    send(b["chat_user"], f"ได้รับสลิปของ {b['id']} แล้ว ผ่านการตรวจเบื้องต้น \n"
                         f"กำลังรอแอดมินตรวจสอบและยืนยันการจอง จะแจ้งให้ทราบทันทีครับ")


def confirmed(b: dict) -> None:
    send(b["chat_user"], ticket_text(b))


def rejected(b: dict) -> None:
    note = f"\nเหตุผล: {b['admin_note']}" if b.get("admin_note") else ""
    send(b["chat_user"], f"การจอง {b['id']} ไม่ได้รับการยืนยัน{note}\n"
                         f"หากมีข้อสงสัย ติดต่อแอดมิน 081-234-5678 ครับ")


def ticket_text(b: dict) -> str:
    return (
        "ยืนยันการจองสนามสำเร็จ!\n"
        f"รหัสการจอง: {b['id']}\n"
        f"ผู้จอง: คุณ{b['customer_name']}\n"
        f"สนาม: {b['field_name']} ({b['field_kind']})\n"
        f"วันที่: {b['date_th']}\n"
        f"เวลา: {b['slot']}\n"
        f"ยอดชำระ: {B.money(b['amount'])} บาท (ชำระเรียบร้อย)\n"
        "หมายเหตุ: กรุณามาก่อนเวลา 10–15 นาที และใส่รองเท้าปุ่มยาง AG/TF เท่านั้น"
    )

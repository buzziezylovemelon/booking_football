"""FastAPI: เว็บลูกค้า + เว็บแอดมิน + API แชต

รัน:  .venv\\Scripts\\python -m uvicorn app.main:app --reload
"""
import re
import threading
from contextlib import asynccontextmanager
from datetime import date, timedelta

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from . import booking as B
from . import camera, chat, llm, notify, rag
from . import slip as S
from .config import (BASE_DIR, CAMERA_DIR, CLOSE_HOUR, DAY_RATE, FIELDS, NIGHT_RATE, HOLD_MINUTES, MAX_DAYS_AHEAD,
                     MAX_HOURS, OLLAMA_MODEL, OPEN_HOUR, PROMPTPAY_ID, RECEIVER_ACCOUNT,
                     RECEIVER_NAME, SLIP_DIR, VENUE_NAME)
from .db import init_db

@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    threading.Thread(target=llm.warmup, daemon=True).start()
    threading.Thread(target=rag.warmup, daemon=True).start()   # โหลดโมเดล embedding ล่วงหน้า
    yield


app = FastAPI(title="Demo Arena — Smart Pitch Booking", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
app.mount("/media/camera", StaticFiles(directory=CAMERA_DIR), name="camera")
templates = Jinja2Templates(directory=BASE_DIR / "templates")
templates.env.globals.update(venue=VENUE_NAME, money=B.money, hhmm=B.hhmm, STATUS_TH=B.STATUS_TH)

MAX_UPLOAD = 6 * 1024 * 1024




def _get_booking_or_404(bid: str) -> dict:
    b = B.get_booking(bid)
    if not b:
        raise HTTPException(404, "ไม่พบรายการจอง")
    return b


def _parse_date(s: str | None) -> date:
    if not s:
        return B.today()
    try:
        return date.fromisoformat(s)
    except ValueError:
        raise HTTPException(400, "รูปแบบวันที่ไม่ถูกต้อง")


# =========================== เว็บลูกค้า ===========================
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    t = B.today()
    days = []
    for i in range(14):
        d = t + timedelta(days=i)
        if B.first_bookable_hour(d) is None:
            continue
        days.append({"iso": d.isoformat(), "dow": B.TH_DAYS_SHORT[d.weekday()], "day": d.day,
                     "mon": B.TH_MONTHS[d.month - 1],
                     "label": "วันนี้" if i == 0 else ("พรุ่งนี้" if i == 1 else B.TH_DAYS_SHORT[d.weekday()])})
    return templates.TemplateResponse(request, "index.html", {
        "tab": "home", "days": days, "max_hours": MAX_HOURS, "hold_minutes": HOLD_MINUTES,
        "day_rate": DAY_RATE, "night_rate": NIGHT_RATE})


@app.get("/my", response_class=HTMLResponse)
def my_page(request: Request):
    return templates.TemplateResponse(request, "my.html", {"tab": "my"})


@app.get("/info", response_class=HTMLResponse)
def info_page(request: Request):
    return templates.TemplateResponse(request, "info.html", {
        "tab": "info", "sections": rag.all_sections(), "day_rate": DAY_RATE,
        "night_rate": NIGHT_RATE})


@app.get("/api/my-bookings")
def api_my_bookings(user: str):
    keep = ("id", "field_name", "date", "date_th", "date_short", "start_hour", "end_hour", "slot",
            "slot_short", "amount", "status", "status_th", "customer_name", "created_at")
    items = B.list_bookings(chat_user=_web_user(user), limit=50)
    return {"items": [{k: b[k] for k in keep} for b in items]}


@app.get("/api/availability")
def api_availability(date: str | None = None):  # noqa: A002 (ชื่อ query param)
    d = _parse_date(date)
    grid = B.day_grid(d)
    return {
        "date": d.isoformat(), "date_th": B.th_date(d),
        "hours": list(range(OPEN_HOUR, CLOSE_HOUR)),
        "rates": {h: B.hour_rate(h) for h in range(OPEN_HOUR, CLOSE_HOUR)},
        "fields": [{"id": fid, "name": name, "kind": kind, "slots": grid[fid]}
                   for fid, name, kind in FIELDS],
    }


class BookingIn(BaseModel):
    field_id: int
    date: str
    start: int
    end: int
    name: str
    phone: str | None = None
    user: str | None = None


@app.post("/api/bookings")
def api_create_booking(body: BookingIn):
    phone = re.sub(r"\D", "", body.phone or "") or None
    try:
        b = B.create_booking(body.field_id, _parse_date(body.date), body.start, body.end,
                             body.name, phone, channel="web",
                             chat_user=_web_user(body.user) if body.user else None)
    except B.BookingError as e:
        return JSONResponse({"error": str(e)}, status_code=409)
    return {"id": b["id"], "pay_url": f"/pay/{b['id']}"}


@app.get("/api/bookings/{bid}")
def api_booking(bid: str):
    b = _get_booking_or_404(bid)
    return {"id": b["id"], "status": b["status"], "status_th": b["status_th"],
            "expires_at": b["expires_at"]}


@app.get("/pay/{bid}", response_class=HTMLResponse)
def pay_page(request: Request, bid: str):
    b = _get_booking_or_404(bid)
    checks = S.checks_for(bid)
    return templates.TemplateResponse(request, "pay.html", {
        "b": b, "last_check": checks[0] if checks else None, "attempts": len(checks),
        "kinds": S.TEST_SLIP_KINDS, "hold_minutes": HOLD_MINUTES,
        "receiver_name": RECEIVER_NAME, "receiver_account": RECEIVER_ACCOUNT,
        "promptpay_id": PROMPTPAY_ID})


@app.get("/pay/{bid}/promptpay.png")
def promptpay_png(bid: str):
    b = _get_booking_or_404(bid)
    return Response(S.promptpay_png(b["amount"]), media_type="image/png")


@app.get("/pay/{bid}/test-slip/{kind}")
def test_slip(bid: str, kind: str):
    b = _get_booking_or_404(bid)
    if kind not in S.TEST_SLIP_KINDS:
        raise HTTPException(404)
    return Response(S.make_test_slip(b, kind), media_type="image/png",
                    headers={"Content-Disposition": f'attachment; filename="slip_{kind}_{bid}.png"'})


@app.post("/pay/{bid}/slip")
async def upload_slip(bid: str, file: UploadFile = File(...)):
    b = _get_booking_or_404(bid)
    if b["status"] != B.PENDING_PAYMENT:
        return RedirectResponse(f"/pay/{bid}", status_code=303)
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "ไฟล์ใหญ่เกิน 6MB")
    ext = (file.filename or "slip.png").rsplit(".", 1)[-1].lower()
    ext = ext if ext in ("png", "jpg", "jpeg", "webp") else "png"
    result = S.process_slip_upload(b, data, ext)
    if result["ok"]:
        notify.slip_received(B.get_booking(bid))
    return RedirectResponse(f"/pay/{bid}#result", status_code=303)


# --------------------------- แชตบนเว็บ ---------------------------
@app.get("/chat", response_class=HTMLResponse)
def chat_page(request: Request):
    return templates.TemplateResponse(request, "chat.html", {
        "tab": "chat", "help": chat.HELP_TEXT, "ai_on": llm.available(), "model": OLLAMA_MODEL,
        "q": request.query_params.get("q", "")[:300]})


class ChatIn(BaseModel):
    user: str
    message: str


def _web_user(u: str) -> str:
    u = re.sub(r"[^A-Za-z0-9-]", "", u)[:40] or "anon"
    return f"web:{u}"


@app.post("/api/chat")
def api_chat(body: ChatIn):
    user = _web_user(body.user)
    msgs = chat.handle(user, body.message[:500], channel="chat")
    meta = chat.last_route(user)
    return {"messages": msgs,
            "meta": {"route": meta.get("route"), "tools": meta.get("tools", []),
                     "ms": meta.get("ms"), "note": meta.get("note", "")}}


@app.get("/api/chat/inbox")
def api_inbox(user: str):
    return {"messages": [{"type": "text", "text": t} for t in notify.pull(_web_user(user))]}


@app.post("/api/chat/reset")
def api_chat_reset(body: ChatIn):
    chat.reset_session(_web_user(body.user))
    return {"ok": True}


# =========================== เว็บแอดมิน ===========================
# Demo: ยังไม่มีระบบ login — ก่อนใช้งานจริงต้องเพิ่มการยืนยันตัวตนแอดมิน

@app.get("/admin", response_class=HTMLResponse)
def admin_home(request: Request, date: str | None = None):
    d = _parse_date(date)
    return templates.TemplateResponse(request, "admin/dashboard.html", {
        "stats": B.stats(),
        "queue": list(reversed(B.list_bookings(status=B.SLIP_VERIFIED))),
        "pending": B.list_bookings(status=B.PENDING_PAYMENT, limit=20),
        "alerts": S.recent_failed_checks(10),
        "d": d, "d_th": B.th_date(d), "grid": B.day_grid(d),
        "day_bookings": B.bookings_on(d),
        "prev_d": (d - timedelta(days=1)).isoformat(), "next_d": (d + timedelta(days=1)).isoformat(),
        "fields": FIELDS, "hours": list(range(OPEN_HOUR, CLOSE_HOUR)), "nav": "dash"})


@app.get("/admin/bookings", response_class=HTMLResponse)
def admin_bookings(request: Request, status: str | None = None):
    status = status if status in B.STATUS_TH else None
    return templates.TemplateResponse(request, "admin/bookings.html", {
        "items": B.list_bookings(status=status), "status": status, "nav": "list"})


@app.get("/admin/bookings/{bid}", response_class=HTMLResponse)
def admin_booking(request: Request, bid: str, msg: str | None = None):
    b = _get_booking_or_404(bid)
    return templates.TemplateResponse(request, "admin/booking.html", {
        "b": b, "checks": S.checks_for(bid), "msg": msg, "nav": "list"})


@app.post("/admin/bookings/{bid}/approve")
def admin_approve(bid: str):
    try:
        b = B.change_status(bid, B.CONFIRMED, (B.SLIP_VERIFIED,))
    except B.BookingError as e:
        return RedirectResponse(f"/admin/bookings/{bid}?msg={e}", status_code=303)
    notify.confirmed(b)
    return RedirectResponse(f"/admin/bookings/{bid}?msg=ยืนยันการจองแล้ว ส่งใบจองให้ลูกค้าแล้ว",
                            status_code=303)


@app.post("/admin/bookings/{bid}/reject")
def admin_reject(bid: str, note: str = Form("")):
    try:
        b = B.change_status(bid, B.REJECTED, (B.SLIP_VERIFIED, B.PENDING_PAYMENT),
                            note.strip() or "สลิปไม่ถูกต้อง")
    except B.BookingError as e:
        return RedirectResponse(f"/admin/bookings/{bid}?msg={e}", status_code=303)
    notify.rejected(b)
    return RedirectResponse(f"/admin/bookings/{bid}?msg=ปฏิเสธการจองแล้ว", status_code=303)


@app.post("/admin/bookings/{bid}/cancel")
def admin_cancel(bid: str, note: str = Form("")):
    try:
        b = B.change_status(bid, B.CANCELLED,
                            (B.PENDING_PAYMENT, B.SLIP_VERIFIED, B.CONFIRMED),
                            note.strip() or "ยกเลิกโดยแอดมิน")
    except B.BookingError as e:
        return RedirectResponse(f"/admin/bookings/{bid}?msg={e}", status_code=303)
    notify.send(b["chat_user"], f"การจอง {bid} ถูกยกเลิกโดยแอดมิน ({b['admin_note']})")
    return RedirectResponse(f"/admin/bookings/{bid}?msg=ยกเลิกการจองแล้ว", status_code=303)


@app.get("/api/admin/summary")
def api_admin_summary():
    st = B.stats()
    return {"waiting_admin": st["waiting_admin"], "pending_payment": st["pending_payment"]}


@app.get("/api/camera/{fid}")
def api_camera(fid: int):
    if fid not in B.FIELD_NAMES:
        raise HTTPException(404)
    snap = camera.snapshot(fid)
    b = snap["booking"]
    return {"field_id": fid, "people": snap["people"], "playing": snap["playing"],
            "image": f"/media/camera/{snap['image_file']}?v={snap['version']}",
            "note": (f"ทีม {b['customer_name']} · ถึง {B.hhmm(b['end_hour'])} น." if b else "")}


@app.get("/admin/camera", response_class=HTMLResponse)
def admin_camera(request: Request):
    snaps = [camera.snapshot(fid) for fid, _, _ in FIELDS]
    return templates.TemplateResponse(request, "admin/camera.html",
                                      {"snaps": snaps, "nav": "cam"})


@app.get("/media/slips/{name}")
def slip_file(name: str):
    path = (SLIP_DIR / name).resolve()
    if path.parent != SLIP_DIR.resolve() or not path.exists():
        raise HTTPException(404)
    return FileResponse(path)

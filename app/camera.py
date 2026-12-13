"""กล้องวงจรปิด (จำลอง)

snapshot() คืนจำนวนคนในสนาม + ภาพล่าสุด
ตอนนี้สร้างภาพจำลองจากตารางจอง: ถ้าชั่วโมงนี้มีทีมจองไว้ (ยืนยันแล้ว) จะมีผู้เล่น 10–14 คน
ถ้าจะใช้กล้องจริง: ดึงเฟรมจาก RTSP ด้วย cv2.VideoCapture แล้วนับคนด้วย YOLOv8
(ultralytics) — คงรูปแบบ dict ที่คืนเหมือนเดิม ส่วนอื่นของระบบไม่ต้องแก้
"""
import random

from PIL import Image, ImageDraw

from .booking import CONFIRMED, FIELD_NAMES, bookings_on, now
from .config import CAMERA_DIR, CAMERA_FIELD, CAMERA_SOURCE, PLAYING_MIN_PEOPLE
from .slip import font

W, H = 800, 480


def current_booking(field_id: int) -> dict | None:
    t = now()
    for b in bookings_on(t.date()):
        if b["field_id"] == field_id and b["status"] == CONFIRMED \
                and b["start_hour"] <= t.hour < b["end_hour"]:
            return b
    return None


def _draw_pitch(d: ImageDraw.ImageDraw) -> None:
    for i in range(10):
        d.rectangle([i * W // 10, 0, (i + 1) * W // 10, H],
                    fill=(46, 125, 50) if i % 2 else (56, 142, 60))
    line = (235, 245, 235)
    d.rectangle([30, 30, W - 30, H - 30], outline=line, width=4)
    d.line([W // 2, 30, W // 2, H - 30], fill=line, width=4)
    d.ellipse([W // 2 - 60, H // 2 - 60, W // 2 + 60, H // 2 + 60], outline=line, width=4)
    d.rectangle([30, H // 2 - 90, 120, H // 2 + 90], outline=line, width=4)
    d.rectangle([W - 120, H // 2 - 90, W - 30, H // 2 + 90], outline=line, width=4)


def _real_snapshot(field_id: int) -> dict | None:
    """ดึงเฟรมจากวิดีโอตัวอย่าง (วนลูปตามเวลาจริง) -> YOLOv8 ตรวจคน -> วาดกรอบ
    คืน None ถ้าใช้ไม่ได้ (ไม่มีไลบรารี/ไฟล์) ให้ snapshot() ใช้ภาพจำลองแทน"""
    import cv2

    from . import vision
    if not vision.available():
        return None
    try:
        cap = cv2.VideoCapture(CAMERA_SOURCE)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        if n > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(now().timestamp() * fps) % n)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            return None
        dets = vision.detect_people(frame)
    except Exception as exc:  # noqa: BLE001
        import logging
        logging.getLogger("camera").warning("YOLO camera failed: %s", exc)
        return None
    img = vision.draw(frame, dets)
    scale = 960 / img.shape[1]
    img = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img
    t = now()
    cv2.putText(img, f"CAM-{field_id:02d} {FIELD_NAMES[field_id]}  YOLOv8  people: {len(dets)}",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    path = CAMERA_DIR / f"field{field_id}.jpg"
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {"field_id": field_id, "field_name": FIELD_NAMES[field_id], "people": len(dets),
            "playing": len(dets) >= PLAYING_MIN_PEOPLE, "booking": current_booking(field_id),
            "image_file": path.name, "version": t.strftime("%H%M%S"),
            "taken_at": t.strftime("%H:%M"), "source": "yolo"}


def snapshot(field_id: int) -> dict:
    if CAMERA_SOURCE and field_id == CAMERA_FIELD:
        real = _real_snapshot(field_id)
        if real:
            return real
    t = now()
    booking = current_booking(field_id)
    rng = random.Random(f"{field_id}-{t:%Y%m%d%H%M}")
    if booking:
        people = rng.randint(10, 14)
    else:
        people = rng.choice([0, 0, 0, 1, 2])   # บางทีมีพนักงานเดินตรวจสนาม

    img = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(img)
    _draw_pitch(d)
    boxes = []
    for i in range(people):
        x, y = rng.randint(60, W - 60), rng.randint(60, H - 60)
        color = (220, 38, 38) if (booking and i % 2 == 0) else (37, 99, 235)
        if not booking:
            color = (250, 204, 21)
        d.ellipse([x - 11, y - 11, x + 11, y + 11], fill=color, outline="white", width=2)
        boxes.append((x - 18, y - 22, x + 18, y + 22))
    for x1, y1, x2, y2 in boxes:  # กรอบแบบผลตรวจจับของ YOLO
        d.rectangle([x1, y1, x2, y2], outline=(255, 255, 0), width=2)
        d.text((x1, y1 - 16), "person", font=font(12), fill=(255, 255, 0))
    d.rectangle([0, 0, W, 34], fill=(0, 0, 0))
    d.text((10, 6), f"CAM-0{field_id}  {FIELD_NAMES[field_id]}  ● LIVE (ภาพจำลอง)",
           font=font(18, True), fill=(255, 80, 80))
    d.text((W - 210, 6), t.strftime("%d/%m %H:%M:%S"), font=font(18), fill="white")
    d.rectangle([0, H - 32, W, H], fill=(0, 0, 0))
    d.text((10, H - 28), f"ตรวจพบ {people} คน", font=font(18, True), fill="white")

    path = CAMERA_DIR / f"field{field_id}.jpg"
    img.save(path, "JPEG", quality=85)
    return {
        "field_id": field_id,
        "field_name": FIELD_NAMES[field_id],
        "people": people,
        "playing": people >= 6,
        "booking": booking,
        "image_file": path.name,
        "version": t.strftime("%H%M%S"),
        "taken_at": t.strftime("%H:%M"),
        "source": "mock",
    }


def describe(snap: dict) -> str:
    if snap["playing"]:
        b = snap["booking"]
        txt = (f"{snap['field_name']} ตอนนี้ ({snap['taken_at']} น.) มีคนเล่นอยู่ "
               f"ตรวจพบประมาณ {snap['people']} คน")
        if b:
            txt += f"\nทีมปัจจุบันจองถึง {b['end_hour']:02d}:00 น."
        return txt
    if snap["people"]:
        return (f"{snap['field_name']} ตอนนี้ ({snap['taken_at']} น.) ว่าง ไม่มีการแข่ง "
                f"(เห็น {snap['people']} คน น่าจะเป็นพนักงาน)")
    return f"{snap['field_name']} ตอนนี้ ({snap['taken_at']} น.) ว่าง ไม่มีคนในสนาม"

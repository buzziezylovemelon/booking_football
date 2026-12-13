"""ตรวจจับคนในภาพกล้องด้วย YOLOv8 (ultralytics, รันบน PyTorch)

ขอบเขต: ตรวจว่า "มีคนไหม" และวาดกรอบ (bounding box) ของคลาส person เท่านั้น
ไม่ติดตามตัวบุคคล และจำนวนที่นับได้เป็นค่าประมาณ (คนบังกันหรืออยู่ไกลมากอาจตกหล่น)

โมเดล yolov8n (6 MB) เล็กพอรันบน CPU ได้ ~70 ms ต่อเฟรมที่ imgsz 960
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import DATA_DIR, YOLO_CONF, YOLO_IMGSZ, YOLO_MODEL

log = logging.getLogger("vision")

_lock = threading.Lock()
_model = None


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float


def available() -> bool:
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return False
    return True


def _model_path() -> str:
    p = Path(YOLO_MODEL)
    if not p.is_absolute():
        p = DATA_DIR / "models" / p
    p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)       # ถ้ายังไม่มีไฟล์ ultralytics จะดาวน์โหลดให้ครั้งแรก (~6 MB)


def load():
    """โหลดโมเดลครั้งเดียว (thread-safe)"""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from ultralytics import YOLO, settings

                settings.update({"sync": False})      # ไม่ส่งสถิติ/รายงานข้อผิดพลาดออกไป
                _model = YOLO(_model_path())
    return _model


def detect_people(frame_bgr: np.ndarray) -> list[Detection]:
    model = load()
    with _lock:   # โมเดลตัวเดียว ใช้พร้อมกันหลายเธรดไม่ได้
        res = model.predict(frame_bgr, classes=[0], conf=YOLO_CONF, imgsz=YOLO_IMGSZ,
                            verbose=False, device="cpu")[0]
    out = []
    for b in res.boxes:
        x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
        out.append(Detection(x1, y1, x2, y2, float(b.conf[0])))
    return out


def draw(frame_bgr: np.ndarray, dets: list[Detection]) -> np.ndarray:
    """วาดกรอบสีเหลืองพร้อมความมั่นใจ (วาดบนสำเนา)"""
    img = frame_bgr.copy()
    th = max(2, img.shape[1] // 600)
    for d in dets:
        cv2.rectangle(img, (d.x1, d.y1), (d.x2, d.y2), (0, 220, 255), th)
        label = f"person {d.conf:.2f}"
        (tw, tgh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * th / 2, 1)
        cv2.rectangle(img, (d.x1, d.y1 - tgh - 6), (d.x1 + tw + 4, d.y1), (0, 220, 255), -1)
        cv2.putText(img, label, (d.x1 + 2, d.y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * th / 2, (0, 0, 0), 1, cv2.LINE_AA)
    return img

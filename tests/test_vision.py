"""ตรวจจับคนด้วย YOLOv8 (ข้ามอัตโนมัติถ้าไม่ได้ติดตั้ง ultralytics หรือไม่มีไฟล์โมเดล/คลิปในเครื่อง)

โมเดลและคลิปตัวอย่างอยู่ใน data/ ซึ่งไม่ขึ้น repo เทสต์จึงไม่ดาวน์โหลดอะไรเอง
"""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ultralytics")

from app import camera, vision  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "data" / "models" / "yolov8n.pt"
CLIP = ROOT / "data" / "sample" / "vdeoball.mp4"

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="ไม่มี data/models/yolov8n.pt")
needs_clip = pytest.mark.skipif(not CLIP.exists(), reason="ไม่มีคลิปตัวอย่าง")


@pytest.fixture(autouse=True)
def local_model(monkeypatch):
    monkeypatch.setattr(vision, "YOLO_MODEL", str(MODEL))


def empty_pitch() -> np.ndarray:
    img = np.zeros((480, 800, 3), np.uint8)
    img[:] = (50, 130, 50)
    img[:, 398:402] = (235, 245, 235)          # เส้นกลางสนาม
    return img


def clip_frame(fraction: float = 0.5):
    import cv2
    cap = cv2.VideoCapture(str(CLIP))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) * fraction))
    ok, frame = cap.read()
    cap.release()
    assert ok
    return frame


def test_empty_pitch_has_no_people():
    assert vision.detect_people(empty_pitch()) == []


@needs_clip
def test_people_found_in_sample_frame():
    dets = vision.detect_people(clip_frame())
    assert len(dets) >= 5                      # เฟรมนี้นับด้วยตาได้ราว 9 คน
    h, w = clip_frame().shape[:2]
    for d in dets:
        assert 0 <= d.x1 < d.x2 <= w and 0 <= d.y1 < d.y2 <= h and 0 < d.conf <= 1


def test_draw_does_not_change_input():
    img = empty_pitch()
    out = vision.draw(img, [vision.Detection(10, 40, 60, 120, 0.9)])
    assert (img == empty_pitch()).all() and not (out == img).all()


@needs_clip
def test_camera_uses_video_only_for_configured_field(monkeypatch):
    monkeypatch.setattr(camera, "CAMERA_SOURCE", str(CLIP))
    monkeypatch.setattr(camera, "CAMERA_FIELD", 1)
    real, mock = camera.snapshot(1), camera.snapshot(2)
    assert real["source"] == "yolo" and real["people"] >= 5 and real["playing"]
    assert mock["source"] == "mock"


def test_camera_falls_back_to_mock_when_video_missing(monkeypatch):
    monkeypatch.setattr(camera, "CAMERA_SOURCE", str(ROOT / "data" / "nope.mp4"))
    assert camera.snapshot(1)["source"] == "mock"

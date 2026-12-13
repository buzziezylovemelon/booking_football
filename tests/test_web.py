"""หน้าเว็บและ API: จอง -> ส่งสลิป -> แอดมินยืนยัน -> แจ้งเตือนกลับ"""
import pytest
from fastapi.testclient import TestClient

from app import booking as B
from app.main import app
from conftest import future

USER = "webtester01"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _book(client, field=2, start=18, end=20, days=5, user=USER):
    r = client.post("/api/bookings", json={"field_id": field, "date": future(days).isoformat(),
                                           "start": start, "end": end, "name": "บัส",
                                           "phone": "081-111-2222", "user": user})
    return r


@pytest.mark.parametrize("path", ["/", "/my", "/info", "/chat", "/admin", "/admin/bookings",
                                  "/admin/camera", "/api/admin/summary", "/api/camera/1"])
def test_pages_load(client, path):
    assert client.get(path).status_code == 200


def test_availability_api(client):
    j = client.get(f"/api/availability?date={future(5).isoformat()}").json()
    assert len(j["fields"]) == 6
    assert j["rates"]["17"] == 500 and j["rates"]["18"] == 700


def test_create_and_conflict(client):
    r = _book(client)
    assert r.status_code == 200
    bid = r.json()["id"]
    assert client.get(f"/pay/{bid}").status_code == 200
    assert client.get(f"/pay/{bid}/promptpay.png").headers["content-type"] == "image/png"
    assert _book(client, start=19, end=21).status_code == 409
    assert B.get_booking(bid)["phone"] == "0811112222"


def test_full_flow_with_notifications(client):
    bid = _book(client).json()["id"]
    slip = client.get(f"/pay/{bid}/test-slip/valid").content
    client.post(f"/pay/{bid}/slip", files={"file": ("s.png", slip, "image/png")})
    assert B.get_booking(bid)["status"] == B.SLIP_VERIFIED
    client.post(f"/admin/bookings/{bid}/approve")
    assert B.get_booking(bid)["status"] == B.CONFIRMED
    inbox = client.get(f"/api/chat/inbox?user={USER}").json()["messages"]
    texts = " ".join(m["text"] for m in inbox)
    assert "ได้รับสลิป" in texts and "ยืนยันการจองสนามสำเร็จ" in texts
    assert client.get(f"/api/chat/inbox?user={USER}").json()["messages"] == []   # ส่งครั้งเดียว


def test_bad_upload_keeps_pending(client):
    bid = _book(client).json()["id"]
    client.post(f"/pay/{bid}/slip", files={"file": ("x.png", b"hello", "image/png")})
    assert B.get_booking(bid)["status"] == B.PENDING_PAYMENT


def test_reject_and_cancel(client):
    a = _book(client, field=1).json()["id"]
    client.post(f"/admin/bookings/{a}/reject", data={"note": "ยอดไม่ตรง"})
    assert B.get_booking(a)["status"] == B.REJECTED
    b = _book(client, field=3).json()["id"]
    client.post(f"/admin/bookings/{b}/cancel", data={"note": "ลูกค้าขอ"})
    assert B.get_booking(b)["status"] == B.CANCELLED


def test_my_bookings_only_returns_own(client):
    _book(client, field=5)
    _book(client, field=6, user="someoneelse")
    items = client.get(f"/api/my-bookings?user={USER}").json()["items"]
    assert [i["field_name"] for i in items] == ["สนาม 5"]


def test_slip_files_cannot_escape_folder(client):
    assert client.get("/media/slips/..%2Ftest.db").status_code == 404

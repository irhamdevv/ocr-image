from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_reject_unsupported_upload():
    response = client.post(
        "/api/v1/ocr/ktp",
        files={"file": ("ktp.txt", b"not an image", "text/plain")},
    )

    assert response.status_code == 422


def test_accept_png_sent_as_octet_stream(monkeypatch):
    buffer = BytesIO()
    Image.new("RGB", (120, 80), "white").save(buffer, format="PNG")
    monkeypatch.setattr("app.main.recognize", lambda _image: [])
    monkeypatch.setattr("app.main.assess_image_quality", lambda *_args, **_kwargs: None)

    response = client.post(
        "/api/v1/ocr/ktp",
        files={"file": ("ktp.png", buffer.getvalue(), "application/octet-stream")},
    )

    assert response.status_code == 200
    assert response.json()["persisted"] is False
    assert "processing_seconds" in response.json()

"""
API endpoint tests.

Run with:  pytest tests/test_api.py -v
"""

import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def make_png_bytes(size=(28, 28), color=(128, 128, 128)) -> bytes:
    """Create a minimal in-memory PNG for testing."""
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ── Health endpoint ───────────────────────────────────────────────────────────

def test_health_returns_200(client):
    resp = client.get("/health")
    assert resp.status_code == 200


def test_health_schema(client):
    data = client.get("/health").json()
    assert "status" in data
    assert "model_loaded" in data
    assert data["status"] == "healthy"


# ── Predict endpoint ──────────────────────────────────────────────────────────

def test_predict_no_file(client):
    resp = client.post("/predict")
    assert resp.status_code == 422  # Unprocessable Entity — missing file


def test_predict_invalid_content_type(client):
    resp = client.post(
        "/predict",
        files={"file": ("test.txt", b"hello world", "text/plain")},
    )
    # Either 400 (bad content type) or 503 (model not loaded in test env)
    assert resp.status_code in (400, 503)


def test_predict_with_valid_image_no_model(client):
    """Without a trained model checkpoint, the endpoint should return 503."""
    png = make_png_bytes()
    resp = client.post(
        "/predict",
        files={"file": ("test.png", png, "image/png")},
    )
    # 503 if no model, 200 if model is loaded
    assert resp.status_code in (200, 503)


def test_predict_empty_file(client):
    resp = client.post(
        "/predict",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert resp.status_code in (400, 422, 503)


def test_predict_response_schema(client, monkeypatch):
    """Mock the classifier and verify the response shape."""
    from api import main

    class MockClassifier:
        def predict(self, image_bytes, top_k=3):
            return {
                "predictions": [
                    {"class": "T-shirt/top", "confidence": 0.89},
                    {"class": "Shirt",       "confidence": 0.07},
                    {"class": "Pullover",    "confidence": 0.04},
                ],
                "top_prediction": "T-shirt/top",
                "confidence": 0.89,
            }

    monkeypatch.setattr(main, "classifier", MockClassifier())

    png = make_png_bytes()
    resp = client.post("/predict", files={"file": ("img.png", png, "image/png")})
    assert resp.status_code == 200

    data = resp.json()
    assert data["top_prediction"] == "T-shirt/top"
    assert data["confidence"] == 0.89
    assert len(data["predictions"]) == 3
    assert all("class" in p and "confidence" in p for p in data["predictions"])

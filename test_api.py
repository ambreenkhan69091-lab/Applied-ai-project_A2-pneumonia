"""Run with: pytest -q test_api.py"""
import io

import torch
import torch.nn.functional as F
from fastapi.testclient import TestClient
from PIL import Image

import app as api

SAMPLE = "sample.jpeg"


def post_image(client, path=SAMPLE, ctype="image/jpeg", **kw):
    with open(path, "rb") as f:
        return client.post("/predict", files={"file": ("x", f, ctype)}, **kw)


def test_health():
    with TestClient(api.app) as c:
        r = c.get("/health")
        assert r.status_code == 200 and r.json()["model_loaded"]


def test_predict_schema_and_probabilities():
    with TestClient(api.app) as c:
        r = post_image(c)
        assert r.status_code == 200
        body = r.json()
        assert body["label"] in api.state["ck"]["classes"]
        assert body["latency_ms"] >= 0
        probs = body["probabilities"]
        assert set(probs) == set(api.state["ck"]["classes"])
        assert all(0 <= value <= 1 for value in probs.values())
        assert abs(sum(probs.values()) - 1) < 1e-3


def test_parity_with_direct_model():
    with TestClient(api.app) as c:
        served = post_image(c).json()["probabilities"]
        ck, tf = api.state["ck"], api.state["tf"]
        img = Image.open(SAMPLE).convert("L" if ck["grayscale"] else "RGB")
        with torch.inference_mode():
            p = F.softmax(api.state["model"](tf(img).unsqueeze(0)), 1)[0]
        direct = dict(zip(ck["classes"], p.tolist()))
        for k in direct:
            assert abs(served[k] - direct[k]) < 1e-3


def test_rejects_wrong_type():
    with TestClient(api.app) as c:
        r = c.post("/predict", files={"file": ("a.txt", b"hello", "text/plain")})
        assert r.status_code == 415


def test_rejects_too_large():
    big = io.BytesIO(b"0" * (api.MAX_BYTES + 1))
    with TestClient(api.app) as c:
        r = c.post("/predict", files={"file": ("b.jpg", big, "image/jpeg")})
        assert r.status_code == 413


def test_rejects_corrupt_image():
    with TestClient(api.app) as c:
        r = c.post("/predict", files={"file": ("c.jpg", b"not an image", "image/jpeg")})
        assert r.status_code == 400


def test_missing_file_is_422():
    with TestClient(api.app) as c:
        assert c.post("/predict").status_code == 422


def test_analyze_masks_pii():
    note = "Fever and fast breath. Guardian 0300-1234567, CNIC 35202-1234567-1"
    with TestClient(api.app) as c, open(SAMPLE, "rb") as f:
        r = c.post("/analyze", files={"file": ("x", f, "image/jpeg")}, data={"note": note})
        body = r.json()
        assert r.status_code == 200
        assert "1234567" not in str(body)
        assert body["decision"] == "REFER"


def test_analyze_extracts_fields_and_returns_routine(monkeypatch):
    monkeypatch.setattr(
        api,
        "classify",
        lambda img: api.Prediction(
            label="NORMAL",
            probabilities={"NORMAL": 0.99, "PNEUMONIA": 0.01},
            latency_ms=1.0,
        ),
    )
    note = (
        "Routine check: SpO2 97%, RR: 30 breaths/min, temperature 37.2 C "
        "on 02/12/2026. Bill PKR 1,500."
    )
    with TestClient(api.app) as c, open(SAMPLE, "rb") as f:
        r = c.post("/analyze", files={"file": ("x", f, "image/jpeg")}, data={"note": note})

    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "ROUTINE"
    assert body["urgent_terms"] == []
    assert body["fields"] == {
        "spo2": ["97"],
        "resp_rate": ["30"],
        "temp": ["37.2"],
        "amount": ["1,500"],
        "date": ["02/12/2026"],
    }


def test_analyze_refers_for_urgent_terms_even_with_normal_prediction(monkeypatch):
    monkeypatch.setattr(
        api,
        "classify",
        lambda img: api.Prediction(
            label="NORMAL",
            probabilities={"NORMAL": 0.99, "PNEUMONIA": 0.01},
            latency_ms=1.0,
        ),
    )
    with TestClient(api.app) as c, open(SAMPLE, "rb") as f:
        r = c.post(
            "/analyze",
            files={"file": ("x", f, "image/jpeg")},
            data={"note": "The child has blue lips and is not feeding."},
        )

    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "REFER"
    assert body["urgent_terms"] == ["blue lips", "not feeding"]


def test_analyze_rejects_long_note():
    with TestClient(api.app) as c, open(SAMPLE, "rb") as f:
        r = c.post(
            "/analyze",
            files={"file": ("x", f, "image/jpeg")},
            data={"note": "x" * 2001},
        )

    assert r.status_code == 422

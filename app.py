"""Project 2 API: serves my Week 6 chest X-ray model and Week 7 text evidence."""
import io
import os
import re
import time
from contextlib import asynccontextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from torchvision import models, transforms

MODEL_PATH = os.getenv("MODEL_PATH", "week6_model.pt")
POSITIVE = os.getenv("POSITIVE", "PNEUMONIA")            # the class I must not miss
THRESHOLD = float(os.getenv("THRESHOLD", "0.953"))       # MY CHANGE: chosen on validation in Week 6 (sensitivity >= 0.95)
API_KEY = os.getenv("API_KEY")                           # set it when you deploy
MAX_BYTES = 5 * 1024 * 1024                              # reject uploads over 5 MB

# MY CHANGE: warning signs of severe pneumonia in children
URGENT = ["fever", "breath", "cough", "chest indrawing", "grunting",
          "cyanosis", "blue lips", "not feeding", "lethargic", "convulsion"]

# MY CHANGE: Lab 7 patterns, including the fixed amount pattern and my domain fields
PATTERNS = {
    "cnic":      r"\b\d{5}-\d{7}-\d\b",
    "mobile":    r"(?:\+92[- ]?|\b0)3\d{2}[- ]?\d{7}\b",
    "email":     r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b",
    "mr_no":     r"\bMR\s*(?:No\.?|#)?\s*:?\s*(\d{6,8})\b",
    "amount":    r"\b(?:PKR|Rs\.?)\s?(\d[\d,]*(?:\.\d{1,2})?)",
    "date":      r"\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b",
    "spo2":      r"\bSpO2\s*(?:of|:|=)?\s*(\d{2,3})\s*%",
    "resp_rate": r"\bRR\s*:?\s*(\d{2,3})\s*(?:/\s*min|bpm|breaths)",
    "temp":      r"\btemp(?:erature)?\s*:?\s*(\d{2,3}(?:\.\d)?)\s*°?\s*[FC]\b",
}
# MY CHANGE: identifiers masked before anything else sees the note
PII = [("cnic", "[CNIC]"), ("mobile", "[PHONE]"), ("email", "[EMAIL]"), ("mr_no", "[MR-NO]")]
PII_KEYS = {k for k, _ in PII}

state = {}


def rebuild(ck):
    name, k = ck["backbone"], len(ck["classes"])
    if name.startswith("resnet"):
        m = getattr(models, name)(weights=None)
        m.fc = nn.Linear(m.fc.in_features, k)
    else:
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, k)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


@asynccontextmanager
async def lifespan(app):
    ck = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    state["ck"], state["model"] = ck, rebuild(ck)        # load ONCE at startup
    state["tf"] = transforms.Compose(
        ([transforms.Grayscale(3)] if ck["grayscale"] else []) +
        [transforms.Resize((ck["img_size"],) * 2), transforms.ToTensor(),
         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    yield
    state.clear()


app = FastAPI(title="Pediatric Pneumonia X-ray + Note API", version="1.0", lifespan=lifespan)


class Prediction(BaseModel):
    label: str
    probabilities: dict[str, float]
    latency_ms: float


class CaseRecord(BaseModel):
    prediction: Prediction
    note_masked: str
    fields: dict[str, list[str]]
    urgent_terms: list[str]
    decision: str
    reasons: list[str]
    disclaimer: str


def check_key(x_api_key):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "Invalid or missing API key")


async def read_image(file: UploadFile):
    if file.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(415, "Upload a JPEG or PNG image")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image larger than 5 MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        return img
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "File is not a readable image")


def classify(img):
    ck, t0 = state["ck"], time.perf_counter()
    x = state["tf"](img.convert("L" if ck["grayscale"] else "RGB"))
    with torch.inference_mode():
        p = F.softmax(state["model"](x.unsqueeze(0)), dim=1)[0].tolist()
    probs = {c: round(v, 4) for c, v in zip(ck["classes"], p)}
    return Prediction(label=max(probs, key=probs.get), probabilities=probs,
                      latency_ms=round((time.perf_counter() - t0) * 1000, 1))


def mask_pii(text):
    for key, tag in PII:
        text = re.sub(PATTERNS[key], tag, text, flags=re.IGNORECASE)
    return text


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state,
            "classes": state["ck"]["classes"], "positive": POSITIVE,
            "threshold": THRESHOLD}


@app.post("/predict", response_model=Prediction)
async def predict(file: UploadFile = File(...), x_api_key: str | None = Header(None)):
    check_key(x_api_key)
    img = await read_image(file)
    return await run_in_threadpool(classify, img)        # keep the event loop free


@app.post("/analyze", response_model=CaseRecord)
async def analyze(file: UploadFile = File(...), note: str = Form(...),
                  x_api_key: str | None = Header(None)):
    check_key(x_api_key)
    if len(note) > 2000:
        raise HTTPException(422, "Note longer than 2,000 characters")
    pred = await run_in_threadpool(classify, await read_image(file))
    safe = mask_pii(note)                                # mask FIRST
    fields = {k: re.findall(p, safe, flags=re.IGNORECASE)
              for k, p in PATTERNS.items() if k not in PII_KEYS}   # MY CHANGE
    urgent = [w for w in URGENT if w in safe.lower()]
    reasons = []
    p_pos = pred.probabilities.get(POSITIVE, 0)
    if p_pos >= THRESHOLD:
        reasons.append(f"image: P({POSITIVE}) = {p_pos:.3f} >= threshold {THRESHOLD}")
    if urgent:
        reasons.append("note mentions: " + ", ".join(urgent))
    return CaseRecord(
        prediction=pred, note_masked=safe,
        fields={k: v for k, v in fields.items() if v},
        urgent_terms=urgent, decision="REFER" if reasons else "ROUTINE",
        reasons=reasons,
        disclaimer="Decision support only; a qualified clinician decides.")
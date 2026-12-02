# Week 8 – Pneumonia X-ray & Clinical Note API

**Name:** Ambreen Khan  |  **Course:** AI, MPHIL, 2nd Semester

## Overview
In this project, I built a **FastAPI** service that combines my earlier work:
- **Week 6:** chest X-ray classifier (NORMAL vs PNEUMONIA)
- **Week 7:** clinical note processing (PII masking and field extraction)

> ⚠️ This is an educational project, not a medical diagnostic tool.

## Setup
```bat
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app:app --reload
```

- Place the trained model as `week6_model.pt` in this folder (or set `MODEL_PATH`).
- Open the API docs at http://127.0.0.1:8000/docs

## API Endpoints

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | – | Service status, classes and threshold |
| `POST /predict` | X-ray image (`file`) | Predicted label, class probabilities and response time |
| `POST /analyze` | Image (`file`) + clinical note (`note`) | Prediction, masked note, extracted fields and referral decision |

**Limits:** JPEG/PNG only, max 5 MB per image, max 2,000 characters per note.
If `API_KEY` is set, send it in the `X-API-Key` header.

**Example:**
```bat
curl -X POST http://127.0.0.1:8000/predict -F "file=@sample.jpeg;type=image/jpeg"
```

## How `/analyze` Works
1. **Masks personal data:** CNIC, mobile numbers, emails and medical record numbers.
2. **Extracts fields:** SpO2, respiratory rate, temperature, date and amount.
3. **Decides referral:**
   - **REFER** if the pneumonia probability is at or above the threshold (default **0.953**), or the note contains an urgent term.
   - **ROUTINE** otherwise.

The positive class (`POSITIVE`) and `THRESHOLD` can be changed with environment variables.
Note: the API does not check whether an uploaded image is actually a chest X-ray.

## Testing
```bat
pytest -q test_api.py
```
The tests cover the health check, prediction output, invalid uploads, PII masking, field extraction, both referral outcomes and overlong notes.

## Latency Benchmark (Optional)
With the API running:
```bat
python bench.py
```
This sends 50 requests and prints latency percentiles and throughput. Results depend on your machine.

## What I Learned
- Serving a PyTorch model through a REST API with FastAPI
- Validating inputs and protecting patient data (PII masking)
- Combining image predictions with text rules for a referral decision
- Writing automated API tests with pytest

# Week 8: Pneumonia Image and Clinical Note API

This project exposes the Week 6 chest X-ray classifier and a small set of
Week 7 clinical-note helpers through a FastAPI service. It is an educational
decision-support example, not a diagnostic tool.

## Run locally

From this directory, create and activate a virtual environment, then install
the dependencies:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Start the service with:

```bat
uvicorn app:app --reload
```

The model checkpoint must be available as `week6_model.pt` in this directory.
Set `MODEL_PATH` to use a checkpoint at another path. The interactive API
documentation is available at http://127.0.0.1:8000/docs.

## API

| Route | Request | Purpose |
|---|---|---|
| `GET /health` | None | Reports readiness, class names, positive class, and threshold. |
| `POST /predict` | JPEG or PNG in the `file` field | Returns the predicted label, per-class probabilities, and inference latency. |
| `POST /analyze` | Image in `file`, clinical text in `note` | Returns the image prediction, masked note, extracted fields, urgent terms, and a referral decision with reasons. |

Uploads must be JPEG or PNG and no larger than 5 MB. Notes over 2,000
characters are rejected. If the `API_KEY` environment variable is set, send
its value in the `X-API-Key` header.

Example request:

```bat
curl -X POST http://127.0.0.1:8000/predict -F "file=@sample.jpeg;type=image/jpeg"
```

## How `/analyze` decides

The service masks CNIC numbers, mobile numbers, email addresses, and medical
record numbers before extracting note information. It extracts matching
values for SpO2, respiratory rate, temperature, date, and amount. A case is
marked `REFER` if the pneumonia probability reaches the configured threshold
or if the note contains one of the configured urgent terms; otherwise it is
marked `ROUTINE`.

The defaults are `POSITIVE=PNEUMONIA` and `THRESHOLD=0.953`. Configure these
with environment variables if using a checkpoint with different class names
or an appropriately validated threshold. This service does not verify that
an uploaded image is a chest X-ray, and a prediction must not replace review
by a qualified clinician.

## Tests

Run the API tests from this directory:

```bat
pytest -q test_api.py
```

The suite checks readiness, prediction schema and probability normalization,
consistency with direct model inference, invalid uploads, PII masking,
clinical-field extraction, both referral outcomes, and rejection of an
overlong note. The image inference tests use the included model checkpoint.

## Optional latency benchmark

With the API running locally, execute:

```bat
python bench.py
```

The benchmark sends 50 prediction requests and prints percentiles and an
estimated throughput for the machine on which it is run. Results depend on
hardware, model, and server load; they are not deployment capacity guarantees.

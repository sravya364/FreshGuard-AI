# FreshGuard AI — Phase 1 (Backend Foundation)

AI-powered fruit and vegetable quality monitoring and food-waste prevention platform.

**Current Scope (Phase 1):**
- Python 3.11 + FastAPI backend
- PostgreSQL connectivity with SQLAlchemy 2.0 + Alembic migrations
- Initial database schema: `produce_batches`, `batch_events`, `inspections`
- REST endpoints:
  - `GET /health` — Service and live database connectivity check
  - `POST /api/v1/batches` — Register a produce batch (and log its initial `REGISTERED` event)
  - `GET /api/v1/batches` — Retrieve registered produce batches
- Automated API test suite (`pytest`)

---

## Prerequisites (Windows)

- **Python 3.11** installed locally
- **PostgreSQL 16** (either via **Docker Desktop** using `docker-compose.yml`, or a local PostgreSQL installation)

---

## 1. Configure Environment Variables

From the project root (`d:\FreshGuard-AI`), copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Review `.env` and update `POSTGRES_PASSWORD` (and any other values) as needed. Never commit `.env`.

---

## 2. Create Python 3.11 Virtual Environment & Install Dependencies

```powershell
# Using Python 3.11 (adjust path if py -3.11 is on PATH)
py -3.11 -m venv backend\.venv
.\backend\.venv\Scripts\Activate.ps1
python --version
pip install --upgrade pip
pip install -r backend\requirements.txt
```

*(If `py -3.11` is not registered, invoke your Python 3.11 executable directly, e.g. `C:\Users\ADMIN\AppData\Local\Programs\Python\Python311\python.exe -m venv backend\.venv`.)*

---

## 3. Start PostgreSQL & Run Database Migrations

### Option A: Using Docker Compose (Recommended for local setup)

```powershell
docker compose up -d postgres
```

Verify PostgreSQL is healthy:

```powershell
docker compose ps
```

### Option B: Using Local PostgreSQL

Create the database and user matching your `.env` values (`freshguard` / `freshguard_user`).

### Apply Alembic Migrations

```powershell
cd backend
alembic upgrade head
cd ..
```

---

## 4. Run the FastAPI Server

From `backend\` (with the virtual environment activated):

```powershell
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive API documentation will be available at:
- Swagger UI: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

---

## 5. Example API Requests (PowerShell)

Check service & database health:

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/health" -Method Get
```

Register a produce batch:

```powershell
$body = @{
    batch_code      = "FG-2026-0001"
    produce_type    = "Tomato"
    variety         = "Roma"
    origin_location = "Salinas Valley Farm #4"
    quantity_kg     = 250.5
    harvested_at    = "2026-11-30T06:00:00Z"
    notes           = "Harvested before sunrise"
    actor           = "intake-operator-01"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:8000/api/v1/batches" -Method Post -ContentType "application/json" -Body $body
```

Retrieve all registered batches:

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/batches" -Method Get
```

---

## 6. Run Automated Tests

Run the API tests (uses an isolated in-memory database by default):

```powershell
pytest
```

To run the test suite against a dedicated PostgreSQL test database instead:

```powershell
$env:TEST_DATABASE_URL="postgresql+psycopg://freshguard_user:your_password@localhost:5432/freshguard_test"
pytest
```

---

## 7. Phase 2 — Computer Vision Dataset Preparation & Model Training

### Dataset Source & Attribution (`CC BY 4.0`)
- **Dataset:** *Spoiled and fresh fruit inspection dataset* (`FRUIT-16K`), DOI: `10.17632/6ps7gtp2wg.1`
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- See [data/ATTRIBUTION.md](data/ATTRIBUTION.md) for full citation and Windows download/extraction instructions.

### Install Phase 2 ML Dependencies (CPU PyTorch)
With `backend\.venv` activated:

```powershell
pip install -r ml\requirements.txt
```

### Prepare Leak-Free Dataset Splits (Phase 2A)
```powershell
# Inspect raw dataset structure, class balance, duplicates, and corruption
python -m ml.vision.prepare_dataset --raw-dir data\raw\mendeley_fruit_inspection --inspect-only

# Materialize curated, leak-free train/val/test splits into data/processed/freshguard_v1
python -m ml.vision.prepare_dataset --raw-dir data\raw\mendeley_fruit_inspection --output-dir data\processed\freshguard_v1
```

### Train & Evaluate MobileNetV3-Large (Phase 2B)
```powershell
python -m ml.vision.train `
  --data-dir data\processed\freshguard_v1 `
  --artifact-dir ml\artifacts\mobilenet_v3_large_v1 `
  --epochs 8 `
  --warmup-epochs 2 `
  --batch-size 32 `
  --threshold 0.75 `
  --seed 42
```

Artifacts saved to `ml\artifacts\mobilenet_v3_large_v1\`:
- `model.pt` — Trained MobileNetV3-Large checkpoint and validation-calibrated temperature scalar
- `class_mapping.json` — Index-to-class and fruit/quality display mappings
- `training_config.json` — Exact hyperparameters, split sizes, and seed
- `evaluation_report.json` — Validation calibration sweep, held-out test accuracy, precision, recall, F1-score, and confusion matrix

> **Scope Limitation:** The RGB vision classifier evaluates visible surface appearance (`Fresh` vs. `Spoiled`) for Banana, Mango, and Tomato only. It does **not** detect internal spoilage, hidden pathogens, or certify food safety. Low-confidence predictions (`< CV_CONFIDENCE_THRESHOLD`) are flagged as `NEEDS_HUMAN_REVIEW`.

---

## 8. Phase 2C — FastAPI Computer Vision Inspection API

### Configuration (`.env`)
- `CV_MODEL_DIR=ml/artifacts/mobilenet_v3_large_v1` — Trained model artifact folder loaded once on FastAPI startup
- `CV_CONFIDENCE_THRESHOLD=0.75` — Minimum confidence required for `APPROVED_AUTO`; lower confidence or quality warnings return `NEEDS_HUMAN_REVIEW`
- `CV_MAX_IMAGE_SIZE_MB=10` — Maximum upload size (larger payloads return `413`)
- `CV_MIN_IMAGE_DIMENSION=64` — Minimum width/height in pixels

Uploaded images are validated and processed in memory only; raw image files are **not** stored permanently on disk.

### Health Check (`GET /health`)
Returns database connectivity and startup CV model readiness:

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/health" -Method Get
```

Example response:
```json
{
  "status": "ok",
  "service": "FreshGuard AI",
  "environment": "development",
  "database": "connected",
  "vision_model": "loaded",
  "vision_model_version": "mobilenet_v3_large_v1"
}
```

### Inspect a Fruit Image (`POST /api/v1/inspections`)

Standalone image inspection (no database persistence):

```powershell
curl.exe -X POST "http://localhost:8000/api/v1/inspections" `
  -F "file=@data/processed/freshguard_v1/test/banana_fresh/<image>.jpg"
```

Inspect and persist results against an existing `batch_id`:

```powershell
curl.exe -X POST "http://localhost:8000/api/v1/inspections" `
  -F "batch_id=<BATCH_UUID>" `
  -F "actor=qc-station-01" `
  -F "file=@data/processed/freshguard_v1/test/banana_fresh/<image>.jpg"
```

Example response (`200 OK`):
```json
{
  "inspection_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "batch_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
  "saved_to_batch": true,
  "model_version": "mobilenet_v3_large_v1",
  "predicted_fruit": "Banana",
  "predicted_quality_class": "Fresh",
  "predicted_class": "banana_fresh",
  "confidence": 0.998412,
  "fruit_confidence": 0.999985,
  "confidence_threshold": 0.75,
  "needs_human_review": false,
  "human_review_status": "APPROVED_AUTO",
  "review_reasons": [],
  "image_quality_warnings": [],
  "image_metadata": {
    "format": "JPEG",
    "width": 224,
    "height": 224,
    "quality_metrics": {
      "mean_brightness": 134.21,
      "contrast_std": 49.82,
      "sharpness_score": 8.45
    },
    "quality_warnings": []
  },
  "class_probabilities": {
    "banana_fresh": 0.998412,
    "banana_spoiled": 0.001573,
    "mango_fresh": 0.000008,
    "mango_spoiled": 0.000003,
    "tomato_fresh": 0.000002,
    "tomato_spoiled": 0.000002
  },
  "scope_limitation": "RGB visual inspection evaluates visible surface appearance only. It cannot detect internal spoilage, hidden pathogens, or certify food safety."
}
```

### Retrieve Saved Batch Inspections (`GET /api/v1/inspections`)

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/inspections?batch_id=<BATCH_UUID>" -Method Get
```

---

## 9. Phase 3 — React Frontend Dashboard (`frontend/`)

### Prerequisites
- **Node.js 20+ LTS** (with `npm`)

### Configure Environment Variables
Copy `frontend\.env.example` to `frontend\.env`:

```powershell
Copy-Item frontend\.env.example frontend\.env
```

Default value (`VITE_API_BASE_URL=http://localhost:8000`) points to the local FastAPI server. Ensure `CORS_ALLOWED_ORIGINS` in the root `.env` includes `http://localhost:5173,http://127.0.0.1:5173` (default).

### Install & Run the Frontend (Windows PowerShell)

1. Start the FastAPI backend (Terminal 1):
```powershell
.\backend\.venv\Scripts\Activate.ps1
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

2. Install dependencies and start the Vite dev server (Terminal 2):
```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

### Run Frontend Tests & Production Build Check
```powershell
cd frontend
npm test
npm run build
```

### Frontend Modules Included
- **Dashboard Home** — Total inspections, Fresh/Spoiled counts, Human-Review count, and recent inspection activity
- **Fruit Image Inspection** — Drag-and-drop / file picker with preview, optional batch linking, prediction + confidence bar, quality warnings, `NEEDS_HUMAN_REVIEW` vs. `APPROVED_AUTO` status, and scope limitation banner
- **Batch Management** — Register new produce batches (`POST /api/v1/batches`), filter existing lots, and launch batch-linked inspections
- **Inspection History** — Filter persisted inspections by batch and review status (`GET /api/v1/inspections`)
- **Analytics (Recharts)** — Fruit-wise distribution, Fresh vs. Spoiled classifications, and AI Auto-Approved vs. Human Review breakdowns computed strictly from backend data

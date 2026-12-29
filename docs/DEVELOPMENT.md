# MediShelf AI — Developer Guide

This document outlines local environment setup, repository layout, testing commands, and engineering conventions.

---

## 1. Development Principles

1. **Software-Only Prototype**: No IoT hardware or physical sensors required; images enter via upload or browser camera APIs.
2. **Separation of Concerns**:
   - **Computer Vision** produces closed-set visual hypotheses across 10 packaging classes.
   - **OCR + Retrieval** reads printed text and queries the SQLite FTS5 medicine catalogue.
   - **Deterministic Rules** check documented monograph limits (`COMPLIANT`, `OUTSIDE_DOCUMENTED_RANGE`, `INSUFFICIENT_DATA`).
   - **Simulation-Trained ML Risk Model** scores excursion severity rules separately and never overrides deterministic limits.
3. **No Fabricated Defaults or Metrics**: Missing storage bounds return `INSUFFICIENT_DATA`; conflicting or stale model artifacts are withheld by `backend/app/api/v1/metric_integrity.py`.

---

## 2. Repository Layout

```text
src/              TanStack Start frontend (routes, components, typed API client)
public/samples/   Sample packaging images used by the Scanner page
backend/app/      FastAPI gateway (api, schemas, services, ocr, models, database)
ml/               Training scripts, inference wrapper, datasets, checkpoints, artifacts
data/medicines/   25 curated monographs CSV + 27,326-record SQLite FTS5 knowledge base
tests/backend/    pytest suite
tools/            serve_api.py, verify_models.py, smoke_api.py, dataset/eval utilities
```

Import roots: `app.*` is rooted at `backend/`, and `ml.*` at the repository root (`pyproject.toml` and `tools/serve_api.py` configure both automatically).

---

## 3. Local Environment Setup

### Prerequisites

- Python 3.11+
- Node.js 20+ and npm

### Backend

```powershell
# Create and activate venv
python -m venv .venv
.venv\Scripts\Activate.ps1    # Linux/macOS: source .venv/bin/activate

# Install CPU PyTorch first (avoids multi-GB CUDA wheels)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements.txt

# One-time EasyOCR weights download (~100 MB; runtime uses download_enabled=False)
python -c "import easyocr; easyocr.Reader(['en'], gpu=False, download_enabled=True)"
```

> **scikit-learn pin**: `ml/artifacts/storage_risk/model.joblib` was fitted with `scikit-learn==1.9.0`. Stay on `1.9.x` to avoid version mismatch warnings/failures.

### Frontend

```bash
npm install
npm start          # starts backend (:8000) and frontend (:8080/3000) concurrently
```

Individual commands:

- `python tools/serve_api.py --no-reload` — FastAPI on `http://127.0.0.1:8000` (`/docs` Swagger UI).
- `npm run dev:web` — Vite dev server calling `VITE_API_BASE_URL` (default `http://127.0.0.1:8000`).

---

## 4. Verification Commands

```powershell
python -m pytest tests/backend -q   # full backend test suite
python tools/verify_models.py       # recompute metrics & fail (exit 1) on disagreement
python tools/verify_models.py --write-metrics  # regenerate test_metrics.json & confusion_matrix.json
python tools/smoke_api.py           # smoke test against a live backend
npm run typecheck                   # TypeScript strict check
npm run lint                        # ESLint + Prettier check
npm run build                       # Nitro/Vite production bundle
```

`tools/verify_models.py` records checkpoint SHA-256 hashes, dataset split counts, per-class metrics, and confusion matrices in `ml/artifacts/verification_report.json`.

---

## 5. Known Technical Notes

- **Database files**: Active SQLAlchemy DB defaults to `medishelf.db` (seeded from `data/medicines/medicines.csv`). Master FTS5 catalogue lives at `data/medicines/medicine_knowledge.db`. Legacy empty/duplicate `.db` files in `backend/` or root `dev.db` are unused artifacts noted in `ENGINEERING_AUDIT_REPORT.md`.
- **OCR Formats**: EasyOCR parses `EXP`/`EXPIRY`/`MM/YYYY` (normalized to `YYYY-MM`, never fabricating day `01` or `31`), `LOT`/`BATCH`/`B/N`, and dosage strengths (`500 mg`, `100 mg/5 mL`, `100 IU/mL`, etc.).
- **Session Storage**: Scan and excursion history in the UI lives in browser `sessionStorage` only.

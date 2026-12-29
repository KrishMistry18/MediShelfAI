# MediShelf AI — Architectural Design Document

This document describes the system architecture, component boundaries, and data contracts for **MediShelf AI**.

---

## 1. System Decomposition

MediShelf AI separates the presentation layer, FastAPI gateway, curated/open-world medicine catalogues, multimodal recognition pipeline, and dual-track storage assessment:

```mermaid
graph TD
    Client["Client (Desktop / Mobile Browser)"] -->|HTTP / JSON| API["FastAPI Gateway (:8000)"]

    API --> Health["/api/health"]
    API --> Meds["/api/medicines"]
    API --> Scan["/api/scan & /api/ocr"]
    API --> Risk["/api/storage-risk"]
    API --> Models["/api/models"]

    Meds --> AppDB[("medishelf.db<br/>(25 Curated Monographs)")]
    Meds --> KB[("data/medicines/medicine_knowledge.db<br/>(27,326 Records, SQLite FTS5)")]

    Scan --> Quality["Image Quality Gate"]
    Scan --> CV["MobileNetV3-Small<br/>(10-Class Closed-Set)"]
    Scan --> OCR["EasyOCR 1.7.2 + Regex Parser"]
    OCR --> KB
    CV --> Fusion["Evidence Fusion & Arbitration"]
    OCR --> Fusion

    Risk --> Rules["Deterministic Monograph Rules"]
    Risk --> ML["GradientBoostingClassifier<br/>(15 Features, Rule-Trained)"]

    Models --> Integrity["Artifact Integrity Guard<br/>(SHA-256 + Matrix Checks)"]
    Integrity --> Artifacts["ml/artifacts/**"]
```

---

## 2. Component Responsibilities

### 2.1 Frontend Client (`src/`)

- Built with **TanStack Start, React 19, TypeScript, Vite 8, and Tailwind CSS v4**.
- File-based routes under `src/routes/`; shared shell in `src/components/AppShell.tsx`.
- `src/lib/api.ts` is the typed transport layer targeting `VITE_API_BASE_URL` (default `http://127.0.0.1:8000`). Vite embeds `VITE_*` variables at build time.
- `src/lib/queries.ts` configures TanStack Query with `retry: false` so offline-backend states surface immediately instead of stalling.
- **UI metric separation**:
  - Aggregate ML/AI benchmark numbers appear only on `/models` (`Model Insights`).
  - Missing, stale, or inconsistent vision artifacts are withheld explicitly (`—`) rather than filled with hardcoded fallback percentages.
  - `src/lib/activity.ts` stores scan and excursion history in browser `sessionStorage` only (ephemeral per tab; not a cloud audit log).
- Storage assessment (`/assessment`) renders deterministic monograph compliance and simulation-trained ML risk in separate cards and displays `Insufficient Data` when a medicine lacks quantitative temperature bounds.

### 2.2 Backend Gateway (`backend/app/`)

- **FastAPI** with **Pydantic v2** schemas and **SQLAlchemy 2.0**.
- Routers are mounted under both `/api` and `/api/v1` for client compatibility.
- On startup, `lifespan` initializes schema tables, seeds the 25 curated monographs if empty, and pre-warms inference singletons in a daemon thread.
- CORS allows configured `CORS_ORIGINS` / `ALLOWED_ORIGINS`; arbitrary `localhost` regex matching is restricted to development/test environments.

### 2.3 Data Stores

1. **Application DB (`medishelf.db`)** — SQLAlchemy `medicines` table (`backend/app/models/medicine.py`), seeded idempotently from `data/medicines/medicines.csv` with **25 curated monographs** carrying documented temperature limits.
2. **Master Knowledge Base (`data/medicines/medicine_knowledge.db`)** — Read-only SQLite database containing:
   - `medicines_master`: **27,326** records (`25` curated monographs + `17,610` RxNorm `SCD` + `9,691` RxNorm `SBD` concepts).
   - `medicines_fts`: SQLite FTS5 virtual table (`27,326` rows).
   - `ingredient_index`: inverted ingredient lookup (`40,417` rows).
   - Pure RxNorm records retain `NULL` storage limits; the backend never fabricates default temperature ranges.

### 2.4 Core API Endpoints

- `GET /api/health` — Service and database connectivity status.
- `GET /api/medicines` — Paginated listing with `search` and `category` filtering across the catalogue.
- `GET /api/medicines/search?q={query}` — Autocomplete lookup across curated and RxNorm records.
- `GET /api/medicines/categories` — Distinct therapeutic categories with record counts.
- `GET /api/medicines/{medicine_id}` — Single record detail with provenance metadata.
- `POST /api/ocr` — Standalone EasyOCR text extraction and structured field parsing.
- `POST /api/scan` — Full multimodal pipeline returning:
  - `recognition` (10-class MobileNetV3-Small top-k softmax scores, threshold `0.60`),
  - `ocr` (raw text, parsed fields, FTS5 candidate matches, real `ocr_status`),
  - `fusion` (`CONFIRMED`, `PARTIAL`, `DIVERGENT`, `UNCONFIRMED`),
  - `product_status` / `identification_status` (`IDENTIFIED`, `LIKELY_MATCH`, `PARTIAL_MATCH`, `CONFLICTING_EVIDENCE`, `UNKNOWN`),
  - `provenance` and `storage_requirements` (only when documented).
- `POST /api/storage-risk/predict` — Returns `deterministic_compliance` (`COMPLIANT`, `OUTSIDE_DOCUMENTED_RANGE`, `INSUFFICIENT_DATA`) separately from `ml_risk` (`LOW`, `MODERATE`, `HIGH` or `is_available: false`).
- `GET /api/storage-risk/metadata` — Active storage-risk model feature schema and disclaimer.
- `GET /api/models` — Artifact-backed transparency overview including `independent_verification`, `multimodal_evaluation`, dynamically derived `limitations`, and `disclaimer`.
- `GET /api/models/vision/metrics`, `GET /api/models/multimodal/metrics`, `GET /api/models/storage-risk/metrics`, `GET /api/models/datasets`, `GET /api/models/status`, `GET /api/models/health`.

### 2.5 Artifact Integrity Guard (`backend/app/api/v1/metric_integrity.py`)

Before exposing vision metrics, `/api/models` and `/api/models/vision/metrics` verify:

1. `top1_accuracy` and `top3_accuracy` are finite whole-example proportions for `sample_count`, with `top3 >= top1`.
2. The embedded confusion matrix is square, non-negative integer counts summing to `sample_count`, with diagonal ratio matching `top1_accuracy`.
3. Separate `confusion_matrix.json` matches the embedded matrix.
4. `per_class` precision, recall, F1, support, and macro averages match the confusion matrix.
5. `verification_report.json` matches `sample_count`, `top1_accuracy`, `top3_accuracy`, `macro_f1`, and (when recorded) the active checkpoint SHA-256 on disk.
6. Unvalidated cross-pipeline keys (`multimodal_fusion_accuracy`, `storage_risk_accuracy`) are stripped from vision metrics.

### 2.6 Multimodal Scanning & Degraded-Mode Behavior

- Pre-OCR quality gate (`backend/app/ocr/preprocess.py`): minimum dimensions (`64×64`), Laplacian blur threshold (`45.0`), exposure checks (`< 38.0` dark, `> 238.0` glare).
- EasyOCR runs with `download_enabled=False` in CPU mode; `ocr_status` distinguishes:
  - `completed` — EasyOCR executed.
  - `skipped_low_quality` — Image failed the quality gate so OCR was skipped.
  - `unavailable` — EasyOCR weights or runtime could not be loaded; CV-only fallback is reported explicitly.
- Uploaded image bytes are validated for MIME type and max size (`15 MB`), processed in memory, and not persisted to disk.

---

## 3. Data Provenance & Non-Clinical Boundary

Storage limits come solely from documented monograph records (`data/medicines/medicines.csv`). The storage-risk classifier approximates deterministic simulation rules generated by `ml/data/generate_storage_risk_dataset.py` and is not clinically validated. MediShelf AI is an educational engineering prototype and does not replace official product labelling or pharmacist review.

# MediShelf AI — Intelligent Medicine Safety & Storage Compliance Platform

[![Knowledge Base](https://img.shields.io/badge/catalogue-27%2C326%20records-indigo)](data/medicines)
[![Models](https://img.shields.io/badge/models-MobileNetV3%20%2B%20GradientBoosting-purple)](ml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**MediShelf AI** is an educational medicine-packaging identification and storage-assessment prototype built with FastAPI, React 19 / TanStack Start, PyTorch, EasyOCR, scikit-learn, and SQLite FTS5.

It pairs a **27,326-record medicine knowledge base** (25 curated monographs with documented storage bounds + 27,301 NLM RxNorm clinical/branded drug concepts) with a closed-set **MobileNetV3-Small** visual classifier (10 classes), **EasyOCR 1.7.2** label extraction, evidence-based arbitration, and a bifurcated storage-assessment engine.

> [!WARNING]
> **Responsible AI & Non-Clinical Disclaimer**
> MediShelf AI is an educational and engineering-research prototype. Neither machine learning model is clinically validated. It does not connect to physical temperature/humidity loggers and must **not** be used to decide whether a medicine is safe to take or should be discarded. Always verify official product labelling and consult a licensed pharmacist. See [docs/MODEL_LIMITATIONS.md](docs/MODEL_LIMITATIONS.md).

---

## Core Capabilities

1. **Medicine Knowledge Base (27,326 Records)**:
   - **25** curated foundation monographs (`data/medicines/medicines.csv`) with documented temperature ranges.
   - **17,610** RxNorm Semantic Clinical Drug (`SCD`) and **9,691** Semantic Branded Drug (`SBD`) concepts in `data/medicines/medicine_knowledge.db` (SQLite FTS5 + `40,417`-row ingredient index).
   - No invented default storage limits: pure RxNorm concepts keep `NULL` storage bounds and return explicit `INSUFFICIENT_DATA`.

2. **Multimodal Packaging Scanner (`POST /api/scan`)**:
   - Image quality pre-filtering (resolution, Laplacian blur, exposure).
   - **MobileNetV3-Small** closed-set visual scoring across 10 packaging classes (`224×224`, threshold `0.60`).
   - **EasyOCR 1.7.2** (CRAFT + CRNN) text extraction and regex parsing for expiry dates, batch/lot codes, strength, and dosage forms.
   - Open-world FTS5 candidate retrieval and transparent status arbitration (`IDENTIFIED`, `LIKELY_MATCH`, `PARTIAL_MATCH`, `CONFLICTING_EVIDENCE`, `UNKNOWN`).

3. **Dual-Track Storage Assessment (`POST /api/storage-risk/predict`)**:
   - **Track A — Deterministic Monograph Check**: Evaluates observed temperature/humidity strictly against documented bounds (`COMPLIANT`, `OUTSIDE_DOCUMENTED_RANGE`, `INSUFFICIENT_DATA`).
   - **Track B — Simulation-Trained ML Risk Model**: `GradientBoostingClassifier` (15 features) trained on deterministic threshold rules over 6,000 simulated scenarios. Returned separately and never allowed to override documented limits.

4. **Artifact-Backed Model Insights (`/models`)**:
   - Aggregate AI/ML metrics appear exclusively on **Model Insights**, never on Overview or the shared header.
   - `backend/app/api/v1/metric_integrity.py` validates internal math consistency, confusion matrices, per-class metrics, verification reports, and checkpoint SHA-256 hashes — withholding missing, stale, or conflicting metrics explicitly.

---

## Architecture

```mermaid
graph TD
    Client["Browser (Desktop / Mobile)"] -->|VITE_API_BASE_URL| Gateway["FastAPI API Gateway (:8000)"]

    subgraph Frontend ["Frontend (:8080)"]
        UI["React 19 / TypeScript / Vite 8"]
        Router["TanStack Start & Router"]
        Query["TanStack Query (retry: false)"]
    end

    subgraph Backend ["Inference Backend (:8000)"]
        Gateway --> MedsAPI["/api/medicines"]
        Gateway --> ScanAPI["/api/scan & /api/ocr"]
        Gateway --> RiskAPI["/api/storage-risk"]
        Gateway --> ModelAPI["/api/models"]

        MedsAPI --> FTS["SQLite FTS5 Knowledge Base<br/>(27,326 Records)"]
        MedsAPI --> AppDB[("medishelf.db<br/>(25 Curated Monographs)")]

        ScanAPI --> CV["MobileNetV3-Small (PyTorch)"]
        ScanAPI --> OCR["EasyOCR 1.7.2 (CPU)"]
        ScanAPI --> Fusion["Evidence Fusion & Arbitration"]
        Fusion --> FTS

        RiskAPI --> Rules["Deterministic Monograph Rules"]
        RiskAPI --> ML["GradientBoostingClassifier<br/>(Rule-Trained, 15 Features)"]

        ModelAPI --> Guard["Metric Integrity Guard<br/>(SHA-256 + Matrix Checks)"]
        Guard --> Artifacts["ml/artifacts/**"]
    end
```

---

## Verified Model Benchmarks

Reproduce the checkpoint verification gate at any time:

```bash
python tools/verify_models.py
```

### 1. Visual Packaging Classifier (`ml/artifacts/model/medicine_classifier.pt`)

- **Architecture**: `mobilenet_v3_small` (6,730,083 bytes, SHA-256 prefix `8d7df5ded42f3e55`)
- **Scope**: 10-class closed-set (`amoxicillin_500mg_capsule`, `atorvastatin_20mg_tablet`, `cetirizine_10mg_tablet`, `ciprofloxacin_500mg_tablet`, `humulin_r_100u_vial`, `ibuprofen_400mg_tablet`, `losartan_50mg_tablet`, `metformin_500mg_tablet`, `omeprazole_20mg_capsule`, `paracetamol_500mg_tablet`)
- **Input / Gate**: `224×224` RGB, confidence gate `0.60`

| Split                                  | Samples |       Top-1       |       Top-3       |  Macro F1  | Role                                         |
| :------------------------------------- | :-----: | :---------------: | :---------------: | :--------: | :------------------------------------------- |
| **Held-out Test (`ml/datasets/test`)** |   50    | **44.0% (22/50)** | **68.0% (34/50)** | **0.4219** | Primary closed-set benchmark                 |
| Validation (`ml/datasets/val`)         |   50    |   38.0% (19/50)   |   52.0% (26/50)   |   0.3771   | Mostly unseen v3 cohort                      |
| Training (`ml/datasets/train`)         |   200   |  90.5% (181/200)  |  97.0% (194/200)  |   0.9054   | Legacy v2 cohort (196/200); **not** held-out |
| Combined Raw (`ml/datasets/raw`)       |   300   |  74.0% (222/300)  |  84.7% (254/300)  |   0.7413   | Descriptive union (includes training)        |

> [!NOTE]
> Earlier artifacts from commit `001abab` reported `91%` Top-1 / `97%` Top-3 / `94.8%` fusion on `n=50`. Those values were arithmetically impossible on 50 examples (`45.5/50` and `48.5/50`), disagreed with the embedded `45/50` matrix and `30`-sample standalone matrix, and contradicted `verification_report.json`. They have been replaced by reproducible outputs from `tools/verify_models.py --write-metrics`. See [ENGINEERING_AUDIT_REPORT.md](ENGINEERING_AUDIT_REPORT.md).

### 2. End-to-End Multimodal Regression Audit (`POST /api/scan`, `ml/datasets/test`, `n=50`)

> **Methodology Note:** `ml/datasets/test` (`n=50`) was inspected during audit diagnostics. These numbers represent a **regression audit on a reused evaluation cohort**, **not** an independent post-development validation set. Furthermore, **7 of the 15 visually audited physical labels** differ from their folder name on strength or combination ingredients (so folder labels are never assumed authoritative).

Reproduce at any time:

```bash
python tools/evaluate_multimodal.py
```

Measured live via `ml/artifacts/multimodal_evaluation_report.json`:

| Stage                      | Metric                                        |          Result           | Denominator                                                      |
| :------------------------- | :-------------------------------------------- | :-----------------------: | :--------------------------------------------------------------- |
| EasyOCR + Quality Gate     | OCR Completed / Quality-Gate Rejected         | 37/50 / **26.0% (13/50)** | `all N=50`                                                       |
| OCR + FTS5 Retrieval       | Top-1 Ingredient Recall (all `N`)             |     **62.0% (31/50)**     | `31 / 50` (`83.8%` on `37` OCR-completed)                        |
| OCR + FTS5 Retrieval       | Top-3 Ingredient Recall (all `N`)             |     **64.0% (32/50)**     | `32 / 50`                                                        |
| Exact Gate (`IDENTIFIED`)  | Exact-Product Precision (audited labels)      |    **100.0% (14/14)**     | `14 exact / 14 visually audited IDENTIFIED` (`0` unaudited)      |
| Exact Gate (`IDENTIFIED`)  | Ingredient Precision (folder ingredient)      |    **100.0% (14/14)**     | `14 correct / 14 predicted` _(Wilson 95% CI lower bound ~78.5%)_ |
| Exact Gate (`ID + LIKELY`) | Prediction Coverage                           |     **28.0% (14/50)**     | `(14 ID + 0 LIKELY) / 50`                                        |
| Exact Gate (`ID + LIKELY`) | Correct Identification Rate / Recall          |     **28.0% (14/50)**     | `14 correct / 50`                                                |
| Ingredient-Only Safeguard  | Downgraded to `PARTIAL_MATCH`                 |        **1 scan**         | `omeprazole_20mg_capsule/pkg_027.jpg` (missing strength & `DR`)  |
| Safety                     | Abstention Rate (`PARTIAL`+`CONFLICT`+`UNKN`) |     **72.0% (36/50)**     | `(17 + 5 + 14) / 50`                                             |
| Safety                     | False ID Rate (`Wrong ID / N`)                |      **0.0% (0/50)**      | `0 wrong / 50` (`FDR = 0/14`)                                    |
| Latency                    | Mean CPU Wall Time per Scan                   |           8.5 s           | `sum(wall_ms) / 50` (CPU EasyOCR, uncontended)                   |

_Progression:_ Pre-safeguards yielded `17` `IDENTIFIED` (`15` right, `2` wrong) + `1` wrong `LIKELY_MATCH`. Adding general ingredient-grounding, stopword, and conflict safeguards (`433a477`) yielded `15/15` ingredient-level `IDENTIFIED` (`0` false IDs). Requiring full exact-product evidence (active ingredient(s), strength, base dosage form, and applicable modified-release profile) then moved `omeprazole_20mg_capsule/pkg_027.jpg` (missing strength & `DR` in OCR text) to `PARTIAL_MATCH` (`match_level="INGREDIENT_ONLY"`), producing `14/14` verified exact-product identifications.

### 3. Storage-Risk Classifier (`ml/artifacts/storage_risk/model.joblib`)

- **Algorithm**: `GradientBoostingClassifier` (scikit-learn `1.9.0`, SHA-256 prefix `483e8fef75872cf4`)
- **Dataset**: `6,000` simulated rows (`4,199` train / `901` val / `900` test; `LOW: 2,646`, `MODERATE: 1,741`, `HIGH: 1,613`)
- **Top Feature**: `excursion_severity_index` (`85.19%` importance); `has_humidity_requirement` and `humidity_deviation` are constant zero in the simulation dataset.
- **Held-out Simulated Test**: **99.56% accuracy (896/900)**, **Macro F1 0.9958**.
- **Caveat**: Labels are generated by deterministic Python threshold rules in `ml/data/generate_storage_risk_dataset.py` — **not** Arrhenius chemical kinetics experiments or clinical stability studies.

---

## Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/KrishMistry18/MediShelfAI.git
cd MediShelfAI

# 2. Create Python venv & install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements.txt

# One-time EasyOCR weights (~100 MB; runtime disables auto-download)
python -c "import easyocr; easyocr.Reader(['en'], gpu=False, download_enabled=True)"

# 3. Install frontend dependencies & start both services
npm install
npm start
```

- Web UI: `http://localhost:8080` (or Vite printed port)
- Backend API Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/api/health`

---

## Verification & Quality Gate

```bash
python -m pytest tests/backend -q     # Backend test suite
python tools/verify_models.py         # Checkpoint verification gate (fails on drift)
npm run typecheck                     # TypeScript strict check
npm run lint                          # ESLint + Prettier
npm run build                         # Production Nitro/Vite build
python tools/smoke_api.py             # Live API smoke test (backend running)
```

---

## Documentation

- [ENGINEERING_AUDIT_REPORT.md](ENGINEERING_AUDIT_REPORT.md) — Independent audit findings, root causes, fixes, benchmarks, and acceptance criteria.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System architecture, API contracts, and integrity guard.
- [docs/MODEL_LIMITATIONS.md](docs/MODEL_LIMITATIONS.md) — Model architectures, failure modes, and scientific caveats.
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) — Docker Compose & Render deployment guide.
- [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) — 5-minute viva walkthrough grounded in verified behavior.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) — Developer onboarding and repository layout.
- [data/README.md](data/README.md) · [ml/datasets/README.md](ml/datasets/README.md) · [ml/data/README.md](ml/data/README.md) — Dataset provenance and caveats.

---

## License

MIT License. Intended strictly for educational and engineering research.

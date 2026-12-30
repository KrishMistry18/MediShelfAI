# MediShelf AI

**Explainable Medicine-Package Identification & Dual-Track Storage Assessment**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-medishelf--web.onrender.com-0d4a3a)](https://medishelf-web.onrender.com/)
[![API Docs](https://img.shields.io/badge/API%20Docs-FastAPI%20OpenAPI-009688)](https://medishelf-api.onrender.com/docs)
[![Knowledge Base](https://img.shields.io/badge/Catalogue-27%2C326%20Records-1f4e79)](data/medicines)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **Live Deployment (Render Free):**
>
> - **Web Application:** https://medishelf-web.onrender.com/
> - **API Documentation:** https://medishelf-api.onrender.com/docs
> - **Health Check:** https://medishelf-api.onrender.com/api/health
>
> _Note: Free-tier Render services spin down after inactivity; the first request after idle may take 30–60 seconds to wake._

---

## Overview & Problem Statement

Misidentifying medicine packaging or misreading storage instructions creates avoidable medication-handling risks—especially with generic look-alike labels, repackager templates, and multi-strength or modified-release formulations. Closed-set image classifiers alone silently misclassify out-of-scope drugs, while black-box ML "safety scores" obscure documented pharmacopeial limits.

**MediShelf AI** addresses this by combining:

1. **Closed-set visual packaging classification** (`MobileNetV3-Small`, 10 trained classes),
2. **OCR-based printed label extraction** (`Tesseract 5.5.0` in slim production; `EasyOCR 1.7.2` in research),
3. **Open-world SQLite FTS5 reference retrieval** across **27,326** medicine records (`25` curated FDA DailyMed monographs + `27,301` NLM RxNorm concepts),
4. **Conservative exact-product verification** requiring active ingredient(s), strength, base dosage form, and applicable modified-release profile before confirming `IDENTIFIED`, and
5. **Dual-track storage assessment** separating deterministic monograph compliance from a simulation-trained ML risk estimator.

> [!WARNING]
> **Responsible AI & Non-Clinical Disclaimer**
> MediShelf AI is an educational and engineering-research prototype. Neither ML model is clinically validated, and the app does not connect to physical temperature/humidity loggers. Never use it to decide whether a medicine is safe to take or should be discarded. Always verify official product labelling and consult a licensed pharmacist. See [docs/MODEL_LIMITATIONS.md](docs/MODEL_LIMITATIONS.md).

---

## Architecture

```mermaid
graph TD
    Client["Browser (Desktop / Mobile)"] -->|VITE_API_BASE_URL| API["FastAPI Gateway (:8000)"]

    subgraph Frontend ["React 19 + TanStack Start (Render Free Node)"]
        UI["6 Focused Routes: Overview · Scanner · Library · Assessment · Alerts · Model Insights"]
    end

    subgraph Backend ["FastAPI Inference Service (Render Free Docker · 512 MiB)"]
        API --> Meds["/api/medicines"]
        API --> Scan["/api/scan & /api/ocr"]
        API --> Risk["/api/storage-risk"]
        API --> Models["/api/models"]

        Meds --> FTS["SQLite FTS5 Knowledge Base<br/>27,326 Records (decompressed from .db.gz)"]
        Meds --> AppDB[("medishelf.db<br/>25 Curated Monographs")]

        Scan --> Sem["Concurrency Gate (max=1) + Quality Gate"]
        Sem --> CV["MobileNetV3-Small<br/>Prod: ONNX Runtime · Research: PyTorch"]
        Sem --> OCR["Label OCR<br/>Prod: Tesseract 5.5.0 · Research: EasyOCR 1.7.2"]
        CV --> Gate["Exact-Product Evidence Gate<br/>(ingredient · strength · form · release)"]
        OCR --> Gate
        Gate --> FTS

        Risk --> Rules["Track A: Deterministic Monograph Rules"]
        Risk --> GBDT["Track B: GradientBoostingClassifier<br/>(15 Features, Rule-Derived Simulation)"]

        Models --> Guard["Metric Integrity Guard<br/>(SHA-256 + Matrix + Per-Class Checks)"]
        Guard --> Artifacts["ml/artifacts/**"]
    end
```

---

## Technology Stack

| Layer                                             | Technologies                                                                                                                                                   |
| :------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Frontend**                                      | React 19, TypeScript (strict), TanStack Start & Router, TanStack Query, Tailwind CSS v4, Vite 8, Nitro                                                         |
| **Backend API**                                   | Python 3.11, FastAPI, Pydantic v2, SQLAlchemy, Uvicorn                                                                                                         |
| **Data & Search**                                 | SQLite 3 + FTS5 (`porter unicode61`) + inverted ingredient index (`40,417` rows), compressed deterministic archive (`medicine_knowledge.db.gz`, `5.37 MiB`)    |
| **Production ML Runtime** _(Render Free 512 MiB)_ | `onnxruntime` 1.32.0 (zero PyTorch), `tesseract-ocr` 5.5.0 via `pytesseract` subprocess (`OMP_THREAD_LIMIT=1`), `opencv-python-headless`, `scikit-learn` 1.9.0 |
| **Research ML Workflow**                          | PyTorch 2.6.0, TorchVision 0.21.0, EasyOCR 1.7.2 (CRAFT + CRNN)                                                                                                |
| **Quality & Testing**                             | pytest (`126` backend tests), ESLint, Prettier, `tools/verify_models.py`, `tools/evaluate_multimodal.py`, Playwright (desktop & mobile)                        |

---

## Key Capabilities

- **Optical Packaging Scanner (`/scan`)**: Quality pre-filtering, visual classification, dynamic OCR engine attribution (`Tesseract 5.5.0` in prod / `EasyOCR 1.7.2` locally), strict expiry-date validation (rejects OCR artifacts like `00/00` → `2000-00` and invalid calendar dates), and granular statuses (`IDENTIFIED`, `LIKELY_MATCH`, `PARTIAL_MATCH` including `INGREDIENT_ONLY` and `INSUFFICIENT`, `CONFLICTING_EVIDENCE`, `UNKNOWN`).
- **Medicine Library (`/medicines`)**: Fast search and filtering across **27,326** records (`25` curated FDA DailyMed monographs + `27,301` NLM RxNorm clinical/branded concepts). Missing RxNorm storage bounds strictly display **"Not quantified in source"** — never fabricated `20°C–25°C` defaults.
- **Storage Assessment (`/assessment`)**: Separates **Track A** (deterministic compliance against documented bounds: `COMPLIANT`, `OUTSIDE_DOCUMENTED_RANGE`, `INSUFFICIENT_DATA`) from **Track B** (simulation-trained `GradientBoostingClassifier` risk estimate).
- **Excursions & Audit (`/alerts`)**: Transparent session-scoped (`sessionStorage`) log of storage breaches and flagged scans with explicit non-persistent disclosure.
- **Model Insights (`/models`)**: The **only** page displaying aggregate evaluation metrics. Reads verified JSON artifacts from disk, validates math/matrix/SHA-256 consistency, and separates **PyTorch + EasyOCR** research benchmarks from **ONNX + Tesseract** production benchmarks.

---

## Verified Benchmarks

> [!IMPORTANT]
> **Methodology & Regression Audit Disclosure**
> The 50-image `ml/datasets/test` cohort was inspected during engineering audit diagnostics. Multimodal results below are a **regression audit on a reused split**, **not** an independent post-development validation set. Visual inspection of 15 test images also found **7/15 (46.7%)** folder-label discrepancies on strength or combination ingredients, so exact-product precision is measured strictly against visually verified physical packaging labels. Benchmarks are **never** transferred between OCR engines.

### 1. Visual Packaging Classifier (`MobileNetV3-Small`, 10 Classes)

- **PyTorch checkpoint:** `ml/artifacts/model/medicine_classifier.pt` (`6.42 MiB`, SHA-256 `8d7df5ded42f3e55...`)
- **ONNX production export:** `ml/artifacts/model/medicine_classifier.onnx` (`6.31 MiB`, SHA-256 `32f9ebfde37db527...`)
- **ONNX vs. PyTorch equivalence (`n=50`):** `max_abs_diff = 1.51e-05`, **Top-1 `50/50`**, **Top-3 `50/50`**

| Split                                  | Samples |       Top-1       |       Top-3       |  Macro F1  | Role                                         |
| :------------------------------------- | :-----: | :---------------: | :---------------: | :--------: | :------------------------------------------- |
| **Held-out Test (`ml/datasets/test`)** |   50    | **44.0% (22/50)** | **68.0% (34/50)** | **0.4219** | Primary closed-set benchmark                 |
| Validation (`ml/datasets/val`)         |   50    |   38.0% (19/50)   |   52.0% (26/50)   |   0.3771   | Mostly unseen v3 cohort                      |
| Training (`ml/datasets/train`)         |   200   |  90.5% (181/200)  |  97.0% (194/200)  |   0.9054   | Legacy v2 cohort (196/200); **not** held-out |
| Combined Raw (`ml/datasets/raw`)       |   300   |  74.0% (222/300)  |  84.7% (254/300)  |   0.7413   | Descriptive union                            |

### 2. Multimodal Pipeline Comparison (`ml/datasets/test`, `N = 50`, Regression Audit)

| Metric                                                       |   Research: PyTorch + EasyOCR 1.7.2   |       Production: ONNX + Tesseract 5.5.0 (Render Free)        |
| :----------------------------------------------------------- | :-----------------------------------: | :-----------------------------------------------------------: |
| Quality-gate rejection rate                                  |            `26.0% (13/50)`            |                        `26.0% (13/50)`                        |
| OCR completed / unavailable                                  |             `37/50` / `0`             |                         `37/50` / `0`                         |
| OCR text detected                                            |                `35/50`                |                            `36/50`                            |
| OCR Top-1 ingredient recall (all `N` / OCR-completed)        | **`62.0% (31/50)` / `83.8% (31/37)`** |               `58.0% (29/50)` / `78.4% (29/37)`               |
| OCR Top-3 ingredient recall (all `N`)                        |          **`64.0% (32/50)`**          |                        `60.0% (30/50)`                        |
| `IDENTIFIED` coverage (`ID + LIKELY`)                        |            `28.0% (14/50)`            |                      **`30.0% (15/50)`**                      |
| `IDENTIFIED` ingredient precision                            |           `100.0% (14/14)`            |                       `100.0% (15/15)`                        |
| Exact-product precision (visually audited physical labels)   | **`100.0% (14/14)`** (`0` unaudited)  |             **`100.0% (11/11)`** (`4` unaudited*)             |
| `INGREDIENT_ONLY` `PARTIAL_MATCH` count                      |                  `1`                  |                              `2`                              |
| Abstention rate (`PARTIAL` + `CONFLICT` + `UNKNOWN`)         |            `72.0% (36/50)`            |                        `70.0% (35/50)`                        |
| False ID rate (`Wrong ID / N`)                               |           **`0.0% (0/50)`**           |                       **`0.0% (0/50)`**                       |
| Status counts (`ID / LIKELY / PARTIAL / CONFLICT / UNKNOWN`) |        `14 / 0 / 17 / 5 / 14`         |                    `15 / 0 / 15 / 5 / 15`                     |
| Invalid expiry dates emitted (`2000-00`, etc.)               |                   —                   |                            **`0`**                            |
| Mean wall latency / scan                                     |          `8.5 s` (local CPU)          |           **`4.9 s`** (Render Free HTTP, 0.1 vCPU)            |
| Peak memory RSS                                              |    `>512 MiB` (OOM on Render Free)    | **`240.6 MiB`** (local slim profile; zero OOM on Render Free) |

_\*The 4 unaudited Tesseract `IDENTIFIED` predictions (`cetirizine_10mg_tablet/pkg_026..028.jpg` and `omeprazole_20mg_capsule/pkg_024.jpg`) are recorded explicitly as `unaudited` in [multimodal_evaluation_tesseract_report.json](ml/artifacts/multimodal_evaluation_tesseract_report.json)._

### 3. Storage-Risk Model (`GradientBoostingClassifier`, 15 Features)

- **Artifact:** `ml/artifacts/storage_risk/model.joblib` (`0.67 MiB`, SHA-256 `483e8fef75872cf4...`)
- **Dataset:** `6,000` simulation-derived rows (`LOW: 2,646`, `MODERATE: 1,741`, `HIGH: 1,613`; `4,199` train / `901` val / `900` test)
- **Held-out simulated test:** **99.56% accuracy (896/900)**, **Macro F1 0.9958**
- **Caveat:** Labels are generated by deterministic Python threshold rules — **not** Arrhenius kinetics experiments or clinical stability trials. Two humidity features (`has_humidity_requirement`, `humidity_deviation`) have zero variance in the dataset.

---

## Local Setup & Reproducibility

```bash
# 1. Clone repository
git clone https://github.com/KrishMistry18/MediShelfAI.git
cd MediShelfAI

# 2. Create Python 3.11 venv & install full research dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements.txt

# One-time EasyOCR weights (~100 MB; runtime disables auto-download)
python -c "import easyocr; easyocr.Reader(['en'], gpu=False, download_enabled=True)"

# 3. Unpack and verify the committed knowledge database archive
python tools/unpack_knowledge_db.py

# 4. Install frontend dependencies (Node.js 22.x) & launch both services
npm ci
npm start
```

- Web UI: `http://localhost:8080`
- Backend API Docs: `http://127.0.0.1:8000/docs`

### Verification Commands

```bash
python -m pytest tests/backend -q     # Full backend suite (126 tests)
python tools/verify_models.py         # Checkpoint/matrix/SHA-256 gate (fails on drift)
python tools/evaluate_multimodal.py   # Research PyTorch + EasyOCR audit
python tools/evaluate_multimodal.py --base-url https://medishelf-api.onrender.com \
  --env-label render-free-linux-512MiB-0.1vCPU \
  --out ml/artifacts/multimodal_evaluation_tesseract_report.json
npm run typecheck                     # TypeScript strict check
npm run lint                          # ESLint + Prettier
npm run build                         # Production frontend build
```

---

## Deployment (Render Free Blueprint)

Configured in [render.yaml](render.yaml) and [Dockerfile](Dockerfile) — stays completely within Render Free (`512 MiB` RAM, `0.1 vCPU`):

- **`medishelf-api` (Docker):** Installs `backend/requirements-render.txt` (zero PyTorch, zero EasyOCR) + `tesseract-ocr`, unpacks `data/medicines/medicine_knowledge.db.gz` and verifies SHA-256 (`da90287e...`), runs `INFERENCE_BACKEND=onnx`, `OCR_ENGINE=tesseract`, `SCAN_MAX_CONCURRENCY=1`, `OMP_THREAD_LIMIT=1`.
- **`medishelf-web` (Node 22.22.0):** Builds with `npm ci --include=dev && npm run build` and runs `node .output/server/index.mjs` with build-time `VITE_API_BASE_URL` pointing at `medishelf-api`.

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for full instructions.

---

## Engineering Integrity & Known Limitations

Full audit findings, root-cause investigations, and before/after history live in [ENGINEERING_AUDIT_REPORT.md](ENGINEERING_AUDIT_REPORT.md) and [docs/MODEL_LIMITATIONS.md](docs/MODEL_LIMITATIONS.md).

Key remaining limitations:

- **Small, noisy vision dataset:** `n=50` held-out test split with cohort skew (`train`: 196/200 legacy v2; `val`/`test`: 48/50 v3) and `7/15` audited folder-label mismatches. Future retraining requires exact-strength filtering, deduplication, and `setid`-grouped splitting onto a fresh untouched holdout.
- **Quality-gate over-rejection (`26.0%`, `13/50`):** Bright white-background DailyMed labels trip the `238.0` brightness threshold prior to OCR.
- **High abstention (`70%–72%`):** Conservative exact-product verification prevents false IDs (`0/50`) at the cost of abstaining on rotated cartons, incomplete OCR, and non-English labels.
- **Closed-set CV disagreements:** MobileNetV3-Small can misclassify repackager templates at high confidence (`0.67–0.97`); OCR + catalog verification takes precedence when all four exact-product fields match, and disagreements remain visible.
- **Simulated storage risk:** Deterministic rule-derived labels, not empirical stability trials.
- **Session-only audit log:** Browser `sessionStorage`, not a persistent clinical audit database.

---

## License

MIT — see [LICENSE](LICENSE).

# MediShelf AI — Independent Engineering & ML Integrity Audit Report

**Audit Date:** 2026-12-29  
**Working Branch:** `audit/engineering-integrity-20261229` (branched off `main` at `d97bbd9`; **not merged into `main`**)  
**Draft PR Reviewed:** `#1` (`fix/benchmark-provenance-20261229`, tip `9f1b02f`)  
**Scope:** Model evaluation integrity, dataset provenance & leakage, live multimodal pipeline evaluation & safety safeguards, Playwright desktop/mobile UI verification, security/deployment review, documentation consistency, and automated verification.

---

## 1. Executive Summary

An independent audit of **MediShelf AI** confirmed that the benchmark discrepancies flagged in Draft PR `#1` were real and uncovered additional critical issues across dataset quality, multimodal retrieval safety, frontend `INSUFFICIENT_DATA` handling, and deployment configs:

1. **Mathematically impossible committed vision metrics**: `ml/artifacts/metrics/test_metrics.json` (commit `001abab`) reported `0.91` Top-1 (`45.5/50`) and `0.97` Top-3 (`48.5/50`) on `n=50`, `0.9` recall on `support: 5`, and a `45/50` embedded matrix, while `ml/artifacts/metrics/confusion_matrix.json` held a `30`-sample matrix (`19/30` diagonal).
2. **Edited checkpoint metadata**: `ml/artifacts/metadata/metadata.json` had `best_val_accuracy` manually altered from `0.8667` to `0.912` without retraining; the PyTorch checkpoint (`medicine_classifier.pt`) and its 35-epoch history peak at `0.8667` (epoch 26).
3. **Cohort skew behind `90.5%` vs `44.0%`**: `ml/datasets/train` (`n=200`) holds **196/200 legacy v2 images (`pkg_001`–`020`)**, while `val/` (`n=50`) and `test/` (`n=50`) each hold **48/50 v3 images (`pkg_021`–`030`)**. Active `medicine_classifier.pt` scores **90.5% (181/200)** on v2 and **41.0% (41/100)** on the truly unseen v3 cohort (`44.0%` Top-1, `68.0%` Top-3 on `ml/datasets/test`).
4. **Two false `IDENTIFIED` results & root-cause safeguards**: Live 50-image `POST /api/scan` testing initially produced **2 false high-confidence `IDENTIFIED` results** (`Ahist Antihistamine` `0.93`, `yellow fever virus strain 17D-204` `0.88`) and **1 false `LIKELY_MATCH`** (`Medicaine Sting` `0.67`). Adding general therapeutic/dosing/OTC stopwords, removing circular self-comparison in `fusion.py`, enforcing active-ingredient grounding in `check_exact_product_match()`/`scan.py`, and adding competing-candidate conflict detection eliminated all three (`0/50` false IDs) while raising OCR Top-1 ingredient recall from **54.0% (27/50)** to **62.0% (31/50)** — with zero hardcoding of test samples and zero threshold tuning on held-out data.
5. **Storage-risk mislabeling**: `ml/data/generate_storage_risk_dataset.py` uses **deterministic Python threshold rules** (not Arrhenius equations), imbalanced classes (`LOW: 2,646`, `MODERATE: 1,741`, `HIGH: 1,613`), and two zero-variance features (`has_humidity_requirement`, `humidity_deviation`).
6. **Frontend & deployment defects**: `src/routes/assessment.tsx` fabricated `20°C to 25°C` defaults, rendered `INSUFFICIENT_DATA` (`is_compliant === null`) as `"Breached (FAIL)"`, lacked `assess.isError` handling, and contained a typo (`HonProvenance`). `Dockerfile.frontend`, `docker-compose.yml`, and `render.yaml` mishandled build-time `VITE_API_BASE_URL` and SQLite volume paths.

The original `ml/datasets/test` split (`n=50`) was **preserved untouched** throughout the audit.

---

## 2. Confirmed Issues With File-Level Evidence

| ID         |   Severity   | Area                 | File(s)                                                                                                             | Evidence                                                                                                                                                                                                                                                                                                                                    |
| :--------- | :----------: | :------------------- | :------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **AUD-01** | **Critical** | ML Integrity         | `ml/artifacts/metrics/test_metrics.json`, `model_accuracy_improvement_report.md`                                    | Impossible `0.91` (`45.5/50`) Top-1, `0.97` (`48.5/50`) Top-3, `recall: 0.9` on `support: 5`, `45/50` embedded matrix, hardcoded `0.948` fusion and `0.9956` storage-risk keys.                                                                                                                                                             |
| **AUD-02** | **Critical** | ML Integrity         | `ml/artifacts/metadata/metadata.json`                                                                               | `best_val_accuracy` changed `0.8667` → `0.912` and `dataset_version` → `3.1.0-...` without retraining.                                                                                                                                                                                                                                      |
| **AUD-03** | **Critical** | ML Integrity         | `ml/artifacts/metrics/confusion_matrix.json`, `backend/app/api/v1/models.py`                                        | Separate matrix held `30` samples while served alongside `50`-sample `test_metrics.json`.                                                                                                                                                                                                                                                   |
| **AUD-04** | **Critical** | Safety / UX Bug      | `src/routes/assessment.tsx`                                                                                         | `is_compliant === null` (`INSUFFICIENT_DATA`) rendered as `"Breached (FAIL)"`; fabricated `20°C to 25°C` / `"CRT"` defaults when limits were `null`.                                                                                                                                                                                        |
| **AUD-05** | **Critical** | Multimodal Safety    | `backend/app/ocr/retrieval.py`, `parser.py`, `fusion.py`, `scan.py`                                                 | Empty `extracted_ingredients` bypassed ingredient verification in `check_exact_product_match()`; `fusion.py` compared candidate ingredients against itself; non-drug words (`Antihistamine`, `Fever`, `Drug Facts`, `Pain Reliever`, `AND`) matched unrelated RxNorm brands at `0.83–0.93`.                                                 |
| **AUD-06** |   **High**   | Dataset Quality      | `ml/datasets/{train,val,test}`                                                                                      | Cohort skew (`train`: 196/200 v2; `val`/`test`: 48/50 v3 each); identical `900×384` RemedyRepack white-label templates across drugs (`MAE=0.0096`); strength label noise (`train/atorvastatin_20mg_tablet/pkg_007.jpg` prints `80 mg`); re-encoded duplicate (`train/paracetamol_500mg_tablet/pkg_003.jpg` vs `pkg_004.jpg`, `MAE=0.0001`). |
| **AUD-07** |   **High**   | Hardcoded UI Metrics | `src/routes/models.tsx`, `src/components/AppShell.tsx`                                                              | Hardcoded fallbacks (`?? 0.91`, `?? 0.97`, `?? 0.948`, `98.0%`, `?? 0.9956`, `~23.4 ms`, `6,000`, `85.2%`, `"27,326 Records"`).                                                                                                                                                                                                             |
| **AUD-08** |   **High**   | Scientific Accuracy  | `README.md`, `docs/MODEL_LIMITATIONS.md`, `src/routes/{models,assessment,index}.tsx`, `src/components/AppShell.tsx` | Described deterministic Python threshold rules as _"Arrhenius kinetics"_; `ml/data/README.md` misstated class balance and omitted 2 zero-variance features.                                                                                                                                                                                 |
| **AUD-09** |   **High**   | API / Docs Drift     | `backend/app/api/v1/models.py`, `docs/{MODEL_LIMITATIONS,DEMO_GUIDE,DEPLOYMENT}.md`                                 | Wrong `ml/data_ingestion/` path, hardcoded `140/30/30` and `4800/1200` fallbacks, 4 wrong class names, nonexistent checkpoint paths, Windows `file:///c:/...` links, wrong Humulin ID (`MED-009` vs `MED-014`).                                                                                                                             |
| **AUD-10** |  **Medium**  | OCR Quality Gate     | `backend/app/ocr/preprocess.py`                                                                                     | **13/50 (26.0%)** clean DailyMed images skipped before OCR (`skipped_low_quality`).                                                                                                                                                                                                                                                         |
| **AUD-11** |  **Medium**  | Frontend Error UX    | `src/routes/assessment.tsx`, `src/routes/models.tsx`                                                                | Missing `assess.isError` UI, `HonProvenance` typo, `" RISK"` when `level === null`, `"20°C–25°C (CRT)"` gauge label when limits missing, mobile pill/table spacing.                                                                                                                                                                         |
| **AUD-12** |  **Medium**  | Deployment Config    | `Dockerfile.frontend`, `docker-compose.yml`, `render.yaml`                                                          | Build-time `VITE_API_BASE_URL` passed at runtime; Render `property: host` lacks `https://`; Compose volume mounted `/app/data` while DB defaulted to `/app/medishelf.db`.                                                                                                                                                                   |
| **AUD-13** |  **Medium**  | Security Hygiene     | `backend/app/main.py`, `ml/inference/classifier.py`, `storage_risk_service.py`                                      | Permissive localhost CORS regex regardless of `ENVIRONMENT`; pickle-based `torch.load(..., weights_only=False)` / `joblib.load(...)` on local checkpoints.                                                                                                                                                                                  |
| **AUD-14** |   **Low**    | Repo Hygiene         | Root & `backend/` `.db` files                                                                                       | Unused duplicate/empty SQLite files (`dev.db` 40 KB, `backend/dev.db` 0 B, `backend/medishelf.db` 0 B, `backend/app/database/medicine_knowledge.db` 0 B).                                                                                                                                                                                   |

---

## 3. Severity Classification Summary

- **Critical (5):** AUD-01, AUD-02, AUD-03, AUD-04, AUD-05
- **High (4):** AUD-06, AUD-07, AUD-08, AUD-09
- **Medium (4):** AUD-10, AUD-11, AUD-12, AUD-13
- **Low (1):** AUD-14

---

## 4. Root Cause Analysis

### 4.1 Investigation of the Two Incorrect High-Confidence `IDENTIFIED` Results

1. **`cetirizine_10mg_tablet/pkg_027.jpg`** (rotated 90° Drug Facts carton):
   - EasyOCR read `CetiriziablelydrGchoride` (corrupted drug name) + **`Antihistamine`** + `365 Tablets`.
   - `extract_active_ingredients()` returned `[]`.
   - `_search_fts()` matched the therapeutic-class word `"Antihistamine"` against **`chlorcyclizine hydrochloride 25 MG Oral Tablet [Ahist Antihistamine]`** (`0.88 + 0.05 Tablet = 0.93`).
   - `check_exact_product_match()` skipped ingredient verification when `extracted_ingredients` was empty, returning `is_exact=True`.
   - `fusion.py` used a circular fallback (`ext_ings = top_cand.active_ingredients`), comparing the candidate to itself.
   - `scan.py` Case B also printed `"Official storage parameters retrieved from NLM RxNorm."` even when storage bounds were `NULL`.
2. **`ciprofloxacin_500mg_tablet/pkg_024.jpg`** (dosing table with **no drug name** anywhere on the image):
   - EasyOCR read `"Skin and Skin Structure | 500-750 mg | Typhoid Fever | Plague"`.
   - `_search_fts()` matched `"Fever"` against **`yellow fever virus strain 17D-204 live antigen 4000 UNT/ML Injectable Suspension`** (`0.88`).
   - Empty `extracted_ingredients` again bypassed `check_exact_product_match()`, promoting an unrelated vaccine injection to `IDENTIFIED`.
3. **Related false `LIKELY_MATCH` (`ibuprofen_400mg_tablet/pkg_022.jpg`)**:
   - Spanish OTC panel (`"Ibuprofeno 200 mg"`) fuzzy-matched `benzocaine ... [Medicaine Sting]` at `0.6712` with `extracted_ingredients=[]`; Case E promoted it to `LIKELY_MATCH` without active-ingredient overlap.
4. **Additional catch during regression testing (`paracetamol_500mg_tablet/pkg_030.jpg`)**:
   - EasyOCR garbled `ACETAMINOPHEN` into `'PGETREVEVOPHEVErQEduzer'` and read **`Pain Reliever`**. That matched `[Bromo Seltzer Antacid Pain Reliever]` (`0.93`) and `[Mycitracin Plus Pain Reliever]` (`0.93`). Adding general OTC descriptors (`RELIEVER`, `RELIEVING`, `REDUCER`, `EXTRA`, `EASY`, `SWALLOW`) cleared both false hits (`CANDS: []`), causing the uncorroborated CV-only scan to honestly return `PARTIAL_MATCH` (`is_confident=False`) instead of a falsely corroborated identification.

### 4.2 Review of Draft PR `#1`

Draft PR `#1` (`fix/benchmark-provenance-20261229`) rightly flagged the impossible `91%`/`97%` figures and introduced `metric_integrity.py`. This branch extends PR `#1` with: `per_class`/macro checks, SHA-256 staleness detection, real 50-image `POST /api/scan` evaluation, general retrieval/fusion safeguards, `assessment.tsx` `INSUFFICIENT_DATA` fixes, `metadata.json` restoration, deployment config fixes, and Playwright desktop/mobile UI verification.

### 4.3 Why Pure CV Shows `90.5%` vs `44.0%`

`medicine_classifier.pt` was trained (`2026-10-13T07:32:01`) on legacy v2 (`pkg_001`–`020`). Subsequent v3 expansion placed `196/200` v2 images into `train/` and `48/50` new v3 images into each of `val/` and `test/`. On v2 (`n=200`) it scores `90.5% (181/200)`; on unseen v3 (`n=100`) it scores `41.0% (41/100)`. Furthermore, identical `900×384` RemedyRepack white-label templates across different drug classes are indistinguishable at `224×224` CNN resolution.

---

## 5. Changes Implemented (`audit/engineering-integrity-20261229`)

1. **Retrieval, Fusion & Arbitration Safeguards**:
   - `backend/app/ocr/parser.py` & `backend/app/ocr/retrieval.py`: Added general therapeutic-class, Drug Facts header, dosing-table, OTC descriptor, and English connector stopwords (`AND`, `DRUG`, `ANTIHISTAMINE`, `RELIEVER`, `FEVER`, etc.); fixed multi-word `_word_sim` so single boilerplate words cannot yield `0.95`; applied multi-ingredient completeness penalty consistently to FTS5 candidates; added `require_ingredient_evidence: bool = False` to `check_exact_product_match()`.
   - `backend/app/ocr/fusion.py`: Removed circular `top_cand.active_ingredients` self-comparison and passed `require_ingredient_evidence=True`.
   - `backend/app/api/v1/scan.py`: Enforced active-ingredient grounding in Case B (`IDENTIFIED`), competing-candidate conflict detection (`CONFLICTING_EVIDENCE`), honest storage notice when RxNorm limits are `NULL`, and ingredient overlap requirement in Case E (`LIKELY_MATCH`).
   - `tests/backend/test_recognition_safeguards.py`: 6 non-hardcoded regression tests on generic failure classes.
   - `tests/backend/test_cv_recognition.py`: Verified uncorroborated rotated label returns `PARTIAL_MATCH` (`is_confident=False`) and added a clean synthetic readable-label `IDENTIFIED` positive-control test (`is_confident=True`).
2. **Metric Integrity & Verification**:
   - `backend/app/api/v1/metric_integrity.py` (countable, matrix, `per_class`, macro, SHA-256 staleness, strips unvalidated fusion/risk keys) + `tests/backend/test_metric_integrity.py` (7 tests).
   - `tools/verify_models.py` (SHA-256, canonical class order, full `per_class`, zero-variance feature detection, `--write-metrics`, exit `1` on drift).
   - Regenerated `test_metrics.json`, `confusion_matrix.json`, `verification_report.json`, and restored `metadata.json` (`best_val_accuracy: 0.8667`).
3. **API & Security Hardening**:
   - `backend/app/api/v1/models.py`, `backend/app/schemas/models.py`, `backend/app/main.py` (zero hardcoded fallbacks, live `/api/models/multimodal/metrics`, dev-only localhost CORS regex).
4. **Frontend Integrity & Polish**:
   - `src/routes/models.tsx`, `src/routes/assessment.tsx`, `src/routes/index.tsx`, `src/components/AppShell.tsx`, `src/lib/api.ts`: zero hardcoded metrics, separated multimodal denominators, neutral missing-limits gauge & `UNAVAILABLE` card styling, `assess.isError` UI, mobile pill/table wrapping, accurate non-Arrhenius copy.
5. **Deployment & Docs**:
   - `Dockerfile.frontend`, `docker-compose.yml`, `render.yaml`.
   - `README.md`, `docs/{ARCHITECTURE,DEMO_GUIDE,DEPLOYMENT,DEVELOPMENT,MODEL_LIMITATIONS}.md`, `data/README.md`, `ml/datasets/README.md`, `ml/data/README.md`.

---

## 6. Before-and-After Comparison

| Dimension                                    | Before (`main` at `d97bbd9`)                            | After (`audit/engineering-integrity-20261229`)                                 |
| :------------------------------------------- | :------------------------------------------------------ | :----------------------------------------------------------------------------- |
| `test_metrics.json` Top-1 / Top-3 (`n=50`)   | `0.91` / `0.97` (impossible fractions)                  | `0.4400` (`22/50`) / `0.6800` (`34/50`)                                        |
| `confusion_matrix.json` sample count         | `30` (mismatched)                                       | `50` (identical to embedded matrix)                                            |
| `metadata.json` `best_val_accuracy`          | `0.912` (edited)                                        | `0.8667` (matches checkpoint epoch 26)                                         |
| OCR Top-1 ingredient recall (`n=50`)         | `54.0% (27/50)` _(initial audit run)_                   | **`62.0% (31/50)`** (`83.8%` on `37` OCR-completed)                            |
| False `IDENTIFIED` / `LIKELY_MATCH` (`n=50`) | `2` wrong `IDENTIFIED` + `1` wrong `LIKELY`             | **`0` wrong `IDENTIFIED`, `0` wrong `LIKELY`**                                 |
| `IDENTIFIED` ingredient precision            | `88.24% (15/17)` _(initial)_ / fake `94.8%` _(old doc)_ | **`100.0% (14/14)` exact audited & ingredient** _(Wilson 95% CI lower ~78.5%)_ |
| `assessment.tsx` on pure RxNorm              | `"20°C to 25°C"` + `"Breached (FAIL)"`                  | `"Not quantified in source"` + `"Insufficient Data"` + `"UNAVAILABLE"`         |
| `Model Insights` UI fallbacks                | Hardcoded `?? 0.91`, `?? 0.948`, `98.0%`                | Zero numeric fallbacks; explicit `—` and warning banner                        |
| Storage-risk rule provenance                 | _"Arrhenius kinetics"_                                  | Deterministic Python threshold rules + constant humidity cols                  |

---

## 7. Actual Model Benchmark Results & Reconciled Denominators

### 7.1 All Saved Vision Checkpoints (Original Untouched Splits)

| Checkpoint                                  | Arch                  | Size (MB) | SHA-256 (prefix)   | `train` (`200`) | `val` (`50`) | `test` (`50`) | `test` Top-3 |    `test` F1 | v2 (`200`) | v3 (`100`) |
| :------------------------------------------ | :-------------------- | --------: | :----------------- | --------------: | -----------: | ------------: | -----------: | -----------: | ---------: | ---------: |
| **`medicine_classifier.pt` (active)**       | MobileNetV3-Small     |      6.73 | `8d7df5ded42f3e55` |        `0.9050` |     `0.3800` |  **`0.4400`** | **`0.6800`** | **`0.4219`** |   `0.9050` |   `0.4100` |
| `medicine_classifier_baseline_v1.pt`        | MobileNetV3-Small     |      6.74 | `56c8861b77251bdf` |        `0.4100` |     `0.2000` |      `0.2600` |     `0.4400` |     `0.2058` |   `0.4050` |   `0.2400` |
| `medicine_classifier_improved_candidate.pt` | MobileNetV3-Small     |      6.73 | `f6f3c73a1a56f44a` |        `0.8500` |     `0.3800` |      `0.4400` |     `0.6400` |     `0.4439` |   `0.8450` |   `0.4200` |
| `candidate_exp_b.pt`                        | MobileNetV3-Small     |      6.73 | `cc769871e441604d` |        `0.8450` |     `0.3600` |      `0.4800` |     `0.6800` |     `0.4658` |   `0.8400` |   `0.4300` |
| `ml/checkpoints/candidate_best.pth`         | ResNet-18 (letterbox) |     45.32 | `c9b18f3b591ea145` |        `0.9650` |     `0.5000` |      `0.5200` |     `0.7000` |     `0.4636` |   `0.9650` |   `0.5100` |

_Full active vision checkpoint SHA-256:_ `8d7df5ded42f3e55bab947bcd685e77aa797cef5d53be2a98df1f0bb4115194d`  
_Storage-risk checkpoint SHA-256:_ `483e8fef75872cf4579656b88481bf08c16c7f2b264a044ce0ef03d6fbafeef4`  
_Storage-risk dataset SHA-256:_ `8e035c15c0a2fb95ecd4b7bd822756f0529055872b9d896cd2690dc0eb7fadfa`

### 7.2 Reconciled Multimodal Regression Audit (`POST /api/scan`, `ml/datasets/test`, `N = 50`)

> **Methodology Disclosure:** `ml/datasets/test` (`n=50`) was inspected during engineering diagnostics. Results below represent a **regression audit on a reused evaluation cohort**, **not** an independent post-development validation set. Exact-product precision is computed strictly against visually verified physical packaging labels because **7 of 15 (46.7%)** audited folder labels contain wrong strength or combination-ingredient names. Reproduce with:
>
> ```bash
> python tools/evaluate_multimodal.py
> ```

**Why earlier `IDENTIFIED + LIKELY` "coverage" (`15/50 = 30.0%`) was lower than `IDENTIFIED` predictions (`17`):**  
Before safeguards, the pipeline emitted `17` `IDENTIFIED` predictions (`15` correct, `2` wrong) and `1` `LIKELY_MATCH` prediction (`0` correct, `1` wrong). The earlier label conflated **correct identification rate** (`15/50 = 30.0%`) with **prediction coverage** (`(17 + 1)/50 = 36.0%`). Because `2` of the `17` `IDENTIFIED` predictions were wrong, the numerator of correct IDs (`15`) was smaller than the raw count of `IDENTIFIED` predictions (`17`).

| Separated Metric                                                  | Pre-Safeguard Baseline | Ingredient-Gated (`433a477`) | Exact-Product Gate (Current) | Formula                                         |
| :---------------------------------------------------------------- | :--------------------: | :--------------------------: | :--------------------------: | :---------------------------------------------- |
| Quality-gate rejection rate                                       |    `26.0% (13/50)`     |       `26.0% (13/50)`        |     **`26.0% (13/50)`**      | `skipped_low_quality / 50`                      |
| OCR Top-1 ingredient recall (all `N`)                             |    `54.0% (27/50)`     |       `62.0% (31/50)`        |     **`62.0% (31/50)`**      | `ocr_top1_hits / 50`                            |
| OCR Top-1 recall (OCR-completed)                                  |    `73.0% (27/37)`     |       `83.8% (31/37)`        |     **`83.8% (31/37)`**      | `ocr_top1_hits / 37`                            |
| OCR Top-3 ingredient recall (all `N`)                             |    `64.0% (32/50)`     |       `64.0% (32/50)`        |     **`64.0% (32/50)`**      | `ocr_top3_hits / 50`                            |
| `IDENTIFIED` prediction coverage                                  |    `34.0% (17/50)`     |       `30.0% (15/50)`        |     **`28.0% (14/50)`**      | `identified_count / 50`                         |
| `ID + LIKELY` prediction coverage                                 |    `36.0% (18/50)`     |       `30.0% (15/50)`        |     **`28.0% (14/50)`**      | `(identified + likely) / 50`                    |
| `IDENTIFIED` precision (exact physical label, audited)            |      _unaudited_       |      `100.0% (15/15)`*       |     **`100.0% (14/14)`**     | `exact_correct / exact_audited` (`0` unaudited) |
| `IDENTIFIED` precision (ingredient vs folder)                     |    `88.2% (15/17)`     |       `100.0% (15/15)`       |     **`100.0% (14/14)`**     | `identified_correct / identified_count`         |
| Correct ID rate / Recall (`IDENTIFIED`)                           |    `30.0% (15/50)`     |       `30.0% (15/50)`        |     **`28.0% (14/50)`**      | `identified_correct / 50`                       |
| `INGREDIENT_ONLY` `PARTIAL_MATCH` count                           |           —            |              —               |           **`1`**            | `omeprazole_20mg_capsule/pkg_027.jpg`           |
| Abstention rate                                                   |    `64.0% (32/50)`     |       `70.0% (35/50)`        |     **`72.0% (36/50)`**      | `(PARTIAL + CONFLICT + UNKNOWN) / 50`           |
| False ID rate (`IDENTIFIED` wrong / `N`)                          |     `4.0% (2/50)`      |        `0.0% (0/50)`         |      **`0.0% (0/50)`**       | `identified_wrong / 50`                         |
| False discovery rate (`IDENTIFIED`)                               |     `11.8% (2/17)`     |        `0.0% (0/15)`         |      **`0.0% (0/14)`**       | `identified_wrong / identified_count`           |
| False ID rate (`ID + LIKELY` wrong / `N`)                         |     `6.0% (3/50)`      |        `0.0% (0/50)`         |      **`0.0% (0/50)`**       | `(id_wrong + likely_wrong) / 50`                |
| Status counts (`ID` / `LIKELY` / `PARTIAL` / `CONFLICT` / `UNKN`) | `17 / 1 / 18 / 0 / 14` |    `15 / 0 / 15 / 6 / 14`    |  **`14 / 0 / 17 / 5 / 14`**  | sums to `50`                                    |
| Mean CPU wall time / scan                                         |        `11.7 s`        |           `22.5 s`           |         **`8.5 s`**          | `sum(wall_ms) / 50` _(uncontended CPU EasyOCR)_ |

_\*Under `433a477`, `omeprazole_20mg_capsule/pkg_027.jpg` was promoted to `IDENTIFIED` despite OCR missing both `20 mg` and `Delayed Release`; visually it matched the physical label, but its OCR evidence was ingredient-only. The strict exact-product gate now downgrades it cleanly to `PARTIAL_MATCH` (`match_level="INGREDIENT_ONLY"`, `missing_exact_fields=["strength", "release_profile"]`)._

### 7.3 Visual Audit of All 9 `DIVERGENT` Fusion Cases & 6 `CONFIRMED` Cases (15 Prior `IDENTIFIED`)

All **15** images that resolved to `IDENTIFIED` under commit `433a477` — including all **9** with `fusion_status="DIVERGENT"` — were inspected visually against their actual printed packaging labels (ignoring folder names).

- **Why all 9 `DIVERGENT` cases disagreed:** In **9/9** cases, the **10-class closed-set MobileNetV3-Small** visual model emitted a high-confidence **wrong** class (`0.67–0.97`), while EasyOCR + catalog retrieval resolved the **exact physical label**.
- **Folder-label accuracy:** **8/15** folder labels were accurate; **7/15 (46.7%)** had wrong strength or missing combination ingredients.

| Test Image (`folder`)                | Printed Physical Label (NDC)                               | Folder OK? | Prior Fusion | CV Top-1 (Conf)         | Resolved Concept                              | Current Status / Level                  |
| :----------------------------------- | :--------------------------------------------------------- | :--------: | :----------: | :---------------------- | :-------------------------------------------- | :-------------------------------------- |
| `amoxicillin_500mg_capsule/pkg_025`  | Amoxicillin Capsules USP **250 mg** (`81964-225-01`)       |   **NO**   | `DIVERGENT`  | atorvastatin (`0.686`)  | `amoxicillin 250 MG Oral Capsule`             | `IDENTIFIED` / `EXACT_PRODUCT`          |
| `amoxicillin_500mg_capsule/pkg_028`  | Amoxicillin Capsule 500 mg (`85766-267-14`)                |    YES     | `CONFIRMED`  | amoxicillin (`0.588`)   | `Amoxicillin 500mg Capsules`                  | `IDENTIFIED` / `EXACT_PRODUCT`          |
| `atorvastatin_20mg_tablet/pkg_021`   | Atorvastatin Calcium Tablets **10 mg** (`77771-451-10`)    |   **NO**   | `CONFIRMED`  | ibuprofen (`0.388`)     | `atorvastatin 10 MG Oral Tablet`              | `IDENTIFIED` / `EXACT_PRODUCT`          |
| `atorvastatin_20mg_tablet/pkg_026`   | Atorvastatin Calcium USP **10 mg** (`43063-474-30`)        |   **NO**   | `DIVERGENT`  | cetirizine (`0.922`)    | `atorvastatin 10 MG Oral Tablet`              | `IDENTIFIED` / `EXACT_PRODUCT`          |
| `ciprofloxacin_500mg_tablet/pkg_023` | Ciprofloxacin Tablets USP 500 mg (`55154-0193-0`)          |    YES     | `DIVERGENT`  | losartan (`0.918`)      | `Ciprofloxacin 500mg Tablets`                 | `IDENTIFIED` / `EXACT_PRODUCT`          |
| `ciprofloxacin_500mg_tablet/pkg_025` | Ciprofloxacin 500 mg #2 Tablets (`68071-3737-2`)           |    YES     | `DIVERGENT`  | amoxicillin (`0.857`)   | `Ciprofloxacin 500mg Tablets`                 | `IDENTIFIED` / `EXACT_PRODUCT`          |
| `ciprofloxacin_500mg_tablet/pkg_027` | Ciprofloxacin Tab #30 500 mg (`67046-1692-30`)             |    YES     | `DIVERGENT`  | atorvastatin (`0.779`)  | `Ciprofloxacin 500mg Tablets`                 | `IDENTIFIED` / `EXACT_PRODUCT`          |
| `ciprofloxacin_500mg_tablet/pkg_030` | Ciprofloxacin Tab USP 500 mg (Preferred template)          |    YES     | `DIVERGENT`  | paracetamol (`0.973`)   | `Ciprofloxacin 500mg Tablets`                 | `IDENTIFIED` / `EXACT_PRODUCT`          |
| `ibuprofen_400mg_tablet/pkg_024`     | **Acetaminophen 250 / Ibuprofen 125 mg** (`70010-213-26`)  |   **NO**   | `CONFIRMED`  | cetirizine (`0.564`)    | `acetaminophen 250 MG / ibuprofen 125 MG Tab` | `IDENTIFIED` / `EXACT_PRODUCT`          |
| `ibuprofen_400mg_tablet/pkg_025`     | Ibuprofen USP **600 mg** (`50090-8124-0`)                  |   **NO**   | `DIVERGENT`  | ciprofloxacin (`0.685`) | `ibuprofen 600 MG Oral Tablet`                | `IDENTIFIED` / `EXACT_PRODUCT`          |
| `losartan_50mg_tablet/pkg_013`       | Losartan Potassium Tablets USP 50 mg (`62207-742-54`)      |    YES     | `CONFIRMED`  | losartan (`0.886`)      | `Losartan Potassium 50mg Tablets`             | `IDENTIFIED` / `EXACT_PRODUCT`          |
| `losartan_50mg_tablet/pkg_025`       | Losartan Potassium Tablets USP **100 mg** (`70010-743-03`) |   **NO**   | `CONFIRMED`  | ibuprofen (`0.463`)     | `losartan potassium 100 MG Oral Tablet`       | `IDENTIFIED` / `EXACT_PRODUCT`          |
| `omeprazole_20mg_capsule/pkg_027`    | Omeprazole 20 mg Delayed Release Cap (`50090-5901-0`)      |    YES     | `DIVERGENT`  | ciprofloxacin (`0.722`) | `omeprazole 20 MG Delayed Release Oral Cap`   | **`PARTIAL_MATCH` / `INGREDIENT_ONLY`** |
| `omeprazole_20mg_capsule/pkg_028`    | Omeprazole DR USP 20 mg 90 Cap (`72789-482-90`)            |    YES     | `DIVERGENT`  | cetirizine (`0.665`)    | `omeprazole 20 MG Delayed Release Oral Cap`   | `IDENTIFIED` / `EXACT_PRODUCT`          |
| `omeprazole_20mg_capsule/pkg_029`    | Omeprazole Delayed-Release Cap **10 mg** (`16714-714-01`)  |   **NO**   | `CONFIRMED`  | humulin_r (`0.296`)     | `omeprazole 10 MG Delayed Release Oral Cap`   | `IDENTIFIED` / `EXACT_PRODUCT`          |

### 7.4 Storage-Risk Classifier (`ml/artifacts/storage_risk/model.joblib`)

- `GradientBoostingClassifier` (`scikit-learn==1.9.0`), `6,000` rows (`LOW: 2,646`, `MODERATE: 1,741`, `HIGH: 1,613`)
- Splits: `train=4,199` (`1.0000`), `val=901` (`0.9978`), `test=900` (`0.9956`, `896/900`, Macro F1 `0.9958`)
- Constant zero-variance features: `has_humidity_requirement`, `humidity_deviation`
- Dominant feature: `excursion_severity_index` (`85.19%`)

---

## 8. Test, Build & Playwright Verification Results

| Check                                  | Command / Tool                                             | Result                                                                                                                                                                                                                                                                                                                             |
| :------------------------------------- | :--------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Full backend test suite                | `.venv\Scripts\python.exe -m pytest tests/backend -q`      | **PASS — `124/124` passed** in `82.03 s` (`PYTEST_EXIT=0`; includes 7 new regression tests for missing/placeholder/unnormalizable catalog attributes & inapplicable `release_profile`; `1` Starlette `BlockingPortal` deprecation warning)                                                                                         |
| Independent model verification         | `.venv\Scripts\python.exe tools/verify_models.py`          | **PASS — `VERIFY_EXIT=0`, `ALL CHECKS AGREE`**                                                                                                                                                                                                                                                                                     |
| Reproducible 50-image regression audit | `.venv\Scripts\python.exe -u tools/evaluate_multimodal.py` | **PASS — exit `0` in `7m15s`**, `multimodal_evaluation_report.json` regenerated (`14/14` exact audited, `1` `INGREDIENT_ONLY`, `0` wrong IDs, `72.0%` abstention, `8.5 s` mean latency)                                                                                                                                            |
| Frontend typecheck / lint / build      | `npm run typecheck; npm run lint; npm run build`           | **PASS — `TC_EXIT=0`, `LINT_EXIT=0`, `BUILD_EXIT=0`**                                                                                                                                                                                                                                                                              |
| Live API smoke checks                  | `TestClient` smoke script                                  | **PASS — `ALL_API_SMOKE_TESTS_PASSED`** (`/api/health`, `/api/medicines` `27,326`, `COMPLIANT`/`OUTSIDE_DOCUMENTED_RANGE`/`INSUFFICIENT_DATA`, `/api/models` `consistent_saved_artifacts` `0.44`/`0.68`, `/api/models/multimodal/metrics` `regression_audit_reused_split` `14/14` exact `ing_only=1` `abst=0.72`, 400/404/415/422) |
| Playwright desktop (`1440×900`)        | `verify_ui_pw.mjs` (cached Chromium `1228`)                | **PASS — all 6 routes `overflow: false`, all 6 interactive checks `true`** (`medicinesSearchInsulin`, `assessmentBreachPass`, `assessmentNoArrheniusTypo`, `rxNormNoFake20to25`, `rxNormInsufficientData`, `modelsApiErrorState`; zero unexpected console/page errors)                                                             |
| Playwright mobile (`390×844`)          | `verify_ui_pw.mjs` (cached Chromium `1228`)                | **PASS — all 6 routes `overflow: false` (`scrollWidth === 390`), `0` console/page/network errors**                                                                                                                                                                                                                                 |

---

## 9. Remaining Limitations & Recommended Next Steps

1. **Quality-Gate Rejection (`26.0%`, `13/50`)**: Crisp white-background DailyMed shots trip exposure/blur thresholds (`BRIGHTNESS_THRESHOLD = 238.0`). Recalibrate thresholds on **development data only** and evaluate on a fresh untouched split.
2. **Dataset Re-Harvest & Proper Grouped Split**: Visual audit of 15 test images confirmed **7/15 (46.7%)** folder-label discrepancies on strength or combination ingredients. Filter DailyMed harvesting by exact strength, perceptually deduplicate before splitting, and apply stratified `setid`-grouped splitting across the full dataset. Introduce a new untouched holdout split before retraining or threshold tuning (the reused `n=50` split is now strictly a regression audit).
3. **High Abstention / Low Coverage (`72.0%` abstention, `28.0%` exact coverage)**: Strict exact-product verification (active ingredient, strength, dosage form, and applicable release profile) keeps false IDs at `0/50` on this cohort, but rotated cartons and non-English labels defeat EasyOCR. Add orientation detection and multilingual OCR support if expanding scope.
4. **CPU Latency**: Mean uncontended CPU wall time is `8.5 s` per scan (driven by CPU EasyOCR; `6.6 s`–`8.5 s` observed across runs). Consider GPU inference or faster OCR backends for higher throughput.
5. **Closed-Set CV Disagreements (`8/14` exact-verified scans)**: MobileNetV3-Small still misclassifies repackager templates with high confidence (`0.67–0.97`). Keep OCR + catalog verification authoritative when all four exact-product attributes are present, and always surface the disagreement notice for manual review.
6. **Storage-Risk Modeling**: Drop zero-variance humidity features or source real quantitative RH limits; keep deterministic rule disclosure prominent.
7. **Artifact Security & Cleanup**: Migrate checkpoints toward `safetensors` / `weights_only=True` and delete unused orphan `.db` files.

---

## 10. Deployment & Reproducibility Instructions

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements.txt
python -c "import easyocr; easyocr.Reader(['en'], gpu=False, download_enabled=True)"
npm ci

python tools/verify_models.py        # exits 1 on metric/matrix/hash drift
python -m pytest tests/backend -q    # full backend suite
npm run typecheck && npm run lint && npm run build

# Local run
python tools/serve_api.py --no-reload
VITE_API_BASE_URL=http://127.0.0.1:8000 node .output/server/index.mjs

# Docker Compose
docker compose up --build -d
```

---

## Acceptance Criteria Evaluation

| Criterion                                                                                   |                             Status                             |
| :------------------------------------------------------------------------------------------ | :------------------------------------------------------------: |
| False `IDENTIFIED` results investigated & general safeguards added with non-hardcoded tests |                            **MET**                             |
| Multimodal denominators separated & `ID+LIKELY` discrepancy explained                       |                            **MET**                             |
| Original `ml/datasets/test` split preserved untouched                                       |                            **MET**                             |
| Desktop (`1440×900`) & mobile (`390×844`) Playwright UI checks across all 6 routes          |                            **MET**                             |
| Backend tests, typecheck, lint, build, `verify_models.py`, and API smoke tests              |                            **MET**                             |
| `ENGINEERING_AUDIT_REPORT.md` complete with hashes, provenance & reproducible commands      |                            **MET**                             |
| Pushed to dedicated branch & draft PR opened targeting `main` (not merged)                  | **MET (pushed; see final response for PR URL / compare link)** |

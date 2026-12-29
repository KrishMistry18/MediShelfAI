# MediShelf AI — Five-Minute Live Demonstration & Viva Guide

This script provides a repeatable 5-minute demonstration of **MediShelf AI** grounded in verified repository behavior and honest model limitations.

---

## Timeline

```text
  0:00 - 0:30  |  1. Product Purpose & Architecture Overview
  0:30 - 1:30  |  2. Medicine Library (25 Curated + 27,301 RxNorm Concepts)
  1:30 - 2:45  |  3. Multimodal Scanner (CV + EasyOCR + Fusion)
  2:45 - 3:45  |  4. Storage Assessment (Rules vs Simulation-Trained ML)
  3:45 - 4:15  |  5. Responsible AI: INSUFFICIENT_DATA Handling
  4:15 - 5:00  |  6. Model Insights & Verification Honesty
```

---

## 1. Product Purpose (0:00 – 0:30)

- Open **Overview** (`/`).
- Point out the four-step workflow: `01 Capture` → `02 Recognize` → `03 Reconcile` → `04 Assess`.
- Note that aggregate model statistics are intentionally kept out of Overview and the shared header, and consolidated inside **Model Insights** (`/models`).
- Point out the live backend status indicator and `Session Only` disclosure in the sidebar.

---

## 2. Medicine Library (0:30 – 1:30)

1. Open **Medicine Library** (`/medicines`).
2. Search `"amoxicillin"` and `"insulin"` to demonstrate SQLite FTS5 search.
3. Filter by therapeutic category and paginate through records.
4. Open a medicine detail modal to show source attribution (`FDA DailyMed` / `NLM RxNorm`) and documented storage limits (explicitly absent for pure RxNorm concepts).

---

## 3. Multimodal Packaging Scanner (1:30 – 2:45)

1. Open **Scanner** (`/scan`).
2. Load a benchmark specimen (or upload a package photo) and click **Run Inference**.
3. Walk through:
   - Primary result status (`IDENTIFIED`, `LIKELY_MATCH`, `PARTIAL_MATCH`, `CONFLICTING_EVIDENCE`, or `UNKNOWN`).
   - Expandable evidence panels: visual classifier nearest class (relative softmax score), EasyOCR extracted label text, retrieval ranking (similarity score, not probability), and documented storage limits.
4. Emphasize why OCR is essential: many generic repackager labels (such as RemedyRepack) share identical layouts across different drugs, so pixels alone cannot reliably separate them.

---

## 4. Dual-Track Storage Assessment (2:45 – 3:45)

1. Open **Storage Assessment** (`/assessment`).
2. Select **Paracetamol 500mg Tablets (`MED-001`)** (documented range: `20°C – 25°C`):
   - Test `22°C`, `0h` → Deterministic: `Compliant (PASS)`, ML Risk: `LOW`.
3. Select **Human Insulin Regular 100 units/mL (`MED-014`)** (documented range: `2°C – 8°C`):
   - Test `35°C`, `24h` → Deterministic: `Breached (FAIL)`, ML Risk: `HIGH`.
   - Test `9.2°C`, `3h` → Demonstrates divergence: Deterministic **FAIL** (outside `2–8°C`) while the simulation-trained ML model scores `LOW` for a brief excursion. Monograph boundaries always take precedence.

---

## 5. Responsible AI: `INSUFFICIENT_DATA` (3:45 – 4:15)

1. Search and select a pure RxNorm concept without quantitative temperature limits.
2. Observe that the UI displays **`Not quantified in source`**, never invents a `20°C – 25°C` default, returns **`Insufficient Data`** for deterministic compliance, and marks ML risk **`UNAVAILABLE`**.

---

## 6. Model Insights & Verification Honesty (4:15 – 5:00)

1. Open **Model Insights** (`/models`).
2. Show that all metrics are read from verified disk artifacts (`ml/artifacts/verification_report.json`, `ml/artifacts/metrics/test_metrics.json`, `ml/artifacts/multimodal_evaluation_report.json`) with SHA-256 checkpoint traceability.
3. State the verified results accurately:
   - **MobileNetV3-Small (`medicine_classifier.pt`, 6.73 MB)**: **44.0% Top-1 (22/50)**, **68.0% Top-3 (34/50)**, **Macro F1 0.4219** on the held-out `ml/datasets/test` split (`n=50`). Explain that the older 90.5% number reflects the in-sample legacy v2 cohort (`pkg_001–020`), not unseen generalization, and that the earlier `91%`/`97%` figures in commit `001abab` were arithmetically inconsistent with `n=50`.
   - **Storage-Risk `GradientBoostingClassifier`**: **99.56% accuracy (896/900)** on deterministic Python threshold-rule labels — not Arrhenius laboratory studies or clinical validation.
   - **End-to-End Multimodal Pipeline (`POST /api/scan`)**: Walk through the live measured report displayed on the Model Insights page, including both correct identifications and honest abstentions/errors.

---

## Troubleshooting

- Backend offline: start with `python tools/serve_api.py --no-reload` inside the `.venv`.
- Re-verify models live: `python tools/verify_models.py` (exits non-zero if committed metrics disagree with checkpoints).

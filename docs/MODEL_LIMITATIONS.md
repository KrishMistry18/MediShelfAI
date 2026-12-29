# MediShelf AI — Model Governance, Capabilities & Known Limitations

> [!WARNING]
> **Responsible AI & Non-Clinical Disclaimer**
> MediShelf AI is an educational prototype and engineering demonstration. It is **not certified by the FDA, EMA, or any healthcare regulatory authority**. It does not connect to physical temperature/humidity loggers and must not be used to decide whether an expired or temperature-exposed medicine is safe to take or should be discarded. Always inspect physical packaging and consult a licensed pharmacist.

---

## 1. Hybrid Architecture

MediShelf AI separates **closed-set computer vision**, **open-world OCR candidate retrieval**, **evidence fusion**, and **bifurcated storage assessment**:

```text
               +-----------------------------------+
               |     Input Packaging Photograph    |
               +-----------------------------------+
                                 |
                 +---------------+---------------+
                 |                               |
                 v                               v
    +------------------------+      +------------------------+
    |  MobileNetV3-Small     |      |  EasyOCR (CRAFT+CRNN)  |
    |  (10 Packaging Classes)|      |  + Regex Field Parser  |
    +------------------------+      +------------------------+
                 |                               |
                 |                               v
                 |                  +------------------------+
                 |                  |  Open-World Retriever  |
                 |                  |  (27,326 Medicine DB)  |
                 |                  +------------------------+
                 |                               |
                 +---------------+---------------+
                                 |
                                 v
                 +-------------------------------+
                 |  Evidence Fusion & Arbitration|
                 |  (IDENTIFIED / LIKELY_MATCH / |
                 |   PARTIAL_MATCH / CONFLICT /  |
                 |   UNKNOWN)                    |
                 +-------------------------------+
                                 |
                 +---------------+---------------+
                 |                               |
                 v                               v
    +------------------------+      +------------------------+
    |  Deterministic Rules   |      |  GradientBoosting ML   |
    |  (Monograph Boundaries)|      |  (15 Features, Rules)  |
    +------------------------+      +------------------------+
```

---

## 2. Model 1: Computer Vision Packaging Classifier

### Technical Architecture

- **Backbone**: `mobilenet_v3_small` (PyTorch)
- **Active Checkpoint**: `ml/artifacts/model/medicine_classifier.pt` (`6,730,083` bytes, SHA-256 `8d7df5ded42f3e55bab947bcd685e77aa797cef5d53be2a98df1f0bb4115194d`)
- **Trained Classes (10, canonical alphabetical order)**:
  1. `amoxicillin_500mg_capsule`
  2. `atorvastatin_20mg_tablet`
  3. `cetirizine_10mg_tablet`
  4. `ciprofloxacin_500mg_tablet`
  5. `humulin_r_100u_vial`
  6. `ibuprofen_400mg_tablet`
  7. `losartan_50mg_tablet`
  8. `metformin_500mg_tablet`
  9. `omeprazole_20mg_capsule`
  10. `paracetamol_500mg_tablet`
- **Input Size / Gate**: `224 × 224` RGB (`Resize((224, 224))`, ImageNet normalization), confidence threshold `0.60`.

### Verified Evaluation Results (`ml/artifacts/verification_report.json`)

| Split         | Samples |             Top-1 |             Top-3 |   Macro F1 | Notes                                        |
| :------------ | ------: | ----------------: | ----------------: | ---------: | :------------------------------------------- |
| Held-out Test |      50 | **44.0% (22/50)** | **68.0% (34/50)** | **0.4219** | Primary closed-set benchmark                 |
| Validation    |      50 |     38.0% (19/50) |     52.0% (26/50) |     0.3771 | Mostly unseen v3 cohort                      |
| Training      |     200 |   90.5% (181/200) |   97.0% (194/200) |     0.9054 | Legacy v2 cohort (196/200); **not** held-out |
| Raw Combined  |     300 |   74.0% (222/300) |   84.7% (254/300) |     0.7413 | Descriptive union (includes training)        |

### Documented Limitations

1. **Closed-Set Constraint**: Softmax distributes scores across only 10 trained classes; it cannot recognize the other 27,316 records in the knowledge base visually.
2. **Large Generalization Gap & Cohort Skew**: `train/` holds 196/200 legacy v2 images (`pkg_001`–`pkg_020`), while `val/` and `test/` each hold 48/50 v3 images (`pkg_021`–`pkg_030`). On the truly unseen v3 cohort (`n=100`), this checkpoint achieves **41.0% Top-1** and **60.0% Top-3**.
3. **Repackager White-Label Templates**: Multiple classes contain nearly identical `900×384` RemedyRepack labels (same purple stripe, layout, and QR code), differing only in small text unreadable at `224×224`.
4. **Strength Label Noise**: Dataset harvesting filtered by ingredient and dosage form rather than exact strength (e.g., `train/atorvastatin_20mg_tablet/pkg_007.jpg` depicts `80 mg`).
5. **Small Evaluation Denominator**: With `n=50` (5 per class), each test image shifts Top-1 accuracy by `2.0` percentage points and per-class recall by `20.0` percentage points.

---

## 3. Model 2: EasyOCR + FTS5 Retrieval + Multimodal Fusion

### Technical Architecture

- **OCR Engine**: EasyOCR `1.7.2` (CRAFT detector + CRNN recognizer, English only, CPU mode, `download_enabled=False`).
- **Preprocessing**: Rescale max dimension to `1280 px`, LAB-channel CLAHE enhancement, quality gate (`min 64×64`, Laplacian blur `>= 45.0`, mean brightness `38.0–238.0`).
- **Structured Parsing**: Regex extraction for expiry (`EXP`/`MM/YYYY` normalized to `YYYY-MM`), batch/lot, strength, dosage form, and active ingredient lookup.

### Verified Live `POST /api/scan` Regression Audit (`ml/datasets/test`, `n=50`)

> **Regression Audit Notice:** `ml/datasets/test` (`n=50`) has been inspected during engineering diagnostics; treat these figures strictly as a **regression audit** on a reused cohort, **not** an independent post-development validation set. Reproduce with `python tools/evaluate_multimodal.py`.

- **OCR Execution**: `37/50` completed (`13/50` = **26.0%** rejected by quality gate as `skipped_low_quality`); `35/50` detected text.
- **Ingredient-Level OCR Retrieval**: Top-1 recall **62.0% (31/50)** (`83.8%` on `37` OCR-completed); Top-3 recall **64.0% (32/50)**.
- **Strict Exact-Product Gate (Strictly Separated Denominators)**:
  - `IDENTIFIED` (`EXACT_PRODUCT`): `14` predicted (`8` with divergent closed-set CV fusion).
    - **Exact-Product Precision (visually audited physical labels)**: **100.0% (14/14)** (`0` unaudited).
    - **Ingredient Precision (folder ingredient)**: **100.0% (14/14)** _(Wilson 95% CI lower bound ~`78.5%`)_.
    - **Recall / Correct ID Rate**: **28.0% (14/50)**; **False ID Rate**: **0.0% (0/50)**; **FDR**: **0.0% (0/14)**.
  - `LIKELY_MATCH`: `0` predicted (`0/50`).
  - `IDENTIFIED + LIKELY_MATCH` **Prediction Coverage**: **28.0% (14/50)**; **Correct ID Rate**: **28.0% (14/50)**.
  - **Abstention Rate**: **72.0% (36/50)** (`PARTIAL_MATCH: 17` [14 right folder ingredient; **1 `INGREDIENT_ONLY`** missing strength & `DR` release profile], `CONFLICTING_EVIDENCE: 5`, `UNKNOWN: 14`).
  - Mean CPU wall latency: `6.6 s` per image (uncontended CPU EasyOCR).
- **Dataset Label Audit**: Visual inspection of all `15` previously `IDENTIFIED` images revealed that **7 of 15 (46.7%)** folder names disagreed with the actual printed packaging label on strength or combination ingredients (e.g., `amoxicillin 250 mg` in `500mg` folder; `acetaminophen 250 mg / ibuprofen 125 mg` in `ibuprofen_400mg_tablet` folder). Folder labels are **not** authoritative for exact-product grading.

### Multimodal Safeguards & Residual Failure Modes

1. **Previously Observed False High-Confidence Hits (Mitigated)**: Pre-safeguard evaluation yielded `2` false `IDENTIFIED` hits (`cetirizine_10mg_tablet/pkg_027.jpg` matched `Ahist Antihistamine` chlorcyclizine at `0.93`; `ciprofloxacin_500mg_tablet/pkg_024.jpg` matched a yellow fever vaccine suspension at `0.88`) and `1` false `LIKELY_MATCH` (`ibuprofen_400mg_tablet/pkg_022.jpg` matched `Medicaine Sting` at `0.67`). Adding general boilerplate/therapeutic/dosing-table stopwords, removing circular `top_cand.active_ingredients` self-comparison in `fusion.py`, requiring active-ingredient grounding in `check_exact_product_match()`/`scan.py`, and adding competing-candidate conflict detection downgraded all three to `PARTIAL_MATCH`.
2. **Quality-Gate Over-Rejection on White-Background Product Shots**: `13/50` (`26.0%`) DailyMed images are still skipped before OCR (`skipped_low_quality`), limiting overall coverage to `28.0%`.
3. **High-Abstention / Low-Recall Tradeoff**: Requiring strict exact-product evidence (active ingredient, strength, base dosage form, and applicable release profile) maximizes safety on `n=50` (`0` wrong IDs) at the cost of abstaining on `72.0%` of images (`17` `PARTIAL_MATCH` including `1` `INGREDIENT_ONLY`, `5` `CONFLICTING_EVIDENCE`, `14` `UNKNOWN`).
4. **Optical, Rotation & Language Limits**: Rotated cartons (e.g., 90° Drug Facts panels), non-English packaging (e.g., Spanish OTC labels), and curved bottles degrade EasyOCR accuracy; only English (`en`) is configured.

---

## 4. Model 3: Storage-Risk ML Classifier

### Technical Architecture

- **Algorithm**: `GradientBoostingClassifier` (scikit-learn `1.9.0`, `100` estimators, `max_depth=4`, `learning_rate=0.1`, `random_state=42`).
- **Active Checkpoint**: `ml/artifacts/storage_risk/model.joblib` (`699,273` bytes, SHA-256 `483e8fef75872cf4579656b88481bf08c16c7f2b264a044ce0ef03d6fbafeef4`).
- **Features (15 exact names)**: `temperature`, `humidity`, `storage_min_temp`, `storage_max_temp`, `temp_deviation_below`, `temp_deviation_above`, `temp_deviation_magnitude`, `excursion_duration_hours`, `excursion_severity_index`, `requires_cold_chain`, `is_liquid_or_injection`, `has_humidity_requirement`, `humidity_deviation`, `days_to_expiry`, `near_expiry`.
- **Target Classes**: `LOW`, `MODERATE`, `HIGH`.

### Documented Limitations & Scientific Caveats

1. **Deterministic Rule Simulation (NOT Arrhenius / Clinical Data)**: Labels in `ml/data/storage_risk_dataset.csv` (`6,000` rows: `LOW 2,646`, `MODERATE 1,741`, `HIGH 1,613`) were generated by piecewise threshold rules in `determine_risk_label()` (`ml/data/generate_storage_risk_dataset.py`). The **99.56% test accuracy (896/900)** and **0.9958 Macro F1** measure how well the tree ensemble learned those Python rules — **not** real-world pharmaceutical degradation accuracy.
2. **Dominant Feature**: `excursion_severity_index` (`|ΔT| × hours`) carries **85.19%** of feature importance. Brief excursions can therefore score `LOW` risk even while breaching monograph limits.
3. **Zero-Variance Humidity Features**: `has_humidity_requirement` and `humidity_deviation` are constantly `0` in the simulation dataset because the 25 CSV monographs do not quantify numeric RH bounds.

---

## 5. Rules vs. ML Precedence

- Curated monographs (`25` SKUs) carry documented temperature bounds.
- Pure RxNorm concepts (`27,301` SKUs) retain `NULL` bounds; `/api/storage-risk/predict` returns `INSUFFICIENT_DATA` and `ml_risk.is_available = false`.
- Whenever observed conditions breach documented bounds, deterministic compliance (`OUTSIDE_DOCUMENTED_RANGE`) always remains visible alongside the ML estimate.

# MediShelf AI — Model Governance, Capabilities & Known Limitations

> [!WARNING]
> **Responsible AI & Clinical Disclaimer**  
> MediShelf AI is an educational prototype and engineering demonstration. It is **not certified by the FDA, EMA, or any healthcare regulatory authority** for medical diagnosis, drug administration, or pharmaceutical safety assessment. It does not interface with physical temperature/humidity data loggers and must not be used to decide whether an expired or temperature-exposed medicine should be consumed or discarded. Always inspect physical packaging and consult a licensed pharmacist.

---

## 1. Overview of System Machine Learning Architecture

MediShelf AI utilizes a hybrid architecture that separates **closed-set computer vision**, **open-world OCR candidate retrieval**, **transparent multimodal decision fusion**, and **bifurcated storage risk assessment**:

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
                 |  Multimodal Decision Fusion   |
                 |  (CONFIRMED/PARTIAL/DIVERGENT)|
                 +-------------------------------+
                                 |
                 +---------------+---------------+
                 |                               |
                 v                               v
    +------------------------+      +------------------------+
    |  Deterministic Rules   |      |  GradientBoosting ML   |
    |  (Monograph Boundaries)|      |  (15 Feature Schema)   |
    +------------------------+      +------------------------+
```

---

## 2. Model 1: Computer Vision Packaging Classifier

### Technical Architecture
- **Backbone**: MobileNetV3-Small (Transfer Learning on PyTorch)
- **Trained Classes**: 10 packaging classes as listed in [checkpoint metadata](../ml/artifacts/metadata/metadata.json).
- **Input Dimensions**: 224 × 224 pixels.
- **Checkpoint Location**: `ml/artifacts/model/medicine_classifier.pt` (the path used by the inference loader).

### Documented Limitations
1. **Closed-set constraint:** the visual model can rank only the ten trained classes. Its softmax scores are relative class scores, not calibrated probabilities of real-world identity. OCR and catalogue retrieval provide additional evidence, not a clinical identification guarantee.
2. **Conflicting evaluation evidence:** [test metrics](../ml/artifacts/metrics/test_metrics.json) claim 91% top-1 and 97% top-3 on 50 images, but these percentages cannot represent whole-image counts on a 50-image split. The embedded matrix yields 45/50 (90%); the separate matrix is for 30 images. The [saved verification report](../ml/artifacts/verification_report.json) records 22/50 top-1 (44%) and 34/50 top-3 (68%). These are historical reported results, not a fresh checkpoint evaluation. Until the exact checkpoint, dataset and split are reconciled, there is no verified current-checkpoint accuracy.
3. **Generalization gap:** the saved report records 90.5% training top-1 versus 44% test top-1. This is evidence of a generalization gap in that recorded run, not proof of a specific cause. The small dataset and potential source-image similarity require careful grouped splitting and independent testing.
4. **Multimodal evaluation:** the repository does not establish an independently reproduced fusion accuracy. The 94.8% claim must not be used until CV+OCR+retrieval has been evaluated end-to-end with explicit denominators and an independent split.

### Reproduction gate
Run `python tools/verify_models.py`, identify the checkpoint and dataset used, compare split sizes and confusion-matrix totals, and regenerate the metrics only from reproducible predictions. Keep the training and combined datasets separate from the held-out test result.

---

## 3. Model 2: Optical Character Recognition (OCR) Engine

### Technical Architecture
- **Engine**: EasyOCR 1.7.2 (CRAFT text detection + CRNN text recognition).
- **Preprocessing**: Grayscale conversion, CLAHE (Contrast Limited Adaptive Histogram Equalization), bilateral filtering, and image quality assessment (Laplacian blur score, brightness).
- **Post-Processing**: Regex-based token extractors for expiry dates (`EXP`, `EXPIRY`, `MM/YYYY`, `DD/MM/YYYY`), batch/lot numbers (`LOT`, `BATCH`, `B.NO`), dosage strengths (`500mg`, `20mg/ml`), and dosage forms.

### Documented Limitations
1. **Optical Distortion on Cylindrical Packaging**:
   Text on curved medicine bottles, ampoules, and blisters suffers from radial distortion, leading to missed tokens.
2. **Character Confusions**:
   Common OCR confusions (`0` $\leftrightarrow$ `O`, `1` $\leftrightarrow$ `I`, `5` $\leftrightarrow$ `S`, `8` $\leftrightarrow$ `B`) can corrupt active ingredient spelling and batch codes.
   *Mitigation*: The candidate retrieval engine generates spelling permutations and computes normalized Levenshtein similarity against indexed generic names.
3. **Multilingual Limitations**:
   The bundled model is configured for English text (`en`). Non-Latin packaging (e.g. Hindi, Arabic, Cyrillic) is not currently supported.

---

## 4. Model 3: Storage Risk ML Classifier

### Technical Architecture
- **Algorithm**: `GradientBoostingClassifier` (scikit-learn) with 100 estimators.
- **Feature Vector**: 15 features including:
  - `temp_deviation_magnitude`: Degrees Celsius deviation outside permissible range.
  - `excursion_duration_hours`: Cumulative excursion duration.
  - `excursion_severity_index`: Degree-hours ($|\Delta T| \times t$).
  - `humidity_deviation`: Relative humidity deviation.
  - `is_liquid_or_injection`: Binary dosage-form feature.
  - `requires_cold_chain`: Indicator for refrigerated products (2–8°C).
- **Target Classes**: `LOW`, `MODERATE`, `HIGH`.
- **Checkpoint Location**: `ml/artifacts/storage_risk/model.joblib`.

### Documented Limitations & Scientific Caveats
1. **Simulation-Derived Ground Truth (NOT Clinical Trials)**:
   The training dataset comprises **6,000 synthetic excursion scenarios** generated via Arrhenius-derived degradation simulations and accelerated stability study heuristics.
   *Critical Caveat*: The **99.56% reported accuracy** measures how faithfully the GradientBoosting model learned the synthetic simulation rules. It **does NOT indicate 99.56% real-world chemical degradation accuracy** across commercial pharmaceuticals.
2. **Dominant Feature Bias**:
   Feature importance analysis reveals that `excursion_severity_index` accounts for **85.19%** of the model's total predictive weight. While physically intuitive, this means the model behaves largely as a nonlinear threshold function on degree-hours.
3. **Absence of Real Humidity Interaction Data**:
   Humidity degradation kinetics vary widely depending on blister foil permeability (PVC vs Alu-Alu) and desiccants. In the absence of real packaging barrier data, humidity estimates are approximations.

---

## 5. Storage Assessment: Rules vs. ML Bifurcation

To prevent AI hallucination and protect user safety:
1. **Strict Monograph Segregation**:
   - Curated foundation monographs (25 SKUs) have quantified temperature boundaries (e.g., 20–25°C or 2–8°C).
   - Ingested RxNorm clinical concepts (27,301 SKUs) have `NULL` temperature limits because NLM RxNorm provides terminology concepts, not storage tolerances.
2. **Deterministic Precedence**:
   - If an environmental excursion occurs, the deterministic engine flags `OUTSIDE_DOCUMENTED_RANGE` regardless of the ML risk level.
   - If a medicine lacks quantified storage limits, the system strictly outputs **`INSUFFICIENT_DATA`** and sets `ml_risk.is_available = false`. It never fabricates an allowable range.

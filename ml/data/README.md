# MediShelf AI — Storage-Risk Simulation Dataset

> **IMPORTANT SCIENTIFIC NOTICE**:
> This dataset is **simulation-derived** using deterministic Python threshold rules in [`generate_storage_risk_dataset.py`](generate_storage_risk_dataset.py), grounded in the 25 curated monographs in `data/medicines/medicines.csv`. It is **not** derived from Arrhenius chemical-kinetics laboratory experiments or clinical stability trials.

---

## Dataset Characteristics (Verified Against `storage_risk_dataset.csv`)

- **Total Samples**: `6,000` rows (`0` duplicate rows, `0` nulls)
- **Random Seed**: `42`
- **Splits (`train_test_split`, stratified, seed=42)**:
  - `train`: `4,199` rows
  - `val`: `901` rows
  - `test`: `900` rows
- **Actual Class Distribution** (not equally balanced `2,000/2,000/2,000`):
  - `LOW`: `2,646` (44.1%)
  - `MODERATE`: `1,741` (29.0%)
  - `HIGH`: `1,613` (26.8%)
- **Target Taxonomy**: `LOW`, `MODERATE`, `HIGH` produced deterministically by `determine_risk_label()`.

---

## Feature Schema (15 Features)

| Feature Name               | Type  | Notes                                                                              |
| :------------------------- | :---- | :--------------------------------------------------------------------------------- |
| `temperature`              | Float | Observed ambient temperature (°C)                                                  |
| `humidity`                 | Float | Observed relative humidity (% RH)                                                  |
| `storage_min_temp`         | Float | Monograph minimum (°C)                                                             |
| `storage_max_temp`         | Float | Monograph maximum (°C)                                                             |
| `temp_deviation_below`     | Float | `max(0, storage_min_temp - temperature)`                                           |
| `temp_deviation_above`     | Float | `max(0, temperature - storage_max_temp)`                                           |
| `temp_deviation_magnitude` | Float | `max(temp_deviation_below, temp_deviation_above)`                                  |
| `excursion_duration_hours` | Float | Exposure duration (hours)                                                          |
| `excursion_severity_index` | Float | `temp_deviation_magnitude * excursion_duration_hours` (**85.19%** GBDT importance) |
| `requires_cold_chain`      | Int   | `1` if `storage_max_temp <= 8°C`                                                   |
| `is_liquid_or_injection`   | Int   | `1` for injection, aerosol, or nasal spray suspension                              |
| `has_humidity_requirement` | Int   | **Constant `0`** in current dataset (unquantified in CSV monographs)               |
| `humidity_deviation`       | Float | **Constant `0.0`** in current dataset (unquantified in CSV monographs)             |
| `days_to_expiry`           | Int   | Remaining days until expiry (`-60` to `730`)                                       |
| `near_expiry`              | Int   | `1` if `days_to_expiry <= expiry_warning_days`                                     |

Because `determine_risk_label()` uses simple axis-aligned thresholds on these exact features, a `GradientBoostingClassifier` achieves `99.56%` accuracy on held-out simulated rows (`896/900`). That metric reflects fidelity to the synthetic rule function, **not real-world pharmaceutical degradation prediction accuracy**.

---

## Regeneration

```bash
python ml/data/generate_storage_risk_dataset.py
```

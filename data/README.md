# MediShelf AI — Data Guidelines & Specifications

This directory contains metadata catalogs, reference storage criteria, and versioned datasets used across **MediShelf AI**.

---

## 1. Curated Medicine Dataset (`data/medicines/`)

The repository includes **25 curated foundation monographs** paired with **27,301 NLM RxNorm clinical/branded drug concepts** (**27,326 total records**):

- Curated CSV: [`data/medicines/medicines.csv`](medicines/medicines.csv)
- Source Citations: [`data/medicines/sources.md`](medicines/sources.md)
- Ingestion Manifest: [`data/medicines/ingestion_manifest.json`](medicines/ingestion_manifest.json)
- Master FTS5 SQLite DB: `data/medicines/medicine_knowledge.db` (`27,326` rows in `medicines_master` and `medicines_fts`, `40,417` rows in `ingredient_index`).

### Curated CSV Columns

| Column                    | Type    | Description                                          | Nullable |
| :------------------------ | :------ | :--------------------------------------------------- | :------: |
| `medicine_id`             | String  | Unique identifier (`MED-001` .. `MED-025`)           |    No    |
| `medicine_name`           | String  | Product name                                         |    No    |
| `generic_name`            | String  | Active pharmaceutical ingredient (API)               |    No    |
| `brand_name`              | String  | Common brand trade name                              |   Yes    |
| `strength`                | String  | Dosage strength (e.g. `500 mg`, `100 U/mL`)          |    No    |
| `dosage_form`             | String  | Pharmaceutical form                                  |    No    |
| `category`                | String  | Therapeutic class                                    |    No    |
| `manufacturer`            | String  | Reference manufacturer                               |   Yes    |
| `storage_min_temperature` | Float   | Minimum documented temperature (°C)                  |    No    |
| `storage_max_temperature` | Float   | Maximum documented temperature (°C)                  |    No    |
| `storage_min_humidity`    | Float   | Minimum documented relative humidity (% RH)          |   Yes    |
| `storage_max_humidity`    | Float   | Maximum documented relative humidity (% RH)          |   Yes    |
| `expiry_warning_days`     | Integer | Warning threshold before expiration                  |    No    |
| `image_class`             | String  | Vision class label (only 10 classes have image sets) |    No    |
| `source`                  | String  | Regulatory monograph citation                        |    No    |
| `source_url`              | String  | Verifiable FDA DailyMed URL                          |    No    |

---

## 2. Integrity & Provenance Rules

1. **No Fabricated Storage Limits**: Pure RxNorm concepts store `NULL` temperature and humidity limits. The API returns `INSUFFICIENT_DATA` instead of inventing default room temperatures.
2. **Humidity (% RH)**: Most curated oral dosage labels state _"Protect from moisture"_ without numerical RH percentages; unquantified values stay `null`.
3. **Validation**:
   ```bash
   python ml/preprocessing/validate_medicine_dataset.py
   ```
4. **Deterministic Seeding**:
   ```powershell
   $env:PYTHONPATH = ".;backend"
   python -m app.database.seed
   ```

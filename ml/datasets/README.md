# MediShelf AI — Computer Vision Medicine Packaging Dataset

This directory stores the packaging image dataset used to evaluate and train the MediShelf AI closed-set visual classifier.

---

## 1. Provenance & Current Size

- **Primary Source**: U.S. National Library of Medicine (NLM) / NIH [DailyMed SPL Media Archive](https://dailymed.nlm.nih.gov/dailymed/) (U.S. Public Domain / FDA SPL submissions).
- **Current Counts on Disk**: **300 JPEG images** across **10 classes** (30 images per class):
  - `ml/datasets/raw/`: 300 images (union of `train`, `val`, and `test`, verified zero exact SHA-256 duplicates across splits)
  - `ml/datasets/train/`: 200 images (20 per class)
  - `ml/datasets/val/`: 50 images (5 per class)
  - `ml/datasets/test/`: 50 images (5 per class)
- **Manifest**: [`dataset_manifest.json`](dataset_manifest.json) (300 entries).

---

## 2. Active 10 Visual Classes (Canonical Alphabetical Order)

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

The other 15 curated monographs and 27,301 RxNorm concepts have **no visual training images** and rely on OCR + FTS5 catalogue retrieval.

---

## 3. Known Data Quality & Split Limitations (Audit Findings)

1. **Cohort Skew Between Splits**: `train/` contains **196/200** legacy v2 cohort images (`pkg_001`–`pkg_020`) and only `4` v3 images (`pkg_021`–`pkg_030`). Conversely, `val/` and `test/` each contain **48/50** v3 cohort images and only `2` v2 images. Because the active `medicine_classifier.pt` checkpoint was trained before the v3 expansion, its `90.5%` accuracy on `train/` reflects in-sample v2 performance rather than generalization.
2. **Repackager White-Label Templates**: Multiple classes include nearly pixel-identical `900×384` RemedyRepack labels (same purple header, layout, and QR code), differing mainly in small printed drug-name text that is unreadable at `224×224` CNN resolution.
3. **Strength Label Noise**: Because `tools/expand_dataset_v3.py` filters by ingredient name and dosage form rather than exact strength, some class folders contain alternate strengths (for example, `train/atorvastatin_20mg_tablet/pkg_007.jpg` is labelled `80 mg` on the image).
4. **Near-Duplicate Pairs**: While exact SHA-256 duplicates across splits are `0`, perceptual hashing (`dHash`) and pixel inspection detect re-encoded duplicate content within `train/` (e.g. `paracetamol_500mg_tablet/pkg_003.jpg` and `pkg_004.jpg`, `MAE=0.0001`).

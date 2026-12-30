"""MediShelf AI — Reproducible End-to-End Multimodal Regression Audit

Runs every image in a split directory (default: ml/datasets/test, n=50) through
the live FastAPI POST /api/scan pipeline:
  image quality gate -> MobileNetV3-Small -> EasyOCR -> structured field parser
  -> SQLite FTS5 / ingredient retrieval -> CV+OCR fusion -> exact-product gate

IMPORTANT METHODOLOGY NOTE:
  ml/datasets/test (n=50) has been inspected during engineering audit and bug
  analysis. Results on this split MUST be reported as a *regression audit* on a
  reused evaluation cohort — NOT as an independent post-development validation
  set. Furthermore, folder labels in this dataset contain known strength and
  combination-product labeling errors (e.g., 250 mg amoxicillin stored under
  amoxicillin_500mg_capsule; acetaminophen 250 mg / ibuprofen 125 mg stored under
  ibuprofen_400mg_tablet). Therefore, exact-product precision is computed ONLY
  against visually verified physical labels where ground truth supports it.

Usage:
  python tools/evaluate_multimodal.py
  python tools/evaluate_multimodal.py --split ml/datasets/test --out ml/artifacts/multimodal_evaluation_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from fastapi.testclient import TestClient  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support  # noqa: E402

from app.main import app  # noqa: E402
from app.ocr.fusion import normalize_dosage_form, normalize_strength  # noqa: E402
from app.ocr.retrieval import extract_candidate_release_type, parse_ingredient_tokens  # noqa: E402

DEFAULT_TEST_DIR = PROJECT_ROOT / "ml" / "datasets" / "test"
CKPT_PATH = PROJECT_ROOT / "ml" / "artifacts" / "model" / "medicine_classifier.pt"
DEFAULT_OUT_PATH = PROJECT_ROOT / "ml" / "artifacts" / "multimodal_evaluation_report.json"

CLASS_CANONICAL_INGREDIENT = {
    "amoxicillin_500mg_capsule": ("amoxicillin",),
    "atorvastatin_20mg_tablet": ("atorvastatin",),
    "cetirizine_10mg_tablet": ("cetirizine",),
    "ciprofloxacin_500mg_tablet": ("ciprofloxacin",),
    "humulin_r_100u_vial": ("insulin", "humulin", "novolin"),
    "ibuprofen_400mg_tablet": ("ibuprofen", "advil", "motrin"),
    "losartan_50mg_tablet": ("losartan", "cozaar"),
    "metformin_500mg_tablet": ("metformin",),
    "omeprazole_20mg_capsule": ("omeprazole", "prilosec"),
    "paracetamol_500mg_tablet": ("acetaminophen", "paracetamol", "tylenol"),
}

# Visually verified physical packaging labels for the 15 images that resolved to
# IDENTIFIED under the prior audit run (commit 433a477), recorded independently
# from the folder name so dataset labeling errors are never treated as model errors
# (or vice versa).
AUDITED_PHYSICAL_LABELS: Dict[str, Dict[str, Any]] = {
    "amoxicillin_500mg_capsule/pkg_025.jpg": {
        "printed_title": "AMOXICILLIN CAPSULES, USP 250 mg",
        "ingredients": ["amoxicillin"],
        "strength": "250 mg",
        "dosage_form": "capsule",
        "release_type": None,
        "ndc": "81964-225-01",
        "packager": "US Antibiotics",
        "folder_label_accurate": False,
        "discrepancy": "Folder specifies 500 mg; physical label is 250 mg.",
    },
    "amoxicillin_500mg_capsule/pkg_028.jpg": {
        "printed_title": "Amoxicillin Capsule 500 mg",
        "ingredients": ["amoxicillin"],
        "strength": "500 mg",
        "dosage_form": "capsule",
        "release_type": None,
        "ndc": "85766-267-14 / 85766-267-10",
        "packager": "Remedy Repack / Enovachem (SportPharm)",
        "folder_label_accurate": True,
        "discrepancy": None,
    },
    "atorvastatin_20mg_tablet/pkg_021.jpg": {
        "printed_title": "Atorvastatin Calcium Tablets, USP 10 mg",
        "ingredients": ["atorvastatin"],
        "strength": "10 mg",
        "dosage_form": "tablet",
        "release_type": None,
        "ndc": "77771-451-10",
        "packager": "ScieGen / Radha Pharmaceuticals",
        "folder_label_accurate": False,
        "discrepancy": "Folder specifies 20 mg; physical label is 10 mg.",
    },
    "atorvastatin_20mg_tablet/pkg_026.jpg": {
        "printed_title": "ATORVASTATIN CALCIUM USP 10 MG 30 TABLETS",
        "ingredients": ["atorvastatin"],
        "strength": "10 mg",
        "dosage_form": "tablet",
        "release_type": None,
        "ndc": "43063-474-30",
        "packager": "PD-Rx Pharmaceuticals",
        "folder_label_accurate": False,
        "discrepancy": "Folder specifies 20 mg; physical label is 10 mg.",
    },
    "ciprofloxacin_500mg_tablet/pkg_023.jpg": {
        "printed_title": "CIPROFLOXACIN TABLETS USP 500 mg",
        "ingredients": ["ciprofloxacin"],
        "strength": "500 mg",
        "dosage_form": "tablet",
        "release_type": None,
        "ndc": "55154-0193-0",
        "packager": "Major / Rising Pharmaceuticals",
        "folder_label_accurate": True,
        "discrepancy": None,
    },
    "ciprofloxacin_500mg_tablet/pkg_025.jpg": {
        "printed_title": "Ciprofloxacin 500mg #2 Tablets",
        "ingredients": ["ciprofloxacin"],
        "strength": "500 mg",
        "dosage_form": "tablet",
        "release_type": None,
        "ndc": "68071-3737-2",
        "packager": "NuCare Pharmaceuticals",
        "folder_label_accurate": True,
        "discrepancy": None,
    },
    "ciprofloxacin_500mg_tablet/pkg_027.jpg": {
        "printed_title": "CIPROFLOXACIN TAB#30 500MG",
        "ingredients": ["ciprofloxacin"],
        "strength": "500 mg",
        "dosage_form": "tablet",
        "release_type": None,
        "ndc": "67046-1692-30",
        "packager": "Coupler / repackaged",
        "folder_label_accurate": True,
        "discrepancy": None,
    },
    "ciprofloxacin_500mg_tablet/pkg_030.jpg": {
        "printed_title": "Ciprofloxacin Tab. USP 500mg",
        "ingredients": ["ciprofloxacin"],
        "strength": "500 mg",
        "dosage_form": "tablet",
        "release_type": None,
        "ndc": None,
        "packager": "Preferred Pharmaceuticals (template label)",
        "folder_label_accurate": True,
        "discrepancy": None,
    },
    "ibuprofen_400mg_tablet/pkg_024.jpg": {
        "printed_title": "Acetaminophen and Ibuprofen (NSAID) Tablets 250 mg/125 mg",
        "ingredients": ["acetaminophen", "ibuprofen"],
        "strength": "250 mg / 125 mg",
        "dosage_form": "tablet",
        "release_type": None,
        "ndc": "70010-213-26",
        "packager": "Granules Pharmaceuticals",
        "folder_label_accurate": False,
        "discrepancy": "Folder specifies single-ingredient ibuprofen 400 mg; physical label is dual-action acetaminophen 250 mg / ibuprofen 125 mg.",
    },
    "ibuprofen_400mg_tablet/pkg_025.jpg": {
        "printed_title": "IBUPROFEN USP, 600 MG 10 TABLETS",
        "ingredients": ["ibuprofen"],
        "strength": "600 mg",
        "dosage_form": "tablet",
        "release_type": None,
        "ndc": "50090-8124-0 (source 11788-009-01)",
        "packager": "A-S Medication Solutions",
        "folder_label_accurate": False,
        "discrepancy": "Folder specifies 400 mg; physical label is 600 mg.",
    },
    "losartan_50mg_tablet/pkg_013.jpg": {
        "printed_title": "Losartan Potassium Tablets, USP 50 mg",
        "ingredients": ["losartan"],
        "strength": "50 mg",
        "dosage_form": "tablet",
        "release_type": None,
        "ndc": "62207-742-54",
        "packager": "Granules Pharmaceuticals",
        "folder_label_accurate": True,
        "discrepancy": None,
    },
    "losartan_50mg_tablet/pkg_025.jpg": {
        "printed_title": "Losartan Potassium Tablets, USP 100 mg",
        "ingredients": ["losartan"],
        "strength": "100 mg",
        "dosage_form": "tablet",
        "release_type": None,
        "ndc": "70010-743-03",
        "packager": "Granules Pharmaceuticals",
        "folder_label_accurate": False,
        "discrepancy": "Folder specifies 50 mg; physical label is 100 mg.",
    },
    "omeprazole_20mg_capsule/pkg_027.jpg": {
        "printed_title": "OMEPRAZOLE 20 MG 30 DELAYED RELEASE CAPSULES",
        "ingredients": ["omeprazole"],
        "strength": "20 mg",
        "dosage_form": "capsule",
        "release_type": "DR",
        "ndc": "50090-5901-0 (source 70700-150-10)",
        "packager": "A-S Medication Solutions",
        "folder_label_accurate": True,
        "discrepancy": None,
    },
    "omeprazole_20mg_capsule/pkg_028.jpg": {
        "printed_title": "OMEPRAZOLE DR USP 20 MG 90 CAPSULES (DELAYED RELEASE)",
        "ingredients": ["omeprazole"],
        "strength": "20 mg",
        "dosage_form": "capsule",
        "release_type": "DR",
        "ndc": "72789-482-90",
        "packager": "PD-Rx Pharmaceuticals (Dr. Reddy's)",
        "folder_label_accurate": True,
        "discrepancy": None,
    },
    "omeprazole_20mg_capsule/pkg_029.jpg": {
        "printed_title": "Omeprazole Delayed-Release Capsules, USP 10 mg",
        "ingredients": ["omeprazole"],
        "strength": "10 mg",
        "dosage_form": "capsule",
        "release_type": "DR",
        "ndc": "16714-714-01",
        "packager": "NorthStar Rx / Dr. Reddy's",
        "folder_label_accurate": False,
        "discrepancy": "Folder specifies 20 mg; physical label is 10 mg.",
    },
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ingredient_matches(text: str | None, true_class: str) -> bool:
    if not text:
        return False
    low = text.lower()
    return any(tok in low for tok in CLASS_CANONICAL_INGREDIENT[true_class])


def safe_div(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den else None


def matches_physical_exact(med: Dict[str, Any], phys: Dict[str, Any]) -> bool:
    if not med or not phys:
        return False
    med_ing_set = set(parse_ingredient_tokens(med.get("active_ingredients") or med.get("generic_name")))
    phys_ing_set = set(parse_ingredient_tokens(phys["ingredients"]))
    if not med_ing_set or med_ing_set != phys_ing_set:
        return False
    if normalize_strength(med.get("strength")) != normalize_strength(phys["strength"]):
        return False
    if normalize_dosage_form(med.get("dosage_form")) != normalize_dosage_form(phys["dosage_form"]):
        return False
    med_rel = extract_candidate_release_type(f"{med.get('medicine_name', '')} {med.get('dosage_form', '')}")
    if med_rel != phys.get("release_type"):
        return False
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MediShelf AI reproducible multimodal regression audit.")
    parser.add_argument("--split", type=Path, default=DEFAULT_TEST_DIR, help="Path to evaluation image split directory.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output JSON report path.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max images to evaluate (0 = all).")
    parser.add_argument("--base-url", type=str, default="", help="Optional live API base URL (e.g. https://medishelf-api.onrender.com) instead of local TestClient.")
    parser.add_argument("--env-label", type=str, default="local", help="Environment label recorded in report metadata.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_dir = args.split if args.split.is_absolute() else (PROJECT_ROOT / args.split)
    out_path = args.out if args.out.is_absolute() else (PROJECT_ROOT / args.out)

    images = []
    for cdir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        for f in sorted(cdir.glob("*.jpg")):
            images.append((f, cdir.name))
    if args.limit > 0:
        images = images[: args.limit]

    class_names = sorted(CLASS_CANONICAL_INGREDIENT.keys())
    use_remote = bool(args.base_url.strip())
    endpoint_label = (
        f"POST {args.base_url.rstrip('/')}/api/scan (live HTTP)"
        if use_remote
        else "POST /api/scan (live FastAPI TestClient)"
    )
    print(f"Running regression audit via {endpoint_label} on {len(images)} images from {split_dir}...", flush=True)

    observed_ocr_engines: Counter[str] = Counter()
    observed_cv_backend: Optional[str] = None
    invalid_expiry_count = 0

    if use_remote:
        import httpx
        client = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=120.0)
        try:
            st = client.get("/api/models/status").json()
            observed_cv_backend = (st.get("runtime") or {}).get("vision_backend")
        except Exception:
            observed_cv_backend = "onnxruntime"
    else:
        client = TestClient(app)
        try:
            from ml.inference.classifier import _resolve_backend
            observed_cv_backend = "onnxruntime" if _resolve_backend() == "onnx" else "pytorch"
        except Exception:
            observed_cv_backend = None

    records = []
    y_true, y_pred_cv = [], []
    cv_top3_hits = 0
    cv_below_gate = 0
    total_latencies = []

    ocr_completed = 0
    quality_gate_rejected = 0
    ocr_unavailable = 0
    ocr_has_text = 0
    ocr_top1_ing_hits = 0
    ocr_top3_ing_hits = 0

    status_counts: Counter[str] = Counter()
    match_level_counts: Counter[str] = Counter()
    id_total = 0
    id_correct_ing = 0
    id_wrong_ing = 0
    id_exact_audited = 0
    id_exact_correct = 0
    id_exact_wrong = 0
    id_exact_unaudited = 0
    id_divergent_fusion = 0
    likely_total = 0
    likely_correct_ing = 0
    likely_wrong_ing = 0
    partial_total = 0
    partial_correct_ing = 0
    partial_ingredient_only = 0
    conflict_total = 0
    unknown_total = 0

    t_start = time.perf_counter()
    for idx, (img_path, true_class) in enumerate(images, 1):
        rel_key = f"{true_class}/{img_path.name}"
        img_bytes = img_path.read_bytes()
        t0 = time.perf_counter()
        resp = client.post(
            "/api/scan",
            files={"file": (img_path.name, img_bytes, "image/jpeg")},
        )
        wall_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code != 200:
            print(f"  [{idx:02d}/{len(images)}] HTTP {resp.status_code} {rel_key}", flush=True)
            continue

        data = resp.json()
        rec = data["recognition"]
        cv_pred = rec["predicted_class"]
        cv_conf = rec["confidence"]
        cv_top3 = [p["class_name"] for p in rec["top_predictions"]]

        y_true.append(true_class)
        y_pred_cv.append(cv_pred)
        if true_class in cv_top3:
            cv_top3_hits += 1
        if cv_conf < rec["confidence_threshold"]:
            cv_below_gate += 1
        total_latencies.append(wall_ms)

        ocr_status = data.get("ocr_status")
        ocr = data.get("ocr", {})
        if ocr.get("engine") and ocr.get("engine") != "unavailable":
            observed_ocr_engines[str(ocr["engine"])] += 1
        raw_text = (ocr.get("raw_text") or "").strip()
        fields = ocr.get("fields", {})
        exp_val = (fields.get("expiry_date") or {}).get("value")
        if exp_val and (exp_val.endswith("-00") or exp_val.startswith("2000-")):
            invalid_expiry_count += 1
        cands = ocr.get("candidate_matches") or []
        if ocr_status == "completed":
            ocr_completed += 1
        elif ocr_status == "skipped_low_quality":
            quality_gate_rejected += 1
        elif ocr_status == "unavailable":
            ocr_unavailable += 1
        if raw_text:
            ocr_has_text += 1

        ocr_t1 = bool(
            cands
            and (
                ingredient_matches(cands[0].get("generic_name"), true_class)
                or ingredient_matches(cands[0].get("medicine_name"), true_class)
            )
        )
        ocr_t3 = any(
            ingredient_matches(c.get("generic_name"), true_class)
            or ingredient_matches(c.get("medicine_name"), true_class)
            for c in cands[:3]
        )
        if ocr_t1:
            ocr_top1_ing_hits += 1
        if ocr_t3:
            ocr_top3_ing_hits += 1

        pstatus = data.get("product_status") or data.get("identification_status") or "UNKNOWN"
        fusion_status = data.get("fusion", {}).get("identification_status")
        match_level = data.get("match_level")
        missing_exact = data.get("missing_exact_fields") or []
        status_counts[pstatus] += 1
        if match_level:
            match_level_counts[match_level] += 1

        med = data.get("medicine") or {}
        med_text = f"{med.get('medicine_name', '')} {med.get('generic_name', '')}"
        med_matches_ing = bool(med) and ingredient_matches(med_text, true_class)
        phys = AUDITED_PHYSICAL_LABELS.get(rel_key)
        phys_exact_ok: Optional[bool] = None
        if phys and med:
            phys_exact_ok = matches_physical_exact(med, phys)

        if pstatus == "IDENTIFIED":
            id_total += 1
            if fusion_status == "DIVERGENT":
                id_divergent_fusion += 1
            if med_matches_ing:
                id_correct_ing += 1
            else:
                id_wrong_ing += 1
            if phys is not None:
                id_exact_audited += 1
                if phys_exact_ok:
                    id_exact_correct += 1
                else:
                    id_exact_wrong += 1
            else:
                id_exact_unaudited += 1
        elif pstatus == "LIKELY_MATCH":
            likely_total += 1
            if med_matches_ing:
                likely_correct_ing += 1
            else:
                likely_wrong_ing += 1
        elif pstatus == "PARTIAL_MATCH":
            partial_total += 1
            if med_matches_ing:
                partial_correct_ing += 1
            if match_level == "INGREDIENT_ONLY":
                partial_ingredient_only += 1
        elif pstatus == "CONFLICTING_EVIDENCE":
            conflict_total += 1
        else:
            unknown_total += 1

        records.append({
            "file": rel_key,
            "true_class": true_class,
            "cv_top1": cv_pred,
            "cv_conf": round(cv_conf, 4),
            "cv_correct": cv_pred == true_class,
            "cv_top3_hit": true_class in cv_top3,
            "ocr_status": ocr_status,
            "ocr_text_len": len(raw_text),
            "extracted_strength": (fields.get("strength") or {}).get("value"),
            "extracted_dosage_form": (fields.get("dosage_form") or {}).get("value"),
            "extracted_generic": (fields.get("generic_name") or {}).get("value"),
            "ocr_top1_cand": cands[0]["medicine_name"] if cands else None,
            "ocr_top1_score": cands[0]["similarity_score"] if cands else None,
            "ocr_top1_ing_match": ocr_t1,
            "product_status": pstatus,
            "match_level": match_level,
            "missing_exact_fields": missing_exact,
            "fusion_status": fusion_status,
            "resolved_medicine": med.get("medicine_name") if med else None,
            "resolved_ing_match_folder": med_matches_ing,
            "physical_label_audited": phys is not None,
            "folder_label_accurate": phys["folder_label_accurate"] if phys else None,
            "exact_product_match_physical": phys_exact_ok,
            "wall_ms": round(wall_ms, 1),
        })
        print(
            f"  [{idx:02d}/{len(images)}] {wall_ms/1000:5.1f}s | {rel_key} -> "
            f"{pstatus} (level={match_level}, ocr={ocr_status}, fusion={fusion_status}, ing_ok={med_matches_ing})",
            flush=True,
        )
        if idx % 10 == 0 or idx == len(images):
            print(
                f"  [{idx:02d}/{len(images)}] elapsed={time.perf_counter()-t_start:.1f}s | "
                f"cv_ok={sum(a==b for a,b in zip(y_true,y_pred_cv))}/{idx} | "
                f"ocr_t1={ocr_top1_ing_hits}/{idx} | "
                f"id={id_correct_ing}/{id_total} (exact={id_exact_correct}/{id_exact_audited}, ing_only={partial_ingredient_only}) "
                f"qgate_rej={quality_gate_rejected}",
                flush=True,
            )

    n = len(y_true)
    cv_top1 = accuracy_score(y_true, y_pred_cv)
    cv_top3_acc = cv_top3_hits / n
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred_cv, labels=class_names, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred_cv, labels=class_names).tolist()

    id_plus_likely_total = id_total + likely_total
    id_plus_likely_correct = id_correct_ing + likely_correct_ing
    id_plus_likely_wrong = id_wrong_ing + likely_wrong_ing
    abstained_count = partial_total + conflict_total + unknown_total

    try:
        split_display = str(split_dir.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        split_display = str(split_dir)

    onnx_path = PROJECT_ROOT / "ml" / "artifacts" / "model" / "medicine_classifier.onnx"
    primary_ocr_engine = observed_ocr_engines.most_common(1)[0][0] if observed_ocr_engines else "unavailable"
    cmd_str = (
        f"python tools/evaluate_multimodal.py --base-url {args.base_url.rstrip('/')} --out {out_path.name}"
        if use_remote
        else "python tools/evaluate_multimodal.py"
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_role": "regression_audit_reused_split",
        "reproducible_command": cmd_str,
        "protocol_disclosure": (
            "REGRESSION AUDIT ONLY (NOT an independent post-development validation set). "
            "The 50-image ml/datasets/test cohort was inspected during audit diagnostics; "
            "no thresholds were tuned against it, and folder labels contain known strength "
            "and combination-product labeling errors. Never transfer benchmarks between OCR engines."
        ),
        "endpoint": endpoint_label,
        "dataset_split": split_display,
        "sample_count": n,
        "runtime": {
            "cv_backend": observed_cv_backend,
            "ocr_engine": primary_ocr_engine,
            "observed_ocr_engines": dict(observed_ocr_engines),
            "environment": args.env_label,
            "onnx_sha256": sha256_file(onnx_path) if onnx_path.exists() else None,
            "pytorch_sha256": sha256_file(CKPT_PATH) if CKPT_PATH.exists() else None,
            "invalid_expiry_dates_emitted": invalid_expiry_count,
        },
        "checkpoint": {
            "path": "ml/artifacts/model/medicine_classifier.pt",
            "sha256": sha256_file(CKPT_PATH),
            "size_bytes": CKPT_PATH.stat().st_size,
        },
        "ground_truth_matching_policy": (
            "Vision-only uses exact 10-class folder label match. "
            "OCR retrieval and /api/scan ingredient metrics compare active ingredient against the folder class "
            "(note: 7 of the 15 audited physical labels differ from their folder name on strength or combo ingredients). "
            "Exact-product precision is computed strictly against visually verified physical labels."
        ),
        "vision_only": {
            "top1_accuracy": round(float(cv_top1), 4),
            "top1_hits": int(sum(a == b for a, b in zip(y_true, y_pred_cv))),
            "top3_accuracy": round(float(cv_top3_acc), 4),
            "top3_hits": int(cv_top3_hits),
            "macro_precision": round(float(p_mac), 4),
            "macro_recall": round(float(r_mac), 4),
            "macro_f1": round(float(f1_mac), 4),
            "below_threshold_count": int(cv_below_gate),
            "confusion_matrix": cm,
            "class_names": class_names,
        },
        "ocr_retrieval_ingredient_level": {
            "ocr_completed_count": ocr_completed,
            "quality_gate_rejected_count": quality_gate_rejected,
            "quality_gate_rejection_rate": safe_div(quality_gate_rejected, n),
            "ocr_unavailable_count": ocr_unavailable,
            "text_detected_count": ocr_has_text,
            "top1_ingredient_hits": ocr_top1_ing_hits,
            "top1_ingredient_recall": safe_div(ocr_top1_ing_hits, n),
            "top1_ingredient_recall_on_ocr_completed": safe_div(ocr_top1_ing_hits, ocr_completed),
            "top3_ingredient_hits": ocr_top3_ing_hits,
            "top3_ingredient_recall": safe_div(ocr_top3_ing_hits, n),
        },
        "end_to_end_fusion_api_scan": {
            "status_distribution": dict(status_counts),
            "match_level_distribution": dict(match_level_counts),
            "identified_count": id_total,
            "identified_with_divergent_cv_fusion": id_divergent_fusion,
            "identified_correct_ingredient": id_correct_ing,
            "identified_wrong_ingredient": id_wrong_ing,
            "identified_prediction_coverage": safe_div(id_total, n),
            "identified_precision_ingredient": safe_div(id_correct_ing, id_total),
            "identified_exact_audited_count": id_exact_audited,
            "identified_exact_correct_physical": id_exact_correct,
            "identified_exact_wrong_physical": id_exact_wrong,
            "identified_exact_unaudited_count": id_exact_unaudited,
            "identified_precision_exact_product_audited": safe_div(id_exact_correct, id_exact_audited),
            "identified_recall_over_total": safe_div(id_correct_ing, n),
            "identified_false_id_rate_over_total": safe_div(id_wrong_ing, n),
            "identified_false_discovery_rate": safe_div(id_wrong_ing, id_total),
            "likely_match_count": likely_total,
            "likely_match_correct_ingredient": likely_correct_ing,
            "likely_match_wrong_ingredient": likely_wrong_ing,
            "prediction_coverage_id_plus_likely": safe_div(id_plus_likely_total, n),
            "precision_id_plus_likely": safe_div(id_plus_likely_correct, id_plus_likely_total),
            "correct_identification_rate_id_plus_likely": safe_div(id_plus_likely_correct, n),
            "false_id_rate_id_plus_likely_over_total": safe_div(id_plus_likely_wrong, n),
            "partial_match_count": partial_total,
            "partial_match_correct_ingredient": partial_correct_ing,
            "partial_match_ingredient_only_count": partial_ingredient_only,
            "conflicting_evidence_count": conflict_total,
            "unknown_count": unknown_total,
            "abstention_count": abstained_count,
            "abstention_rate": safe_div(abstained_count, n),
            "quality_gate_rejected_count": quality_gate_rejected,
            "quality_gate_rejection_rate": safe_div(quality_gate_rejected, n),
            "identified_plus_likely_correct_ingredient": id_plus_likely_correct,
            "identified_plus_likely_rate": safe_div(id_plus_likely_correct, n),
            "abstained_or_partial_or_conflict_count": abstained_count,
            "mean_wall_latency_ms": round(sum(total_latencies) / n, 1),
        },
        "physical_label_audit_summary": {
            "audited_image_count": len(AUDITED_PHYSICAL_LABELS),
            "folder_label_accurate_count": sum(1 for v in AUDITED_PHYSICAL_LABELS.values() if v["folder_label_accurate"]),
            "folder_label_inaccurate_count": sum(1 for v in AUDITED_PHYSICAL_LABELS.values() if not v["folder_label_accurate"]),
            "records": AUDITED_PHYSICAL_LABELS,
        },
        "per_sample": records,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"per_sample", "physical_label_audit_summary"}},
            indent=2,
        ),
        flush=True,
    )
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()

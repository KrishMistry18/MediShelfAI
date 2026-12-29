"""
Independent verification harness for the MediShelf AI models.

Reloads the saved checkpoints directly from disk and recomputes metrics over the
repository datasets so reported figures match actual artifact behavior.

Usage:
    python tools/verify_models.py                  # verify & fail (exit 1) on disagreement
    python tools/verify_models.py --write-metrics  # regenerate test_metrics.json & confusion_matrix.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split  # noqa: E402

from ml.inference.classifier import MedicineClassifier  # noqa: E402

RAW_DIR = PROJECT_ROOT / "ml" / "datasets" / "raw"
TEST_DIR = PROJECT_ROOT / "ml" / "datasets" / "test"
VAL_DIR = PROJECT_ROOT / "ml" / "datasets" / "val"
TRAIN_DIR = PROJECT_ROOT / "ml" / "datasets" / "train"
METRICS_DIR = PROJECT_ROOT / "ml" / "artifacts" / "metrics"
RISK_ARTIFACTS = PROJECT_ROOT / "ml" / "artifacts" / "storage_risk"
RISK_DATASET = PROJECT_ROOT / "ml" / "data" / "storage_risk_dataset.csv"

RISK_SEED = 42
RISK_CLASSES = ["LOW", "MODERATE", "HIGH"]
RISK_CLASS_TO_IDX = {name: idx for idx, name in enumerate(RISK_CLASSES)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rule(title: str) -> None:
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


def evaluate_split(clf: MedicineClassifier, split_dir: Path, label: str) -> dict:
    """Runs the checkpoint over every image in a class-per-folder split."""
    if not split_dir.exists():
        print(f"  [skip] {label}: {split_dir} not found")
        return {}

    classes = sorted(clf.class_names)
    y_true: list[str] = []
    y_pred: list[str] = []
    top3_hits = 0
    confidences: list[float] = []
    below_threshold = 0
    latencies: list[float] = []
    misses: list[tuple[str, str, float]] = []

    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        true_class = class_dir.name
        for image_path in sorted(class_dir.glob("*.jpg")):
            result = clf.predict(image_path, top_k=3)
            top = result["top_prediction"]
            predicted = top["class_name"]
            confidence = top["confidence"]

            y_true.append(true_class)
            y_pred.append(predicted)
            confidences.append(confidence)
            latencies.append(result["inference_time_ms"])
            if not result["is_confident"]:
                below_threshold += 1
            if true_class in [p["class_name"] for p in result["predictions"]]:
                top3_hits += 1
            if predicted != true_class:
                misses.append((f"{image_path.parent.name}/{image_path.name}", predicted, confidence))

    n = len(y_true)
    if n == 0:
        print(f"  [skip] {label}: no images found")
        return {}

    top1 = accuracy_score(y_true, y_pred)
    top3 = top3_hits / n
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=classes).tolist()

    per_class = {
        cls: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1-score": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
        }
        for i, cls in enumerate(classes)
    }

    print(f"\n  {label}  (n={n})")
    print(f"    top-1 accuracy      : {top1:.4f}  ({int(round(top1 * n))}/{n})")
    print(f"    top-3 accuracy      : {top3:.4f}  ({top3_hits}/{n})")
    print(f"    macro P / R / F1    : {p_mac:.4f} / {r_mac:.4f} / {f1_mac:.4f}")
    print(f"    mean top-1 conf     : {np.mean(confidences):.4f}")
    print(f"    median top-1 conf   : {np.median(confidences):.4f}")
    print(f"    below {clf.threshold:.2f} gate     : {below_threshold}/{n}")
    print(f"    mean latency        : {np.mean(latencies):.1f} ms")

    if misses and label.startswith("test"):
        print("    misclassified:")
        for name, predicted, confidence in misses:
            print(f"      - {name} -> {predicted} ({confidence:.2f})")

    return {
        "n": n,
        "top1_accuracy": round(float(top1), 4),
        "top1_hits": int(round(top1 * n)),
        "top3_accuracy": round(float(top3), 4),
        "top3_hits": int(top3_hits),
        "macro_precision": round(float(p_mac), 4),
        "macro_recall": round(float(r_mac), 4),
        "macro_f1": round(float(f1_mac), 4),
        "weighted_precision": round(float(p_wt), 4),
        "weighted_recall": round(float(r_wt), 4),
        "weighted_f1": round(float(f1_wt), 4),
        "mean_confidence": round(float(np.mean(confidences)), 4),
        "below_threshold": below_threshold,
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "predicted_distribution": dict(Counter(y_pred)),
        "per_class": per_class,
        "confusion_matrix": cm,
        "class_names": classes,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def verify_vision() -> dict:
    rule("1. Medicine package classifier  (PyTorch checkpoint)")
    clf = MedicineClassifier()
    ckpt_sha = sha256_file(clf.checkpoint_path)
    ckpt_size = clf.checkpoint_path.stat().st_size
    print(f"  checkpoint : {clf.checkpoint_path.relative_to(PROJECT_ROOT)}")
    print(f"  sha256     : {ckpt_sha}")
    print(f"  size bytes : {ckpt_size:,}")
    print(f"  device     : {clf.device}")
    print(f"  classes    : {len(clf.class_names)}")
    print(f"  image size : {clf.image_size}")
    print(f"  threshold  : {clf.threshold}")

    results = {
        "test": evaluate_split(clf, TEST_DIR, "test split (held out)"),
        "val": evaluate_split(clf, VAL_DIR, "validation split (held out for tuning)"),
        "train": evaluate_split(clf, TRAIN_DIR, "training split (includes legacy v2 cohort)"),
        "raw": evaluate_split(clf, RAW_DIR, "full raw dataset (descriptive, includes training)"),
    }

    raw = results.get("raw") or {}
    if raw:
        print("\n  Prediction distribution over the full raw dataset (descriptive)")
        for name in sorted(clf.class_names):
            count = raw["predicted_distribution"].get(name, 0)
            print(f"    {name:<32} {count:>3}  {'#' * count}")

        print("\n  Per-class report over the full raw dataset")
        print(
            classification_report(
                raw["y_true"],
                raw["y_pred"],
                labels=sorted(clf.class_names),
                zero_division=0,
            )
        )

    cleaned = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("y_true", "y_pred")}
        for k, v in results.items()
        if v
    }
    cleaned["checkpoint"] = {
        "path": str(clf.checkpoint_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": ckpt_sha,
        "size_bytes": ckpt_size,
        "image_size": clf.image_size,
        "confidence_threshold": clf.threshold,
        "class_count": len(clf.class_names),
    }
    return cleaned


def verify_storage_risk() -> dict:
    rule("2. Storage-risk classifier  (GradientBoosting, scikit-learn)")
    model_path = RISK_ARTIFACTS / "model.joblib"
    model = joblib.load(model_path)
    meta = json.loads((RISK_ARTIFACTS / "feature_metadata.json").read_text(encoding="utf-8"))
    features = meta["features"]

    model_sha = sha256_file(model_path)
    data_sha = sha256_file(RISK_DATASET)
    print(f"  artifact   : {model_path.relative_to(PROJECT_ROOT)}")
    print(f"  sha256     : {model_sha}")
    print(f"  estimator  : {type(model).__name__}")
    print(f"  features   : {len(features)}")

    df = pd.read_csv(RISK_DATASET)
    X = df[features].copy()
    y = df["risk_level"].map(RISK_CLASS_TO_IDX).values

    # Reproduce the exact split used by ml/training/train_storage_risk.py
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RISK_SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=(0.15 / 0.85), random_state=RISK_SEED, stratify=y_train_val
    )

    class_dist = {k: int(v) for k, v in df["risk_level"].value_counts().to_dict().items()}
    constant_features = [col for col in features if df[col].nunique(dropna=False) <= 1]

    print(f"  dataset    : {len(df)} rows -> train {len(X_train)} / val {len(X_val)} / test {len(X_test)}")
    print(f"  class mix  : {class_dist}")
    if constant_features:
        print(f"  const cols : {constant_features} (zero variance in simulation dataset)")

    test_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, test_pred)
    macro_f1 = f1_score(y_test, test_pred, average="macro", zero_division=0)
    train_accuracy = accuracy_score(y_train, model.predict(X_train))
    val_accuracy = accuracy_score(y_val, model.predict(X_val))

    print("\n  Recomputed held-out test metrics (simulation-derived labels)")
    print(f"    accuracy : {accuracy:.4f} ({int(round(accuracy * len(y_test)))}/{len(y_test)})")
    print(f"    macro F1 : {macro_f1:.4f}")
    print("\n  Confusion matrix (rows = truth, cols = prediction)")
    matrix = confusion_matrix(y_test, test_pred)
    print("               LOW  MODERATE   HIGH")
    for idx, row in enumerate(matrix):
        print(f"    {RISK_CLASSES[idx]:<9} {row[0]:>5} {row[1]:>9} {row[2]:>6}")

    scenarios = [
        ("Paracetamol at 22C, in range, no excursion", dict(
            temperature=22.0, humidity=45.0, storage_min_temp=20.0, storage_max_temp=25.0,
            temp_deviation_below=0.0, temp_deviation_above=0.0, temp_deviation_magnitude=0.0,
            excursion_duration_hours=0.0, excursion_severity_index=0.0, requires_cold_chain=0,
            is_liquid_or_injection=0, has_humidity_requirement=0, humidity_deviation=0.0,
            days_to_expiry=400, near_expiry=0), "LOW"),
        ("Paracetamol at 27C for 3h (mild heat)", dict(
            temperature=27.0, humidity=55.0, storage_min_temp=20.0, storage_max_temp=25.0,
            temp_deviation_below=0.0, temp_deviation_above=2.0, temp_deviation_magnitude=2.0,
            excursion_duration_hours=3.0, excursion_severity_index=6.0, requires_cold_chain=0,
            is_liquid_or_injection=0, has_humidity_requirement=0, humidity_deviation=0.0,
            days_to_expiry=300, near_expiry=0), "LOW"),
        ("Insulin at 9.2C for 3h (brief cold-chain excursion, sev=3.6)", dict(
            temperature=9.2, humidity=50.0, storage_min_temp=2.0, storage_max_temp=8.0,
            temp_deviation_below=0.0, temp_deviation_above=1.2, temp_deviation_magnitude=1.2,
            excursion_duration_hours=3.0, excursion_severity_index=3.6, requires_cold_chain=1,
            is_liquid_or_injection=1, has_humidity_requirement=0, humidity_deviation=0.0,
            days_to_expiry=180, near_expiry=0), "LOW"),
        ("Insulin at 35C for 24h (severe heat)", dict(
            temperature=35.0, humidity=65.0, storage_min_temp=2.0, storage_max_temp=8.0,
            temp_deviation_below=0.0, temp_deviation_above=27.0, temp_deviation_magnitude=27.0,
            excursion_duration_hours=24.0, excursion_severity_index=648.0, requires_cold_chain=1,
            is_liquid_or_injection=1, has_humidity_requirement=0, humidity_deviation=0.0,
            days_to_expiry=90, near_expiry=0), "HIGH"),
        ("Insulin frozen at -5C for 12h", dict(
            temperature=-5.0, humidity=50.0, storage_min_temp=2.0, storage_max_temp=8.0,
            temp_deviation_below=7.0, temp_deviation_above=0.0, temp_deviation_magnitude=7.0,
            excursion_duration_hours=12.0, excursion_severity_index=84.0, requires_cold_chain=1,
            is_liquid_or_injection=1, has_humidity_requirement=0, humidity_deviation=0.0,
            days_to_expiry=120, near_expiry=0), "HIGH"),
        ("In range but 10 days from expiry", dict(
            temperature=23.0, humidity=45.0, storage_min_temp=20.0, storage_max_temp=25.0,
            temp_deviation_below=0.0, temp_deviation_above=0.0, temp_deviation_magnitude=0.0,
            excursion_duration_hours=0.0, excursion_severity_index=0.0, requires_cold_chain=0,
            is_liquid_or_injection=0, has_humidity_requirement=0, humidity_deviation=0.0,
            days_to_expiry=10, near_expiry=1), "MODERATE"),
    ]

    print("\n  Scenario probes (compared against simulation rule labels)")
    scenario_rows = []
    for title, payload, rule_label in scenarios:
        frame = pd.DataFrame([[payload[c] for c in features]], columns=features)
        probs = model.predict_proba(frame)[0]
        label = RISK_CLASSES[int(np.argmax(probs))]
        verdict = "OK" if label == rule_label else f"MISMATCH (rule={rule_label})"
        print(f"    {title}: {label} (LOW {probs[0]:.3f} | MOD {probs[1]:.3f} | HIGH {probs[2]:.3f}) [{verdict}]")
        scenario_rows.append({"scenario": title, "predicted": label, "rule_label": rule_label})

    return {
        "model_sha256": model_sha,
        "dataset_sha256": data_sha,
        "splits": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "class_distribution": class_dist,
        "constant_features": constant_features,
        "test_accuracy": round(float(accuracy), 4),
        "test_macro_f1": round(float(macro_f1), 4),
        "train_accuracy": round(float(train_accuracy), 4),
        "val_accuracy": round(float(val_accuracy), 4),
        "scenarios": scenario_rows,
    }


def write_consistent_vision_artifacts(vision: dict, generated_at: str) -> None:
    """Regenerate test_metrics.json and confusion_matrix.json strictly from recomputed test results."""
    test = vision["test"]
    ckpt = vision["checkpoint"]
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    test_metrics_payload = {
        "evaluation_dataset": f"Held-out ml/datasets/test split ({test['n']} samples, canonical alphabetical class order)",
        "generated_at": generated_at,
        "generated_by": "tools/verify_models.py --write-metrics",
        "checkpoint_path": ckpt["path"],
        "checkpoint_sha256": ckpt["sha256"],
        "sample_count": test["n"],
        "class_names": test["class_names"],
        "top1_accuracy": test["top1_accuracy"],
        "top1_hits": test["top1_hits"],
        "top3_accuracy": test["top3_accuracy"],
        "top3_hits": test["top3_hits"],
        "macro_precision": test["macro_precision"],
        "macro_recall": test["macro_recall"],
        "macro_f1": test["macro_f1"],
        "weighted_precision": test["weighted_precision"],
        "weighted_recall": test["weighted_recall"],
        "weighted_f1": test["weighted_f1"],
        "mean_confidence": test["mean_confidence"],
        "below_threshold": test["below_threshold"],
        "mean_latency_ms": test["mean_latency_ms"],
        "per_class": test["per_class"],
        "confusion_matrix": test["confusion_matrix"],
    }
    cm_payload = {
        "generated_at": generated_at,
        "checkpoint_sha256": ckpt["sha256"],
        "sample_count": test["n"],
        "matrix": test["confusion_matrix"],
        "classes": test["class_names"],
    }
    (METRICS_DIR / "test_metrics.json").write_text(json.dumps(test_metrics_payload, indent=2) + "\n", encoding="utf-8")
    (METRICS_DIR / "confusion_matrix.json").write_text(json.dumps(cm_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n  Regenerated {(METRICS_DIR / 'test_metrics.json').relative_to(PROJECT_ROOT)}")
    print(f"  Regenerated {(METRICS_DIR / 'confusion_matrix.json').relative_to(PROJECT_ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify MediShelf AI model checkpoints against datasets.")
    parser.add_argument(
        "--write-metrics",
        action="store_true",
        help="Regenerate ml/artifacts/metrics/test_metrics.json and confusion_matrix.json from recomputed results.",
    )
    args = parser.parse_args()

    generated_at = datetime.now(timezone.utc).isoformat()
    vision = verify_vision()
    risk = verify_storage_risk()

    if args.write_metrics:
        write_consistent_vision_artifacts(vision, generated_at)

    rule("Summary")
    committed_vision = json.loads((METRICS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    committed_cm = json.loads((METRICS_DIR / "confusion_matrix.json").read_text(encoding="utf-8"))
    committed_risk = json.loads((RISK_ARTIFACTS / "evaluation_results.json").read_text(encoding="utf-8"))

    test = vision.get("test", {})
    print("  Vision classifier, held-out test split")
    print(f"    top-1  committed {committed_vision.get('top1_accuracy')}  |  recomputed {test.get('top1_accuracy')}")
    print(f"    top-3  committed {committed_vision.get('top3_accuracy')}  |  recomputed {test.get('top3_accuracy')}")
    print(f"    F1     committed {committed_vision.get('macro_f1')}  |  recomputed {test.get('macro_f1')}")
    raw = vision.get("raw", {})
    if raw:
        print(f"    raw all-dataset descriptive (n={raw['n']}, includes train): top-1={raw['top1_accuracy']:.4f}")

    print("\n  Storage-risk classifier, held-out test split (simulation-derived)")
    print(f"    accuracy  committed {committed_risk['test_metrics']['accuracy']:.4f}  |  recomputed {risk['test_accuracy']:.4f}")
    print(f"    macro F1  committed {committed_risk['test_metrics']['macro_f1']:.4f}  |  recomputed {risk['test_macro_f1']:.4f}")

    checks = [
        ("vision test count", test.get("n"), committed_vision.get("sample_count")),
        ("vision top-1", test.get("top1_accuracy"), committed_vision.get("top1_accuracy")),
        ("vision top-3", test.get("top3_accuracy"), committed_vision.get("top3_accuracy")),
        ("vision macro F1", test.get("macro_f1"), committed_vision.get("macro_f1")),
        ("risk accuracy", risk.get("test_accuracy"), committed_risk.get("test_metrics", {}).get("accuracy")),
        ("risk macro F1", risk.get("test_macro_f1"), committed_risk.get("test_metrics", {}).get("macro_f1")),
    ]
    disagreements = [
        label
        for label, observed, committed in checks
        if not isinstance(observed, (int, float))
        or not isinstance(committed, (int, float))
        or not math.isfinite(observed)
        or not math.isfinite(committed)
        or abs(observed - committed) > 0.0005
    ]
    if committed_cm.get("matrix") != test.get("confusion_matrix"):
        disagreements.append("separate confusion_matrix.json")
    if committed_vision.get("confusion_matrix") != test.get("confusion_matrix"):
        disagreements.append("embedded confusion_matrix in test_metrics.json")

    out = PROJECT_ROOT / "ml" / "artifacts" / "verification_report.json"
    out.write_text(
        json.dumps(
            {
                "generated_at": generated_at,
                "vision": vision,
                "storage_risk": risk,
                "integrity_status": "reconciliation_required" if disagreements else "metrics_agree",
                "disagreements": disagreements,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"\n  Wrote {out.relative_to(PROJECT_ROOT)}")
    if disagreements:
        print("  RECONCILIATION REQUIRED: " + ", ".join(disagreements))
        return 1
    print("  ALL CHECKS AGREE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

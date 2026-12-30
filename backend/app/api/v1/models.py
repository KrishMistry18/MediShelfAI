"""
Model transparency endpoint.

Reads evaluation and metadata artifacts from ml/artifacts/ and validates internal
consistency before serving vision benchmark numbers. Conflicting, stale, or missing
artifacts are withheld explicitly rather than defaulted to hardcoded numbers.
"""

from __future__ import annotations

import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, status

from app.api.v1.metric_integrity import vision_metrics_for_display
from app.schemas.models import (
    ModelsOverviewResponse,
    StorageRiskModelInfo,
    VisionModelInfo,
)
from ml.inference.classifier import CONFIDENCE_THRESHOLD

logger = logging.getLogger("medishelf.models")

router = APIRouter(prefix="/models", tags=["Model Transparency"])

# backend/app/api/v1/models.py -> repository root
PROJECT_ROOT = Path(__file__).resolve().parents[4]
ARTIFACTS = PROJECT_ROOT / "ml" / "artifacts"

VISION_CHECKPOINT = ARTIFACTS / "model" / "medicine_classifier.pt"
VISION_METADATA = ARTIFACTS / "metadata" / "metadata.json"
VISION_TEST_METRICS = ARTIFACTS / "metrics" / "test_metrics.json"
VISION_CONFUSION_MATRIX = ARTIFACTS / "metrics" / "confusion_matrix.json"

RISK_MODEL = ARTIFACTS / "storage_risk" / "model.joblib"
RISK_FEATURES = ARTIFACTS / "storage_risk" / "feature_metadata.json"
RISK_EVALUATION = ARTIFACTS / "storage_risk" / "evaluation_results.json"
RISK_TRAINING = ARTIFACTS / "storage_risk" / "training_metadata.json"

VERIFICATION_REPORT = ARTIFACTS / "verification_report.json"
MULTIMODAL_REPORT = ARTIFACTS / "multimodal_evaluation_report.json"
MULTIMODAL_TESSERACT_REPORT = ARTIFACTS / "multimodal_evaluation_tesseract_report.json"


def _active_runtime_info() -> Dict[str, Any]:
    """Reports the actual active vision backend & OCR engine without loading heavy weights."""
    import os
    from app.ocr.extractor import _resolve_ocr_engine
    from ml.inference.classifier import _resolve_backend

    vision_backend = _resolve_backend()
    ocr_engine_key = _resolve_ocr_engine()
    if ocr_engine_key == "tesseract":
        ocr_label = "Tesseract OCR"
        try:
            import pytesseract
            ver = str(pytesseract.get_tesseract_version()).splitlines()[0].strip()
            ocr_label = f"Tesseract {ver}"
        except Exception:
            pass
    else:
        ocr_label = "EasyOCR 1.7.2"

    return {
        "vision_backend": "onnxruntime" if vision_backend == "onnx" else "pytorch",
        "ocr_engine": ocr_label,
        "ocr_engine_key": ocr_engine_key,
        "inference_mode": "slim_production" if (vision_backend == "onnx" or ocr_engine_key == "tesseract") else "research_full",
        "max_concurrency": max(1, int(os.getenv("SCAN_MAX_CONCURRENCY", "1"))),
    }

DISCLAIMER = (
    "MediShelf AI is an educational and engineering-research prototype. Both models are "
    "trained on small or simulation-derived datasets, are not clinically validated, and must "
    "not be used to decide whether a medicine is safe to take or should be discarded. "
    "Always verify the physical packaging and consult a licensed pharmacist."
)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    """Returns parsed JSON, or None if the artifact is absent or unreadable."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read model artifact %s: %s", path, exc)
        return None


@lru_cache(maxsize=8)
def _sha256_cached(path_str: str, mtime_ns: int, size: int) -> str:
    h = hashlib.sha256()
    with open(path_str, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_sha256(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    try:
        st = path.stat()
        return _sha256_cached(str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _safe_vision_metrics() -> Dict[str, Any]:
    return vision_metrics_for_display(
        _read_json(VISION_TEST_METRICS) or {},
        _read_json(VERIFICATION_REPORT),
        _read_json(VISION_CONFUSION_MATRIX),
        current_checkpoint_sha256=_file_sha256(VISION_CHECKPOINT),
    )


def _build_vision_info() -> VisionModelInfo:
    metadata = _read_json(VISION_METADATA)
    test_metrics = _safe_vision_metrics()

    if metadata is None:
        return VisionModelInfo(available=False, test_metrics=test_metrics)

    checkpoint_size = VISION_CHECKPOINT.stat().st_size if VISION_CHECKPOINT.exists() else None

    return VisionModelInfo(
        available=VISION_CHECKPOINT.exists(),
        model_name=metadata.get("model_name"),
        architecture=metadata.get("architecture"),
        framework_version=metadata.get("framework_version"),
        dataset_version=metadata.get("dataset_version"),
        class_count=metadata.get("class_count"),
        class_names=metadata.get("class_names", []),
        image_size=metadata.get("image_size"),
        confidence_threshold=CONFIDENCE_THRESHOLD,
        checkpoint_size_bytes=checkpoint_size,
        training_date=metadata.get("training_date"),
        hyperparameters=metadata.get("hyperparameters", {}),
        best_val_accuracy=metadata.get("best_val_accuracy"),
        training_history=metadata.get("history", []),
        test_metrics=test_metrics,
    )


def _build_storage_risk_info() -> StorageRiskModelInfo:
    features = _read_json(RISK_FEATURES)
    evaluation = _read_json(RISK_EVALUATION) or {}
    training = _read_json(RISK_TRAINING) or {}

    if features is None:
        return StorageRiskModelInfo(available=False)

    return StorageRiskModelInfo(
        available=RISK_MODEL.exists(),
        model_name=training.get("model_name"),
        model_version=training.get("model_version"),
        algorithm=evaluation.get("selected_model") or training.get("algorithm"),
        dataset_type="simulation-derived (deterministic rule labels from monograph constraints)",
        trained_at=training.get("trained_at"),
        dataset_samples=training.get("dataset_samples"),
        splits=training.get("splits", {}),
        random_seed=training.get("random_seed"),
        features=features.get("features", []),
        feature_importances=features.get("feature_importances", {}),
        target_classes=features.get("classes", []),
        model_parameters=training.get("model_parameters", {}),
        validation_comparison=evaluation.get("validation_comparison", {}),
        test_metrics=evaluation.get("test_metrics", {}),
        confusion_matrix=evaluation.get("confusion_matrix", {}),
        per_class_metrics=evaluation.get("per_class_metrics", {}),
    )


def _build_limitations(vision: VisionModelInfo, risk: StorageRiskModelInfo) -> list[str]:
    """Caveats derived directly from artifacts, never hand-fabricated claims."""
    notes: list[str] = []

    integrity_status = vision.test_metrics.get("integrity_status")
    if integrity_status in {"unverified", "stale"}:
        notes.append(
            "Vision benchmark artifacts conflict, are incomplete, or are stale relative to the active "
            "checkpoint. Accuracy figures are withheld until reproduced with tools/verify_models.py."
        )
        notes.extend(vision.test_metrics.get("integrity_issues", []))

    sample_count = vision.test_metrics.get("sample_count")
    if sample_count and vision.class_count:
        per_class = sample_count / vision.class_count
        notes.append(
            f"The vision test split holds {sample_count} images across {vision.class_count} classes "
            f"({per_class:.0f} per class). At that size a single image changes top-1 accuracy by "
            f"{100 / sample_count:.1f} percentage points, so treat the figure as indicative only."
        )

    top1 = vision.test_metrics.get("top1_accuracy")
    top3 = vision.test_metrics.get("top3_accuracy")
    if top1 is not None and top3 is not None:
        notes.append(
            f"Held-out top-1 accuracy is {top1 * 100:.1f}% while top-3 is {top3 * 100:.1f}%. "
            "The vision model alone should not be trusted for autonomous identification; pair it "
            "with OCR label extraction and manual review of the physical package."
        )

    if vision.best_val_accuracy is not None and vision.training_history:
        final_train_acc = vision.training_history[-1].get("train_acc")
        if final_train_acc is not None:
            notes.append(
                f"Historical training history recorded {final_train_acc * 100:.1f}% final train accuracy "
                f"vs {vision.best_val_accuracy * 100:.1f}% recorded best validation accuracy. "
                "The large train/unseen generalization gap reflects small sample size, repackager label "
                "template similarity, and cohort shift across dataset versions."
            )

    if risk.available:
        top_feature = next(iter(risk.feature_importances), None)
        if top_feature:
            weight = risk.feature_importances[top_feature]
            notes.append(
                f"The storage-risk model is driven primarily by '{top_feature}' "
                f"({weight * 100:.1f}% of total importance), which is temperature deviation multiplied by "
                "exposure hours. Brief excursions therefore score LOW risk even when they breach the "
                "monograph limit — always read the deterministic compliance verdict alongside it."
            )
        notes.append(
            "Storage-risk accuracy near 100% reflects labels generated by deterministic Python threshold "
            "rules (not Arrhenius kinetic equations or real stability trials). It measures how closely "
            "GradientBoosting approximated those synthetic rules."
        )

    return notes


@router.get(
    "",
    response_model=ModelsOverviewResponse,
    status_code=status.HTTP_200_OK,
    summary="Model architectures, training provenance, and validated benchmark artifacts",
    description=(
        "Returns metadata and evaluation metrics for both inference tracks, read directly from "
        "ml/artifacts/. Conflicting, stale, or missing vision metrics are withheld explicitly."
    ),
)
def get_models_overview() -> ModelsOverviewResponse:
    vision = _build_vision_info()
    storage_risk = _build_storage_risk_info()

    return ModelsOverviewResponse(
        vision=vision,
        storage_risk=storage_risk,
        independent_verification=_read_json(VERIFICATION_REPORT),
        multimodal_evaluation=_read_json(MULTIMODAL_REPORT),
        multimodal_evaluation_tesseract=_read_json(MULTIMODAL_TESSERACT_REPORT),
        runtime=_active_runtime_info(),
        limitations=_build_limitations(vision, storage_risk),
        disclaimer=DISCLAIMER,
    )


@router.get(
    "/status",
    status_code=status.HTTP_200_OK,
    summary="Runtime status and artifact availability of inference models",
)
def get_models_status() -> Dict[str, Any]:
    vision_exists = VISION_CHECKPOINT.exists()
    risk_exists = RISK_MODEL.exists()
    vision_meta = _read_json(VISION_METADATA) or {}
    risk_features = _read_json(RISK_FEATURES) or {}
    risk_eval = _read_json(RISK_EVALUATION) or {}
    risk_train = _read_json(RISK_TRAINING) or {}
    return {
        "status": "healthy" if (vision_exists and risk_exists) else "degraded",
        "runtime": _active_runtime_info(),
        "vision_model": {
            "loaded": vision_exists,
            "architecture": vision_meta.get("architecture"),
            "weights_path": "ml/artifacts/model/medicine_classifier.pt",
            "file_size_bytes": VISION_CHECKPOINT.stat().st_size if vision_exists else None,
            "sha256": _file_sha256(VISION_CHECKPOINT),
            "classes": vision_meta.get("class_count"),
        },
        "storage_risk_model": {
            "loaded": risk_exists,
            "algorithm": risk_eval.get("selected_model") or risk_train.get("algorithm"),
            "model_path": "ml/artifacts/storage_risk/model.joblib",
            "file_size_bytes": RISK_MODEL.stat().st_size if risk_exists else None,
            "sha256": _file_sha256(RISK_MODEL),
            "features_count": len(risk_features.get("features", [])) if risk_features else None,
        },
    }


@router.get(
    "/vision/metrics",
    status_code=status.HTTP_200_OK,
    summary="Detailed benchmark metrics for visual packaging classifier",
)
def get_vision_metrics() -> Dict[str, Any]:
    test_metrics = _safe_vision_metrics()
    metadata = _read_json(VISION_METADATA) or {}

    sample_count = test_metrics.get("sample_count")
    class_count = metadata.get("class_count")
    return {
        "model_name": metadata.get("model_name"),
        "architecture": metadata.get("architecture"),
        "top1_accuracy": test_metrics.get("top1_accuracy"),
        "top3_accuracy": test_metrics.get("top3_accuracy"),
        "macro_precision": test_metrics.get("macro_precision"),
        "macro_recall": test_metrics.get("macro_recall"),
        "macro_f1": test_metrics.get("macro_f1"),
        "sample_count": sample_count,
        "class_count": class_count,
        "per_class": test_metrics.get("per_class", {}),
        "confusion_matrix": test_metrics.get("confusion_matrix", []),
        "integrity_status": test_metrics.get("integrity_status"),
        "integrity_issues": test_metrics.get("integrity_issues", []),
        "classes": metadata.get("class_names", []),
        "sample_size_limitation_warning": (
            f"The evaluation test split contains {sample_count} samples across {class_count} classes. "
            "Metrics are indicative closed-set benchmarks and should not be interpreted as open-world coverage."
            if sample_count and class_count
            else "Vision benchmark sample count or class count unavailable."
        ),
    }


@router.get(
    "/multimodal/metrics",
    status_code=status.HTTP_200_OK,
    summary="Saved end-to-end multimodal (PyTorch + EasyOCR research) evaluation report",
)
def get_multimodal_metrics() -> Dict[str, Any]:
    report = _read_json(MULTIMODAL_REPORT)
    if report is None:
        return {
            "available": False,
            "message": "No end-to-end multimodal evaluation artifact found.",
        }
    return {"available": True, **report}


@router.get(
    "/multimodal/tesseract/metrics",
    status_code=status.HTTP_200_OK,
    summary="Saved end-to-end multimodal (ONNX Runtime + Tesseract production) evaluation report",
)
def get_multimodal_tesseract_metrics() -> Dict[str, Any]:
    report = _read_json(MULTIMODAL_TESSERACT_REPORT)
    if report is None:
        return {
            "available": False,
            "message": "No Tesseract multimodal evaluation artifact found.",
        }
    return {"available": True, **report}


@router.get(
    "/storage-risk/metrics",
    status_code=status.HTTP_200_OK,
    summary="Benchmark evaluation and feature importances for storage risk model",
)
def get_storage_risk_metrics() -> Dict[str, Any]:
    features = _read_json(RISK_FEATURES) or {}
    evaluation = _read_json(RISK_EVALUATION) or {}
    training = _read_json(RISK_TRAINING) or {}
    samples = training.get("dataset_samples")
    sample_phrase = f"{samples:,} samples" if isinstance(samples, int) else "simulation-derived samples"

    return {
        "model_name": training.get("model_name"),
        "model_version": training.get("model_version"),
        "algorithm": evaluation.get("selected_model") or training.get("algorithm"),
        "dataset_samples": samples,
        "test_metrics": evaluation.get("test_metrics", {}),
        "validation_comparison": evaluation.get("validation_comparison", {}),
        "feature_importances": features.get("feature_importances", {}),
        "per_class_metrics": evaluation.get("per_class_metrics", {}),
        "confusion_matrix": evaluation.get("confusion_matrix", {}),
        "synthetic_data_disclaimer": (
            f"Labels in this benchmark were generated via deterministic threshold rules ({sample_phrase}), "
            "not empirical pharmaceutical stability testing or Arrhenius laboratory trials. Metrics measure "
            "model alignment with those synthetic rules."
        ),
    }


@router.get(
    "/datasets",
    status_code=status.HTTP_200_OK,
    summary="Dataset provenance, sample counts, and split distributions",
)
def get_datasets_info() -> Dict[str, Any]:
    manifest_path = PROJECT_ROOT / "data" / "medicines" / "ingestion_manifest.json"
    manifest = _read_json(manifest_path) or {}
    risk_train = _read_json(RISK_TRAINING) or {}
    vision_meta = _read_json(VISION_METADATA) or {}
    saved_vision = (_read_json(VERIFICATION_REPORT) or {}).get("vision", {})
    saved_splits = {key: (saved_vision.get(key) or {}).get("n") for key in ("train", "val", "test")}

    return {
        "medicine_knowledge_catalogue": {
            "authority": "NLM RxNorm & FDA DailyMed",
            "source_version": manifest.get("source_version"),
            "total_records": manifest.get("accepted_records_total"),
            "breakdown": manifest.get("breakdown", {}),
            "provenance_policy": manifest.get("storage_metadata_policy"),
        },
        "storage_risk_dataset": {
            "dataset_type": "simulation-derived (deterministic rule labels from monograph constraints)",
            "total_samples": risk_train.get("dataset_samples"),
            "splits": risk_train.get("splits"),
            "provenance": "Generated via ml/data/generate_storage_risk_dataset.py",
            "is_synthetic": True,
        },
        "computer_vision_dataset": {
            "model_architecture": vision_meta.get("architecture"),
            "class_count": vision_meta.get("class_count"),
            "test_sample_count": saved_splits["test"],
            "total_images": (saved_vision.get("raw") or {}).get("n"),
            "splits": saved_splits,
            "sample_counts_source": "Saved verification report (ml/artifacts/verification_report.json)",
            "classes": vision_meta.get("class_names", []),
            "is_synthetic": False,
        },
    }


@router.get(
    "/health",
    status_code=status.HTTP_200_OK,
    summary="Model health status",
)
def get_models_health() -> Dict[str, Any]:
    vision_ok = VISION_CHECKPOINT.exists()
    risk_ok = RISK_MODEL.exists()
    return {
        "status": "healthy" if (vision_ok and risk_ok) else "degraded",
        "vision_checkpoint": "ready" if vision_ok else "missing",
        "storage_risk_checkpoint": "ready" if risk_ok else "missing",
    }

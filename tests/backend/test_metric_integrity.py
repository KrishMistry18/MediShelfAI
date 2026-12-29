"""Tests for benchmark metric consistency and artifact integrity guarding."""

from app.api.v1.metric_integrity import vision_metrics_for_display


def _fixture():
    reported = {
        "sample_count": 4,
        "class_names": ["class_a", "class_b"],
        "top1_accuracy": 0.75,
        "top3_accuracy": 1.0,
        "macro_precision": 0.8333,
        "macro_recall": 0.75,
        "macro_f1": 0.7333,
        "per_class": {
            "class_a": {"precision": 0.6667, "recall": 1.0, "f1-score": 0.8, "support": 2},
            "class_b": {"precision": 1.0, "recall": 0.5, "f1-score": 0.6667, "support": 2},
        },
        "confusion_matrix": [[2, 0], [1, 1]],
        "multimodal_fusion_accuracy": 0.99,
        "storage_risk_accuracy": 0.9956,
        "checkpoint_sha256": "abc123",
    }
    verification = {
        "vision": {
            "checkpoint": {"sha256": "abc123"},
            "test": {
                "n": 4,
                "top1_accuracy": 0.75,
                "top3_accuracy": 1.0,
                "macro_f1": 0.7333,
            },
        }
    }
    return reported, verification


def test_consistent_saved_artifacts_strip_unvalidated_fusion_and_risk():
    reported, verified = _fixture()
    result = vision_metrics_for_display(
        reported,
        verified,
        {"matrix": reported["confusion_matrix"]},
        current_checkpoint_sha256="abc123",
    )
    assert result["integrity_status"] == "consistent_saved_artifacts"
    assert result["top1_accuracy"] == 0.75
    assert "multimodal_fusion_accuracy" not in result
    assert "storage_risk_accuracy" not in result


def test_non_countable_accuracy_withheld():
    reported, verified = _fixture()
    reported["top1_accuracy"] = 0.91
    result = vision_metrics_for_display(reported, verified)
    assert result["integrity_status"] == "unverified"
    assert "top1_accuracy" not in result
    assert "confusion_matrix" not in result


def test_missing_verification_withheld():
    reported, _ = _fixture()
    assert vision_metrics_for_display(reported, None)["integrity_status"] == "unverified"


def test_inconsistent_independent_result_withheld():
    reported, verified = _fixture()
    verified["vision"]["test"]["top1_accuracy"] = 0.5
    assert vision_metrics_for_display(reported, verified)["integrity_status"] == "unverified"


def test_conflicting_confusion_matrix_withheld():
    reported, verified = _fixture()
    result = vision_metrics_for_display(reported, verified, {"matrix": [[1, 1], [1, 1]]})
    assert result["integrity_status"] == "unverified"


def test_impossible_per_class_recall_withheld():
    reported, verified = _fixture()
    reported["per_class"]["class_b"]["recall"] = 0.9
    result = vision_metrics_for_display(reported, verified, {"matrix": reported["confusion_matrix"]})
    assert result["integrity_status"] == "unverified"
    assert any("per_class[class_b].recall" in issue for issue in result["integrity_issues"])


def test_stale_checkpoint_sha256_flagged():
    reported, verified = _fixture()
    result = vision_metrics_for_display(
        reported,
        verified,
        {"matrix": reported["confusion_matrix"]},
        current_checkpoint_sha256="different_sha",
    )
    assert result["integrity_status"] == "stale"
    assert "top1_accuracy" not in result
    assert any("SHA-256" in issue for issue in result["integrity_issues"])

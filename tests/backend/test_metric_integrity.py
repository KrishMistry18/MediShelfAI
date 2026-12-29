from app.api.v1.metric_integrity import vision_metrics_for_display


def fixture():
    reported = {
        "sample_count": 4,
        "top1_accuracy": 0.75,
        "top3_accuracy": 1.0,
        "macro_f1": 0.7333,
        "confusion_matrix": [[2, 0], [1, 1]],
        "multimodal_fusion_accuracy": 0.99,
    }
    verification = {"vision": {"test": {
        "n": 4, "top1_accuracy": 0.75, "top3_accuracy": 1.0, "macro_f1": 0.7333,
    }}}
    return reported, verification


def test_consistent_saved_artifacts_do_not_validate_fusion():
    reported, verified = fixture()
    result = vision_metrics_for_display(reported, verified, {"matrix": reported["confusion_matrix"]})
    assert result["integrity_status"] == "consistent_saved_artifacts"
    assert result["top1_accuracy"] == 0.75
    assert "multimodal_fusion_accuracy" not in result


def test_non_countable_accuracy_withheld():
    reported, verified = fixture()
    reported["top1_accuracy"] = 0.91
    result = vision_metrics_for_display(reported, verified)
    assert result["integrity_status"] == "unverified"
    assert "top1_accuracy" not in result
    assert "confusion_matrix" not in result


def test_missing_verification_withheld():
    reported, _ = fixture()
    assert vision_metrics_for_display(reported, None)["integrity_status"] == "unverified"


def test_inconsistent_independent_result_withheld():
    reported, verified = fixture()
    verified["vision"]["test"]["top1_accuracy"] = 0.5
    assert vision_metrics_for_display(reported, verified)["integrity_status"] == "unverified"


def test_conflicting_confusion_matrix_withheld():
    reported, verified = fixture()
    result = vision_metrics_for_display(reported, verified, {"matrix": [[1, 1], [1, 1]]})
    assert result["integrity_status"] == "unverified"

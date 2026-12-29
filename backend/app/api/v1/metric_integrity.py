"""Validate the internal consistency of saved vision metrics without running inference.

A consistent artifact set is not proof of fresh checkpoint validation. Missing or
conflicting evidence is withheld from the public API rather than treated as zero.
"""
from math import isfinite
from typing import Any


def _countable(value: Any, n: int) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
        and 0 <= value <= 1
        and abs(value - round(value * n) / n) <= 0.00005
    )


def _matrix_stats(matrix: Any) -> tuple[int, int] | None:
    if not isinstance(matrix, list) or not matrix:
        return None
    size = len(matrix)
    if any(
        not isinstance(row, list)
        or len(row) != size
        or any(type(value) is not int or value < 0 for value in row)
        for row in matrix
    ):
        return None
    return sum(sum(row) for row in matrix), sum(matrix[i][i] for i in range(size))


def vision_metrics_for_display(
    reported: dict,
    verification: dict | None,
    separate_matrix: dict | None = None,
) -> dict:
    """Withhold disputed scores and matrices, preserving the reported sample context."""
    issues: list[str] = []
    n = reported.get("sample_count")
    if type(n) is not int or n <= 0:
        issues.append("Missing or invalid held-out sample count.")
        n = None

    if n:
        for key in ("top1_accuracy", "top3_accuracy"):
            if not _countable(reported.get(key), n):
                issues.append(f"{key} is not a whole-example proportion for n={n}.")
        if _countable(reported.get("top1_accuracy"), n) and _countable(reported.get("top3_accuracy"), n) and reported["top3_accuracy"] < reported["top1_accuracy"]:
            issues.append("Top-3 accuracy cannot be lower than top-1 accuracy.")
        stats = _matrix_stats(reported.get("confusion_matrix"))
        if stats is None or stats[0] != n or (
            isinstance(reported.get("top1_accuracy"), (int, float))
            and abs(stats[1] / n - reported["top1_accuracy"]) > 0.00005
        ):
            issues.append("Embedded confusion matrix disagrees with the reported test count or top-1 accuracy.")
        if separate_matrix is not None and separate_matrix.get("matrix") != reported.get("confusion_matrix"):
            issues.append("The separate confusion matrix differs from the embedded held-out matrix.")

    saved_vision = (verification or {}).get("vision") or {}
    saved_test = saved_vision.get("test", {}) if isinstance(saved_vision, dict) else {}
    if not isinstance(saved_test, dict) or not saved_test:
        issues.append("No saved independent vision test result is available.")
    elif saved_test.get("n") != n or any(
        not isinstance(saved_test.get(key), (int, float))
        or not isinstance(reported.get(key), (int, float))
        or abs(saved_test[key] - reported[key]) > 0.00005
        for key in ("top1_accuracy", "top3_accuracy", "macro_f1")
    ):
        issues.append("Reported vision metrics disagree with the saved independent test result.")

    if issues:
        return {
            "sample_count": n,
            "class_names": reported.get("class_names", []),
            "integrity_status": "unverified",
            "integrity_issues": issues,
        }

    # The vision-only verification harness does not validate end-to-end fusion.
    safe = {
        key: value for key, value in reported.items()
        if key not in {"multimodal_fusion_accuracy", "storage_risk_accuracy"}
    }
    safe["integrity_status"] = "consistent_saved_artifacts"
    safe["integrity_issues"] = []
    return safe

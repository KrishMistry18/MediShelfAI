"""Validate the internal consistency of saved vision evaluation artifacts.

A consistent artifact set is not proof of fresh checkpoint validation on its own:
if verification_report.json records a checkpoint SHA-256, it is compared against
the active checkpoint bytes on disk so stale artifacts are flagged explicitly.
Missing, stale, or conflicting evidence is withheld rather than defaulted to zero.
"""

from __future__ import annotations

from math import isfinite
from typing import Any, Optional


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _countable(value: Any, n: int) -> bool:
    return _is_number(value) and 0.0 <= value <= 1.0 and abs(value - round(value * n) / n) <= 0.00005


def _matrix_stats(matrix: Any) -> tuple[int, int, list[int], list[int]] | None:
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
    row_sums = [sum(row) for row in matrix]
    col_sums = [sum(matrix[r][c] for r in range(size)) for c in range(size)]
    total = sum(row_sums)
    correct = sum(matrix[i][i] for i in range(size))
    return total, correct, row_sums, col_sums


def _check_per_class(
    reported: dict[str, Any],
    matrix: list[list[int]],
    row_sums: list[int],
    col_sums: list[int],
) -> list[str]:
    issues: list[str] = []
    class_names = reported.get("class_names")
    per_class = reported.get("per_class")
    if not isinstance(per_class, dict) or not per_class:
        return issues
    if not isinstance(class_names, list) or len(class_names) != len(matrix):
        issues.append("class_names length does not match confusion matrix dimensions.")
        return issues

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    for idx, cls in enumerate(class_names):
        entry = per_class.get(cls)
        if not isinstance(entry, dict):
            continue
        tp = matrix[idx][idx]
        support = row_sums[idx]
        pred_count = col_sums[idx]
        exp_p = (tp / pred_count) if pred_count else 0.0
        exp_r = (tp / support) if support else 0.0
        exp_f1 = (2 * exp_p * exp_r / (exp_p + exp_r)) if (exp_p + exp_r) else 0.0
        precisions.append(exp_p)
        recalls.append(exp_r)
        f1s.append(exp_f1)

        if "support" in entry and entry["support"] != support:
            issues.append(f"per_class[{cls}].support disagrees with confusion matrix row sum.")
        if "precision" in entry and (not _is_number(entry["precision"]) or abs(entry["precision"] - exp_p) > 0.0015):
            issues.append(f"per_class[{cls}].precision disagrees with confusion matrix.")
        if "recall" in entry and (not _is_number(entry["recall"]) or abs(entry["recall"] - exp_r) > 0.0015):
            issues.append(f"per_class[{cls}].recall disagrees with confusion matrix.")
        f1_val = entry.get("f1-score", entry.get("f1_score"))
        if f1_val is not None and (not _is_number(f1_val) or abs(f1_val - exp_f1) > 0.0015):
            issues.append(f"per_class[{cls}].f1-score disagrees with confusion matrix.")

    if len(precisions) == len(matrix):
        for key, exp_avg in (
            ("macro_precision", sum(precisions) / len(precisions)),
            ("macro_recall", sum(recalls) / len(recalls)),
            ("macro_f1", sum(f1s) / len(f1s)),
        ):
            val = reported.get(key)
            if val is not None and (not _is_number(val) or abs(val - exp_avg) > 0.0015):
                issues.append(f"{key} disagrees with confusion matrix macro average.")
    return issues


def vision_metrics_for_display(
    reported: dict[str, Any],
    verification: dict[str, Any] | None,
    separate_matrix: dict[str, Any] | None = None,
    current_checkpoint_sha256: Optional[str] = None,
) -> dict[str, Any]:
    """Withhold disputed, stale, or incomplete scores while preserving sample context."""
    issues: list[str] = []
    stale = False

    n = reported.get("sample_count")
    if type(n) is not int or n <= 0:
        issues.append("Missing or invalid held-out sample count.")
        n = None

    matrix = reported.get("confusion_matrix")
    stats = _matrix_stats(matrix)
    if n:
        for key in ("top1_accuracy", "top3_accuracy"):
            if not _countable(reported.get(key), n):
                issues.append(f"{key} is not a whole-example proportion for n={n}.")
        if (
            _countable(reported.get("top1_accuracy"), n)
            and _countable(reported.get("top3_accuracy"), n)
            and reported["top3_accuracy"] < reported["top1_accuracy"]
        ):
            issues.append("Top-3 accuracy cannot be lower than top-1 accuracy.")
        if stats is None or stats[0] != n or (
            _is_number(reported.get("top1_accuracy"))
            and abs(stats[1] / n - reported["top1_accuracy"]) > 0.00005
        ):
            issues.append("Embedded confusion matrix disagrees with the reported test count or top-1 accuracy.")
        elif isinstance(matrix, list):
            issues.extend(_check_per_class(reported, matrix, stats[2], stats[3]))

        if separate_matrix is not None and separate_matrix.get("matrix") != matrix:
            issues.append("The separate confusion matrix differs from the embedded held-out matrix.")

    saved_vision = (verification or {}).get("vision") or {}
    saved_test = saved_vision.get("test", {}) if isinstance(saved_vision, dict) else {}
    if not isinstance(saved_test, dict) or not saved_test:
        issues.append("No saved independent vision test result is available.")
    elif saved_test.get("n") != n or any(
        not _is_number(saved_test.get(key))
        or not _is_number(reported.get(key))
        or abs(saved_test[key] - reported[key]) > 0.00005
        for key in ("top1_accuracy", "top3_accuracy", "macro_f1")
    ):
        issues.append("Reported vision metrics disagree with the saved independent test result.")

    # Detect stale verification report when checkpoint SHA-256 is tracked
    if current_checkpoint_sha256 and isinstance(saved_vision, dict):
        ver_ckpt = saved_vision.get("checkpoint")
        if isinstance(ver_ckpt, dict) and ver_ckpt.get("sha256"):
            if ver_ckpt["sha256"] != current_checkpoint_sha256:
                stale = True
                issues.append(
                    "Saved verification report targets a different checkpoint SHA-256 than the active model on disk."
                )

    rep_ckpt_sha = reported.get("checkpoint_sha256")
    if current_checkpoint_sha256 and rep_ckpt_sha and rep_ckpt_sha != current_checkpoint_sha256:
        stale = True
        issues.append(
            "Reported test metrics target a different checkpoint SHA-256 than the active model on disk."
        )

    if issues:
        return {
            "sample_count": n,
            "class_names": reported.get("class_names", []),
            "integrity_status": "stale" if stale and len(issues) == sum("SHA-256" in i for i in issues) else "unverified",
            "integrity_issues": issues,
        }

    # The vision-only verification harness does not validate end-to-end fusion or storage risk.
    safe = {
        key: value
        for key, value in reported.items()
        if key not in {"multimodal_fusion_accuracy", "storage_risk_accuracy"}
    }
    safe["integrity_status"] = "consistent_saved_artifacts"
    safe["integrity_issues"] = []
    return safe

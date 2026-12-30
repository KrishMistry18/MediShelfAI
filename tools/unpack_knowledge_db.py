"""Unpack and verify the committed compressed medicine knowledge database.

Decompresses data/medicines/medicine_knowledge.db.gz -> medicine_knowledge.db,
verifies its exact SHA-256 checksum, SQLite integrity, expected table counts,
FTS5 index responsiveness, RxNorm provenance (NULL storage bounds), and the
presence of all required model artifacts.

Usage:
  python tools/unpack_knowledge_db.py
  python tools/unpack_knowledge_db.py --remove-archive
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_DB_SHA256 = "da90287e76fead7ae66020b2e9536648d4af0de9021921d067d3f8dfc0ff1f82"
EXPECTED_MASTER_COUNT = 27326
EXPECTED_INGREDIENT_COUNT = 40417
EXPECTED_RXNORM_NULL_COUNT = 27301

REQUIRED_ARTIFACTS = (
    "ml/artifacts/model/medicine_classifier.pt",
    "ml/artifacts/storage_risk/model.joblib",
    "ml/artifacts/metadata/metadata.json",
    "ml/artifacts/metrics/test_metrics.json",
    "ml/artifacts/metrics/confusion_matrix.json",
    "ml/artifacts/verification_report.json",
    "ml/artifacts/multimodal_evaluation_report.json",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Unpack and verify MediShelf AI knowledge DB and model artifacts.")
    parser.add_argument("--remove-archive", action="store_true", help="Remove .db.gz after successful verification.")
    args = parser.parse_args()

    gz_path = PROJECT_ROOT / "data" / "medicines" / "medicine_knowledge.db.gz"
    db_path = PROJECT_ROOT / "data" / "medicines" / "medicine_knowledge.db"

    if not db_path.exists():
        if not gz_path.exists():
            print(f"ERROR: Neither {db_path} nor {gz_path} exists.", file=sys.stderr)
            return 1
        tmp_path = db_path.with_suffix(".db.tmp")
        digest = hashlib.sha256()
        with gzip.open(gz_path, "rb") as src, tmp_path.open("wb") as dst:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                digest.update(chunk)
                dst.write(chunk)
        actual_sha = digest.hexdigest()
        if actual_sha != EXPECTED_DB_SHA256:
            tmp_path.unlink(missing_ok=True)
            print(f"ERROR: SHA-256 mismatch: expected {EXPECTED_DB_SHA256}, got {actual_sha}", file=sys.stderr)
            return 1
        tmp_path.replace(db_path)
    else:
        digest = hashlib.sha256()
        with db_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        actual_sha = digest.hexdigest()
        if actual_sha != EXPECTED_DB_SHA256:
            print(f"ERROR: Existing DB SHA-256 mismatch: expected {EXPECTED_DB_SHA256}, got {actual_sha}", file=sys.stderr)
            return 1

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        master_count = conn.execute("SELECT COUNT(*) FROM medicines_master").fetchone()[0]
        ing_count = conn.execute("SELECT COUNT(*) FROM ingredient_index").fetchone()[0]
        fts_hits = conn.execute("SELECT COUNT(*) FROM medicines_fts WHERE medicines_fts MATCH 'amoxicillin*'").fetchone()[0]
        rxn_null = conn.execute(
            "SELECT COUNT(*) FROM medicines_master WHERE source_name = 'RxNorm' AND storage_min_temperature IS NULL"
        ).fetchone()[0]
    finally:
        conn.close()

    assert integrity == "ok", f"SQLite integrity check failed: {integrity}"
    assert master_count == EXPECTED_MASTER_COUNT, f"Expected {EXPECTED_MASTER_COUNT} master rows, got {master_count}"
    assert ing_count == EXPECTED_INGREDIENT_COUNT, f"Expected {EXPECTED_INGREDIENT_COUNT} ingredient rows, got {ing_count}"
    assert fts_hits > 0, "FTS5 index returned 0 hits for 'amoxicillin*'"
    assert rxn_null == EXPECTED_RXNORM_NULL_COUNT, f"Expected {EXPECTED_RXNORM_NULL_COUNT} RxNorm NULL rows, got {rxn_null}"

    missing = [rel for rel in REQUIRED_ARTIFACTS if not (PROJECT_ROOT / rel).exists()]
    assert not missing, f"Missing required model artifacts: {missing}"

    if args.remove_archive and gz_path.exists():
        gz_path.unlink()

    print(
        f"Verified {db_path.name}: {master_count} master records, {ing_count} ingredient rows, "
        f"{rxn_null} RxNorm NULL-bound records, FTS5 amoxicillin*={fts_hits}, "
        f"SHA-256={actual_sha}, size={db_path.stat().st_size} bytes, "
        f"{len(REQUIRED_ARTIFACTS)}/{len(REQUIRED_ARTIFACTS)} model artifacts present."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

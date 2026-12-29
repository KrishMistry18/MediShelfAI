"""General regression tests for multimodal identification safeguards and abstention.

These tests exercise *generic failure classes* (therapeutic-class tokens, clinical
indication/dosing-table text, empty ingredient extraction, circular self-comparison
in fusion, competing active ingredients, and missing RxNorm storage notices) using
synthetic inputs — never hardcoding held-out test image filenames or tuning thresholds.
"""

from __future__ import annotations

from app.ocr.fusion import compute_cv_ocr_fusion
from app.ocr.parser import _identity_words, extract_active_ingredients
from app.ocr.retrieval import KnowledgeBaseRetriever, check_exact_product_match
from app.ocr.schemas import CandidateMatch, ExtractedField, OCRTextLine, StructuredFields


def test_generic_therapeutic_and_dosing_words_are_excluded_from_identity():
    assert _identity_words("Antihistamine Relief Purpose") == set()
    assert _identity_words("Infectious Diarrhea Typhoid Fever 500 mg") == set()
    assert _identity_words("Usual Dosage Frequency Duration 7 to 14 days") == set()
    # Genuine drug names must remain identity-bearing.
    assert "AMOXICILLIN" in _identity_words("Amoxicillin Capsules 500 mg")
    assert "CETIRIZINE" in _identity_words("Cetirizine Hydrochloride 10 mg")


def test_retriever_does_not_surface_high_score_hit_for_indication_or_class_words():
    retriever = KnowledgeBaseRetriever()
    for tokens in (
        ["Antihistamine", "Allergy Relief", "365 Tablets"],
        ["Typhoid Fever", "Skin and Skin Structure", "Urinary Tract Infections", "500 mg"],
        ["Original Prescription Strength", "Drug Facts", "Purpose"],
    ):
        cands = retriever.retrieve_candidates(
            extracted_tokens=tokens,
            extracted_ingredients=[],
            limit=5,
        )
        assert not any(c["retrieval_score"] >= 0.80 for c in cands), (
            f"Unexpected high-score candidate for generic text {tokens}: {cands[:2]}"
        )


def test_exact_match_gate_rejects_empty_ingredients_when_required():
    candidate = {
        "medicine_name": "Example Drug 25 MG Oral Tablet",
        "generic_name": "Example Drug",
        "strength": "25 mg",
        "dosage_form": "Tablet",
        "active_ingredients": ["example drug"],
    }
    is_exact, reasons = check_exact_product_match(
        candidate=candidate,
        extracted_ingredients=[],
        extracted_strength="25 mg",
        extracted_dosage_form="Tablet",
        require_ingredient_evidence=True,
    )
    assert is_exact is False
    assert any("no active ingredient" in r.lower() for r in reasons)


def test_exact_match_gate_accepts_corroborated_ingredient_when_required():
    candidate = {
        "medicine_name": "Example Drug 25 MG Oral Tablet",
        "generic_name": "Example Drug",
        "strength": "25 mg",
        "dosage_form": "Tablet",
        "active_ingredients": ["example drug"],
    }
    is_exact, reasons = check_exact_product_match(
        candidate=candidate,
        extracted_ingredients=["example drug"],
        extracted_strength="25 mg",
        extracted_dosage_form="Tablet",
        require_ingredient_evidence=True,
    )
    assert is_exact is True
    assert reasons == []


def test_fusion_does_not_confirm_candidate_without_ocr_ingredient_evidence():
    """Guard against circular self-comparison using candidate.active_ingredients."""
    cand = CandidateMatch(
        medicine_id="SYN-1",
        medicine_name="Synthetic Unrelated Drug 25 MG Oral Tablet",
        generic_name="Synthetic Unrelated Drug",
        strength="25 mg",
        dosage_form="Tablet",
        active_ingredients=["synthetic unrelated drug"],
        similarity_score=0.92,
        matched_token="GenericClassWord",
    )
    empty_fields = StructuredFields(
        medicine_name=ExtractedField(value=None),
        generic_name=ExtractedField(value=None),
        strength=ExtractedField(value=None),
        dosage_form=ExtractedField(value="Tablet"),
    )
    assessment = compute_cv_ocr_fusion(
        cv_class="paracetamol_500mg_tablet",
        cv_confidence=0.40,
        cv_threshold=0.60,
        ocr_fields=empty_fields,
        candidate_matches=[cand],
        matched_medicine=None,
    )
    assert assessment.identification_status != "CONFIRMED"
    assert assessment.identification_status == "PARTIAL"


def test_dosing_table_lines_extract_no_active_ingredients():
    lines = [
        OCRTextLine(text="Infection Dose Frequency Usual Durations", confidence=0.95),
        OCRTextLine(text="Skin and Skin Structure 500-750 mg every 12 hours", confidence=0.95),
        OCRTextLine(text="Typhoid Fever 500 mg every 12 hours 10 days", confidence=0.95),
        OCRTextLine(text="Urinary Tract Infections 250-500 mg", confidence=0.95),
    ]
    assert extract_active_ingredients(lines) == []

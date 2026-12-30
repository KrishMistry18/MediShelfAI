"""General regression tests for multimodal identification safeguards and abstention.

These tests exercise *generic failure classes* (therapeutic-class tokens, clinical
indication/dosing-table text, empty ingredient extraction, circular self-comparison
in fusion, competing active ingredients, and missing RxNorm storage notices) using
synthetic inputs — never hardcoding held-out test image filenames or tuning thresholds.
"""

from __future__ import annotations

from app.ocr.fusion import compute_cv_ocr_fusion
from app.ocr.parser import _identity_words, extract_active_ingredients, extract_expiry_date, extract_release_type
from app.ocr.retrieval import (
    KnowledgeBaseRetriever,
    check_exact_product_match,
    evaluate_exact_product_evidence,
)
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


def test_exact_product_requires_strength_dosage_form_and_release_profile():
    dr_candidate = {
        "medicine_name": "Exampleprazole 20 MG Delayed Release Oral Capsule",
        "generic_name": "Exampleprazole",
        "strength": "20 mg",
        "dosage_form": "Delayed-Release Capsule",
        "active_ingredients": ["exampleprazole"],
    }

    # Missing strength -> INGREDIENT_ONLY
    ev_no_str = evaluate_exact_product_evidence(
        candidate=dr_candidate,
        extracted_ingredients=["exampleprazole"],
        extracted_strength=None,
        extracted_dosage_form="Capsule",
        extracted_release_type="DR",
        require_ingredient_evidence=True,
        require_full_product_evidence=True,
    )
    assert ev_no_str["is_exact"] is False
    assert ev_no_str["match_level"] == "INGREDIENT_ONLY"
    assert ev_no_str["missing_fields"] == ["strength"]

    # Missing dosage form -> INGREDIENT_ONLY
    ev_no_df = evaluate_exact_product_evidence(
        candidate=dr_candidate,
        extracted_ingredients=["exampleprazole"],
        extracted_strength="20 mg",
        extracted_dosage_form=None,
        extracted_release_type="DR",
        require_ingredient_evidence=True,
        require_full_product_evidence=True,
    )
    assert ev_no_df["is_exact"] is False
    assert ev_no_df["match_level"] == "INGREDIENT_ONLY"
    assert ev_no_df["missing_fields"] == ["dosage_form"]

    # Missing modified-release profile on DR candidate -> INGREDIENT_ONLY
    ev_no_rel = evaluate_exact_product_evidence(
        candidate=dr_candidate,
        extracted_ingredients=["exampleprazole"],
        extracted_strength="20 mg",
        extracted_dosage_form="Capsule",
        extracted_release_type=None,
        require_ingredient_evidence=True,
        require_full_product_evidence=True,
    )
    assert ev_no_rel["is_exact"] is False
    assert ev_no_rel["match_level"] == "INGREDIENT_ONLY"
    assert ev_no_rel["missing_fields"] == ["release_profile"]

    # Conflicting release profile (ER vs DR) -> CONFLICTING
    ev_bad_rel = evaluate_exact_product_evidence(
        candidate=dr_candidate,
        extracted_ingredients=["exampleprazole"],
        extracted_strength="20 mg",
        extracted_dosage_form="Capsule",
        extracted_release_type="ER",
        require_ingredient_evidence=True,
        require_full_product_evidence=True,
    )
    assert ev_bad_rel["is_exact"] is False
    assert ev_bad_rel["match_level"] == "CONFLICTING"

    # Full match (base form 'Capsule' + explicit 'DR' matches 'Delayed-Release Capsule')
    ev_full = evaluate_exact_product_evidence(
        candidate=dr_candidate,
        extracted_ingredients=["exampleprazole"],
        extracted_strength="20 mg",
        extracted_dosage_form="Capsule",
        extracted_release_type="DR",
        require_ingredient_evidence=True,
        require_full_product_evidence=True,
    )
    assert ev_full["is_exact"] is True
    assert ev_full["match_level"] == "EXACT_PRODUCT"
    assert ev_full["missing_fields"] == []


def test_release_type_regex_avoids_company_name_dr_prefix():
    assert extract_release_type([OCRTextLine(text="Mfd. by: Dr. Reddy's Laboratories", confidence=0.95)]) is None
    assert extract_release_type([OCRTextLine(text="OMEPRAZOLE DR USP 20 MG", confidence=0.95)]) == "DR"
    assert extract_release_type([OCRTextLine(text="Delayed-Release Capsules", confidence=0.95)]) == "DR"
    assert extract_release_type([OCRTextLine(text="Extended Release Tablets", confidence=0.95)]) == "ER"


def test_fusion_treats_ingredient_only_match_as_partial():
    """High-score candidate missing packaging strength must not be CONFIRMED."""
    cand = CandidateMatch(
        medicine_id="SYN-2",
        medicine_name="Examplecillin 500 MG Oral Capsule",
        generic_name="Examplecillin",
        strength="500 mg",
        dosage_form="Capsule",
        active_ingredients=["examplecillin"],
        similarity_score=0.92,
        matched_token="Examplecillin",
    )
    fields_no_strength = StructuredFields(
        medicine_name=ExtractedField(value="Examplecillin"),
        generic_name=ExtractedField(value="Examplecillin"),
        strength=ExtractedField(value=None),
        dosage_form=ExtractedField(value="Capsule"),
    )
    assessment = compute_cv_ocr_fusion(
        cv_class="paracetamol_500mg_tablet",
        cv_confidence=0.35,
        cv_threshold=0.60,
        ocr_fields=fields_no_strength,
        candidate_matches=[cand],
        matched_medicine=None,
    )
    assert assessment.identification_status == "PARTIAL"
    assert any("ingredient-only" in r.lower() for r in assessment.reasons)


def test_missing_or_invalid_catalog_strength_never_verifies_exact_product():
    for bad_strength in (None, "", "   ", "Standard", "unknown", "N/A", "unspecified", "see label", "varies"):
        cand = {
            "medicine_name": "Example Drug Oral Tablet",
            "generic_name": "Example Drug",
            "strength": bad_strength,
            "dosage_form": "Tablet",
            "active_ingredients": ["example drug"],
        }
        ev = evaluate_exact_product_evidence(
            candidate=cand,
            extracted_ingredients=["example drug"],
            extracted_strength="500 mg",
            extracted_dosage_form="Tablet",
            require_ingredient_evidence=True,
            require_full_product_evidence=True,
        )
        assert ev["is_exact"] is False, f"Catalog strength {bad_strength!r} must not pass"
        assert ev["match_level"] == "INSUFFICIENT"
        assert "strength" in ev["missing_fields"]
        assert ev["field_checks"]["strength"] is False
        assert ev["field_status"]["strength"] == "missing_or_invalid_catalog"


def test_missing_or_invalid_catalog_dosage_form_never_verifies_exact_product():
    for bad_form in (None, "", "   ", "Standard", "unknown", "N/A", "unspecified", "mystery_form", "other"):
        cand = {
            "medicine_name": "Example Drug 500 MG",
            "generic_name": "Example Drug",
            "strength": "500 mg",
            "dosage_form": bad_form,
            "active_ingredients": ["example drug"],
        }
        ev = evaluate_exact_product_evidence(
            candidate=cand,
            extracted_ingredients=["example drug"],
            extracted_strength="500 mg",
            extracted_dosage_form="Tablet",
            require_ingredient_evidence=True,
            require_full_product_evidence=True,
        )
        assert ev["is_exact"] is False, f"Catalog dosage form {bad_form!r} must not pass"
        assert ev["match_level"] == "INSUFFICIENT"
        assert "dosage_form" in ev["missing_fields"]
        assert ev["field_checks"]["dosage_form"] is False
        assert ev["field_status"]["dosage_form"] == "missing_or_invalid_catalog"


def test_unnormalizable_packaging_strength_returns_ingredient_only():
    cand = {
        "medicine_name": "Example Drug 500 MG Oral Tablet",
        "generic_name": "Example Drug",
        "strength": "500 mg",
        "dosage_form": "Tablet",
        "active_ingredients": ["example drug"],
    }
    ev = evaluate_exact_product_evidence(
        candidate=cand,
        extracted_ingredients=["example drug"],
        extracted_strength="see label",
        extracted_dosage_form="Tablet",
        require_ingredient_evidence=True,
        require_full_product_evidence=True,
    )
    assert ev["is_exact"] is False
    assert ev["match_level"] == "INGREDIENT_ONLY"
    assert ev["missing_fields"] == ["strength"]
    assert ev["field_status"]["strength"] == "missing_packaging"


def test_missing_catalog_attributes_conflicting_with_valid_checks():
    cand = {
        "medicine_name": "Example Drug 500 MG Oral Tablet",
        "generic_name": "Example Drug",
        "strength": "unknown",
        "dosage_form": "Tablet",
        "active_ingredients": ["example drug"],
    }
    # Conflicting dosage form takes precedence over missing catalog strength
    ev = evaluate_exact_product_evidence(
        candidate=cand,
        extracted_ingredients=["example drug"],
        extracted_strength="500 mg",
        extracted_dosage_form="Capsule",
        require_ingredient_evidence=True,
        require_full_product_evidence=True,
    )
    assert ev["is_exact"] is False
    assert ev["match_level"] == "CONFLICTING"
    assert ev["field_status"]["dosage_form"] == "conflicting"
    assert ev["field_status"]["strength"] == "missing_or_invalid_catalog"


def test_inapplicable_release_profile_allows_exact_ir_product():
    cand = {
        "medicine_name": "Example Drug 500 MG Oral Tablet",
        "generic_name": "Example Drug",
        "strength": "500 mg",
        "dosage_form": "Tablet",
        "active_ingredients": ["example drug"],
    }
    ev = evaluate_exact_product_evidence(
        candidate=cand,
        extracted_ingredients=["example drug"],
        extracted_strength="500 mg",
        extracted_dosage_form="Tablet",
        extracted_release_type=None,
        require_ingredient_evidence=True,
        require_full_product_evidence=True,
    )
    assert ev["is_exact"] is True
    assert ev["match_level"] == "EXACT_PRODUCT"
    assert ev["missing_fields"] == []
    assert ev["inapplicable_fields"] == ["release_profile"]
    assert ev["field_checks"]["release_profile"] is None
    assert ev["field_status"]["release_profile"] == "not_applicable"


def test_fusion_rejects_placeholder_catalog_strength_and_form():
    cand = CandidateMatch(
        medicine_id="SYN-BAD-CAT",
        medicine_name="Examplecillin Oral Product",
        generic_name="Examplecillin",
        strength="Standard",
        dosage_form="unknown",
        active_ingredients=["examplecillin"],
        similarity_score=0.95,
        matched_token="Examplecillin",
    )
    fields = StructuredFields(
        medicine_name=ExtractedField(value="Examplecillin"),
        generic_name=ExtractedField(value="Examplecillin"),
        strength=ExtractedField(value="500 mg"),
        dosage_form=ExtractedField(value="Capsule"),
    )
    assessment = compute_cv_ocr_fusion(
        cv_class="paracetamol_500mg_tablet",
        cv_confidence=0.30,
        cv_threshold=0.60,
        ocr_fields=fields,
        candidate_matches=[cand],
        matched_medicine=None,
    )
    assert assessment.identification_status == "PARTIAL"
    assert assessment.evidence_checklist["strength_matched"] is False
    assert assessment.evidence_checklist["dosage_form_matched"] is False
    assert any("insufficient product evidence" in r.lower() for r in assessment.reasons)


def test_catalog_missing_active_ingredients_returns_insufficient():
    cand = {
        "medicine_name": "",
        "generic_name": "",
        "strength": "500 mg",
        "dosage_form": "Tablet",
        "active_ingredients": [],
    }
    ev = evaluate_exact_product_evidence(
        candidate=cand,
        extracted_ingredients=["example drug"],
        extracted_strength="500 mg",
        extracted_dosage_form="Tablet",
        require_ingredient_evidence=True,
        require_full_product_evidence=True,
    )
    assert ev["is_exact"] is False
    assert ev["match_level"] == "INSUFFICIENT"
    assert "active_ingredients" in ev["missing_fields"]
    assert ev["field_status"]["active_ingredients"] == "missing_or_invalid_catalog"


def test_invalid_ocr_expiry_dates_are_rejected():
    for bad in ("EXP 00/00", "EXP 00/2026", "EXP 13/2027", "EXP 2026-13", "EXP 00/00/0000", "EXP 31/02/2027", "00/00"):
        norm, *_ = extract_expiry_date([OCRTextLine(text=bad, confidence=0.90)])
        assert norm is None, f"Invalid expiry date {bad!r} must be rejected, got {norm!r}"

    # Valid dates must still be extracted cleanly
    assert extract_expiry_date([OCRTextLine(text="EXP 08/2028", confidence=0.95)])[0] == "2028-08"
    assert extract_expiry_date([OCRTextLine(text="EXP 15/08/2027", confidence=0.95)])[0] == "2027-08-15"
    assert extract_expiry_date([OCRTextLine(text="EXP 00/00", confidence=0.90), OCRTextLine(text="EXP 06/2027", confidence=0.90)])[0] == "2027-06"

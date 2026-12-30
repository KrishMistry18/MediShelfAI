import gc
import io
import json
import logging
import os
import threading
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from PIL import Image
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.models.medicine import Medicine
from app.schemas.medicine import MedicineResponse
from app.schemas.scan import (
    OCRSummary,
    PredictionItem,
    RecognitionSummary,
    ScanResponse,
    StorageRequirementsSummary,
)
from app.ocr.extractor import get_ocr_extractor
from app.ocr.fusion import compute_cv_ocr_fusion
from app.ocr.parser import extract_active_ingredients, extract_release_type, parse_structured_fields
from app.ocr.preprocess import assess_image_quality
from app.ocr.retrieval import check_exact_product_match, evaluate_exact_product_evidence, get_retriever
from app.ocr.schemas import CandidateMatch, OCRTextLine, StructuredFields
from ml.inference.classifier import get_classifier

logger = logging.getLogger("medishelf.scan")

router = APIRouter(prefix="/scan", tags=["Computer Vision & OCR Scan"])

MAX_UPLOAD_SIZE = 15 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
SCAN_MAX_CONCURRENCY = max(1, int(os.getenv("SCAN_MAX_CONCURRENCY", "1")))
_scan_semaphore = threading.BoundedSemaphore(SCAN_MAX_CONCURRENCY)


@router.post(
    "",
    response_model=ScanResponse,
    summary="Recognize medicine packaging and extract OCR label text",
    description=(
        "Full multi-modal scanning pipeline: evaluates image quality, executes transfer-learning CV inference "
        "(MobileNetV3-Small), runs deep learning OCR (EasyOCR), parses structured fields (expiry, batch, dosage, manufacturer), "
        "synthesizes a transparent decision fusion assessment, and retrieves verified storage tolerances from the database."
    ),
)
async def scan_medicine(
    file: UploadFile = File(..., description="Medicine package photo"),
    threshold: Optional[float] = Query(default=None, ge=0.0, le=1.0, description="Optional override for confidence threshold"),
    db: Session = Depends(get_db),
) -> ScanResponse:
    # 1. Validate MIME type
    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file format '{file.content_type}'. Please upload a JPEG, PNG, or WebP image.",
        )

    # 2. Read bytes and check size
    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if len(image_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image size ({len(image_bytes)} bytes) exceeds the 15 MB limit.",
        )

    # 3–5. Serialize heavy CV + OCR work across threads/event loops to bound transient memory.
    def _run_cv_and_ocr():
        with _scan_semaphore:
            try:
                classifier = get_classifier()
                _cv_result = classifier.predict(
                    image_input=image_bytes,
                    top_k=3,
                    threshold=threshold,
                )
            except ValueError as val_err:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Image validation failed: {str(val_err)}",
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Inference error: {str(exc)}",
                )

            try:
                with Image.open(io.BytesIO(image_bytes)) as raw_im:
                    try:
                        raw_im.draft("RGB", (1280, 1280))
                    except Exception:
                        pass
                    _quality = assess_image_quality(raw_im)
            except Exception as quality_err:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Could not read image for quality assessment: {quality_err}",
                )

            _raw_text = ""
            _lines: List[OCRTextLine] = []
            _structured_fields = StructuredFields()
            _candidate_matches: List[CandidateMatch] = []
            _ocr_latency_ms = 0.0
            _ocr_status = "completed"
            _ocr_engine_name = "unavailable"
            _ocr_error: Optional[str] = None
            _extracted_ings: List[str] = []
            _rel_type: Optional[str] = None

            if not _quality.is_acceptable:
                _ocr_status = "skipped_low_quality"
            else:
                try:
                    extractor = get_ocr_extractor()
                    _ocr_engine_name = extractor.engine_name
                    _raw_text, _lines, _ocr_quality, _ocr_latency_ms = extractor.extract_text(image_bytes)
                    _structured_fields, _candidate_matches = parse_structured_fields(_lines, db)
                    _extracted_ings = extract_active_ingredients(_lines)
                    _rel_type = extract_release_type(_lines)
                except Exception as ocr_err:
                    _ocr_status = "unavailable"
                    _ocr_engine_name = "unavailable"
                    _ocr_error = str(ocr_err)
                    logger.warning("OCR stage unavailable, continuing with CV-only evidence: %s", ocr_err)
                finally:
                    if os.getenv("INFERENCE_BACKEND", "").lower() == "onnx" or os.getenv("OCR_ENGINE", "").lower() == "tesseract":
                        gc.collect()

            return (
                _cv_result,
                _quality,
                _raw_text,
                _lines,
                _structured_fields,
                _candidate_matches,
                _ocr_latency_ms,
                _ocr_status,
                _ocr_engine_name,
                _ocr_error,
                _extracted_ings,
                _rel_type,
            )

    (
        cv_result,
        quality,
        raw_text,
        lines,
        structured_fields,
        candidate_matches,
        ocr_latency_ms,
        ocr_status,
        ocr_engine_name,
        ocr_error,
        extracted_ings,
        rel_type,
    ) = await run_in_threadpool(_run_cv_and_ocr)

    # 6. Format top-k predictions with database lookup
    predictions = []
    for item in cv_result["predictions"]:
        cls_name = item["class_name"]
        conf = item["confidence"]
        med_row = db.query(Medicine).filter(Medicine.image_class == cls_name).first()
        predictions.append(
            PredictionItem(
                class_name=cls_name,
                confidence=conf,
                medicine_id=med_row.medicine_id if med_row else None,
                medicine_name=med_row.medicine_name if med_row else cls_name.replace("_", " ").title(),
            )
        )

    top_pred = cv_result["top_prediction"]
    top_class = top_pred["class_name"] if top_pred else "unknown"
    top_conf = top_pred["confidence"] if top_pred else 0.0
    is_confident = cv_result["is_confident"]
    applied_threshold = cv_result["confidence_threshold"]

    # 7. Multi-Modal Decision Fusion
    matched_cv_row = db.query(Medicine).filter(Medicine.image_class == top_class).first()
    fusion_assessment = compute_cv_ocr_fusion(
        cv_class=top_class,
        cv_confidence=top_conf,
        cv_threshold=applied_threshold,
        ocr_fields=structured_fields,
        candidate_matches=candidate_matches,
        matched_medicine=matched_cv_row,
        extracted_release_type=rel_type,
    )

    # 8. Open-World Evidence Arbitration & Candidate Resolution
    # Sourced from: OCR candidate matches (NLM RxNorm / FDA DailyMed / openFDA) and CV visual evidence.
    top_cand = candidate_matches[0] if candidate_matches else None
    cand_score = float(top_cand.similarity_score) if top_cand else 0.0

    matched_medicine: Optional[MedicineResponse] = None
    storage_summary: Optional[StorageRequirementsSummary] = None
    product_status = "UNKNOWN"
    match_level: Optional[str] = None
    missing_exact_fields: List[str] = []
    exact_field_checks: Optional[dict] = None
    final_recognized = False
    final_is_confident = False
    message = ""

    # Unified resolution via medicine_resolution_service
    from app.services.medicine_service import medicine_resolution_service

    def _resolve_medicine(med_id: str) -> Optional[MedicineResponse]:
        return medicine_resolution_service.resolve_medicine(identifier=med_id, db=db)

    # Case A: Quality Gate Failed
    if not quality.is_acceptable:
        product_status = "UNKNOWN"
        final_recognized = False
        final_is_confident = False
        detail = " ".join(quality.recommendations) or "Move closer, improve lighting, or hold the package steady."
        message = f"Image quality is insufficient for reliable text extraction. {detail}"

    # Case B: High-Confidence Open-World Text & Knowledge Base Match
    # OCR extracted active ingredients/brand from packaging matching real NLM RxNorm or DailyMed monograph.
    # A verified medicine match MUST NOT be overridden by a closed-set CV softmax prediction!
    # Caller-specified threshold must be strictly respected: candidate_threshold = max(0.80, applied_threshold)
    elif top_cand and cand_score >= max(0.80, applied_threshold):
        # Corroborate CV with candidate matches only if exact product formulation matches
        corroborated_cv = None
        if is_confident and matched_cv_row:
            cv_exact, _ = check_exact_product_match(
                matched_cv_row,
                extracted_ingredients=extracted_ings,
                extracted_strength=structured_fields.strength.value,
                extracted_dosage_form=structured_fields.dosage_form.value,
                extracted_release_type=rel_type,
            )
            if cv_exact:
                for c in candidate_matches:
                    if c.similarity_score >= 0.70:
                        if c.medicine_id == matched_cv_row.medicine_id:
                            corroborated_cv = _resolve_medicine(matched_cv_row.medicine_id)
                            break
                        cand_exact, _ = check_exact_product_match(
                            candidate=matched_cv_row,
                            extracted_ingredients=c.active_ingredients or ([c.generic_name] if c.generic_name else []),
                            extracted_strength=c.strength,
                            extracted_dosage_form=c.dosage_form,
                        )
                        if cand_exact:
                            corroborated_cv = _resolve_medicine(matched_cv_row.medicine_id)
                            break

        # Check for unresolvable competing active-ingredient candidates near the top score.
        from app.ocr.retrieval import parse_ingredient_tokens
        top_ing_set = set(
            parse_ingredient_tokens(top_cand.active_ingredients or ([top_cand.generic_name] if top_cand.generic_name else []))
        )
        ext_ing_set = set(parse_ingredient_tokens(extracted_ings))
        top_supported_by_extracted_ing = bool(ext_ing_set and top_ing_set and ext_ing_set == top_ing_set)
        competing_different_ing = None
        for other in candidate_matches[1:]:
            if other.similarity_score < 0.65:
                continue
            if (cand_score - other.similarity_score) > 0.15:
                continue
            other_ing_set = set(
                parse_ingredient_tokens(other.active_ingredients or ([other.generic_name] if other.generic_name else []))
            )
            if other_ing_set and other_ing_set != top_ing_set:
                competing_different_ing = other
                break

        resolved = corroborated_cv or _resolve_medicine(top_cand.medicine_id)
        if resolved:
            matched_medicine = resolved
            has_storage_bounds = (
                resolved.storage_min_temperature is not None
                and resolved.storage_max_temperature is not None
            )
            storage_summary = StorageRequirementsSummary(
                min_temperature=resolved.storage_min_temperature,
                max_temperature=resolved.storage_max_temperature,
                min_humidity=resolved.storage_min_humidity,
                max_humidity=resolved.storage_max_humidity,
                temperature_unit="C",
                regulatory_source=resolved.source,
            )
            storage_note = (
                f"Official storage parameters retrieved from {resolved.source}."
                if has_storage_bounds
                else f"No quantitative storage temperature limits are documented in {resolved.source} for this record."
            )

            # Strict Exact-Product Verification Gate: requires active ingredient(s),
            # strength, base dosage form, and applicable modified-release profile.
            exact_eval = evaluate_exact_product_evidence(
                candidate=resolved,
                extracted_ingredients=extracted_ings,
                extracted_strength=structured_fields.strength.value,
                extracted_dosage_form=structured_fields.dosage_form.value,
                extracted_release_type=rel_type,
                require_ingredient_evidence=True,
                require_full_product_evidence=True,
            )
            is_exact = exact_eval["is_exact"]
            exact_reasons = exact_eval["reasons"]
            match_level = exact_eval["match_level"]
            missing_exact_fields = exact_eval["missing_fields"]
            exact_field_checks = exact_eval["field_checks"]

            if competing_different_ing is not None and not top_supported_by_extracted_ing:
                product_status = "CONFLICTING_EVIDENCE"
                match_level = "CONFLICTING"
                final_recognized = False
                final_is_confident = False
                message = (
                    f"Conflicting text candidates: '{resolved.medicine_name}' ({cand_score * 100:.1f}%) "
                    f"competes with '{competing_different_ing.medicine_name}' ({competing_different_ing.similarity_score * 100:.1f}%) "
                    "without unique active-ingredient corroboration. Manual verification required."
                )
            elif is_exact:
                product_status = "IDENTIFIED"
                final_recognized = True
                final_is_confident = True

                # Corroborating CV signal
                if is_confident and matched_cv_row and matched_cv_row.medicine_id == resolved.medicine_id:
                    message = (
                        f"Exact product identified: '{resolved.medicine_name}' verified on active ingredient(s), strength, "
                        f"dosage form, and release profile with matching visual model score ({top_conf * 100:.1f}%) "
                        f"and OCR packaging text ({cand_score * 100:.1f}%). {storage_note}"
                    )
                # Closed-set visual model disagreement / outside scope
                elif is_confident and matched_cv_row:
                    message = (
                        f"Exact product identified from packaging text: '{resolved.medicine_name}' verified on active ingredient(s), "
                        f"strength, dosage form, and release profile ({cand_score * 100:.1f}% retrieval similarity). "
                        f"Visual classifier suggested nearest trained class '{matched_cv_row.medicine_name}' ({top_conf * 100:.1f}%), "
                        f"but the 10-class closed-set visual model cannot reliably classify medicines outside its trained scope. "
                        f"{storage_note}"
                    )
                else:
                    message = (
                        f"Exact product identified from packaging text: '{resolved.medicine_name}' verified on active ingredient(s), "
                        f"strength, dosage form, and release profile ({cand_score * 100:.1f}% retrieval similarity). {storage_note}"
                    )
            elif match_level == "INGREDIENT_ONLY":
                product_status = "PARTIAL_MATCH"
                final_recognized = False
                final_is_confident = False
                missing_str = ", ".join(f.replace("_", " ") for f in missing_exact_fields)
                message = (
                    f"Ingredient-only match (exact product not verified): Active ingredient(s) match '{resolved.medicine_name}', "
                    f"but packaging evidence is missing {missing_str} ({'; '.join(exact_reasons)}). Manual verification required."
                )
            elif match_level == "INSUFFICIENT":
                product_status = "PARTIAL_MATCH"
                final_recognized = False
                final_is_confident = False
                missing_str = ", ".join(f.replace("_", " ") for f in missing_exact_fields)
                message = (
                    f"Insufficient evidence for exact product verification on '{resolved.medicine_name}': "
                    f"missing or unnormalizable {missing_str} ({'; '.join(exact_reasons)}). Manual verification required."
                )
            else:
                # Conflicting active-ingredient / formulation evidence
                product_status = "PARTIAL_MATCH"
                final_recognized = False
                final_is_confident = False
                message = (
                    f"Partial identification: Product candidate '{resolved.medicine_name}' could not be confirmed as an exact match "
                    f"({'; '.join(exact_reasons)}). Manual verification required."
                )

    # Case C: Genuine Conflicting Evidence Between Classes with Indecisive Text (< 0.80)
    elif (
        is_confident
        and matched_cv_row
        and top_cand
        and cand_score >= 0.60
        and matched_cv_row.medicine_id != top_cand.medicine_id
    ):
        product_status = "CONFLICTING_EVIDENCE"
        final_recognized = False
        final_is_confident = False
        message = (
            f"Identification conflict: Visual model suggested '{matched_cv_row.medicine_name}' ({top_conf * 100:.1f}%), "
            f"while packaging text suggests '{top_cand.medicine_name}' ({cand_score * 100:.1f}%). Neither is decisive. Please verify packaging manually."
        )

    # Case D: High-Confidence CV Match Corroborated or Visual Only (Known Catalog)
    elif is_confident and matched_cv_row:
        matched_medicine = MedicineResponse.model_validate(matched_cv_row)
        storage_summary = StorageRequirementsSummary(
            min_temperature=matched_cv_row.storage_min_temperature,
            max_temperature=matched_cv_row.storage_max_temperature,
            min_humidity=matched_cv_row.storage_min_humidity,
            max_humidity=matched_cv_row.storage_max_humidity,
            temperature_unit="C",
            regulatory_source=matched_cv_row.source,
        )
        exact_eval = evaluate_exact_product_evidence(
            candidate=matched_cv_row,
            extracted_ingredients=extracted_ings,
            extracted_strength=structured_fields.strength.value,
            extracted_dosage_form=structured_fields.dosage_form.value,
            extracted_release_type=rel_type,
            require_ingredient_evidence=True,
            require_full_product_evidence=True,
        )
        is_exact = exact_eval["is_exact"]
        exact_reasons = exact_eval["reasons"]
        match_level = exact_eval["match_level"]
        missing_exact_fields = exact_eval["missing_fields"]
        exact_field_checks = exact_eval["field_checks"]
        if fusion_assessment.identification_status == "CONFIRMED" and is_exact:
            product_status = "IDENTIFIED"
            final_recognized = True
            final_is_confident = True
            message = (
                f"Exact product identified: '{matched_medicine.medicine_name}' with {top_conf * 100:.1f}% visual model score "
                f"and corroborating OCR packaging text. Official storage parameters retrieved from {matched_medicine.source}."
            )
        else:
            product_status = "PARTIAL_MATCH"
            final_recognized = False
            final_is_confident = False
            detail = f" ({'; '.join(exact_reasons)})" if exact_reasons else ""
            prefix = (
                "Ingredient-only match"
                if match_level == "INGREDIENT_ONLY"
                else "Insufficient evidence"
                if match_level == "INSUFFICIENT"
                else "Partial identification"
            )
            message = (
                f"{prefix}: Visual model suggested '{matched_medicine.medicine_name}' ({top_conf * 100:.1f}%). "
                f"Packaging text could not independently verify exact product identity{detail}. Storage parameters retrieved from {matched_medicine.source}."
            )

    # Case E: Moderate / Likely Match (cand_score >= 0.65)
    # Require positive active-ingredient overlap so noisy/untranslated OCR tokens cannot become LIKELY_MATCH.
    elif top_cand and cand_score >= max(0.65, applied_threshold):
        from app.ocr.retrieval import parse_ingredient_tokens
        cand_ing_set = set(
            parse_ingredient_tokens(top_cand.active_ingredients or ([top_cand.generic_name] if top_cand.generic_name else []))
        )
        ext_ing_set = set(parse_ingredient_tokens(extracted_ings))
        has_ing_overlap = bool(ext_ing_set and cand_ing_set and (ext_ing_set & cand_ing_set))
        resolved = _resolve_medicine(top_cand.medicine_id)
        if resolved and has_ing_overlap:
            matched_medicine = resolved
            storage_summary = StorageRequirementsSummary(
                min_temperature=resolved.storage_min_temperature,
                max_temperature=resolved.storage_max_temperature,
                min_humidity=resolved.storage_min_humidity,
                max_humidity=resolved.storage_max_humidity,
                temperature_unit="C",
                regulatory_source=resolved.source,
            )
            product_status = "LIKELY_MATCH"
            final_recognized = True
            final_is_confident = False
            message = (
                f"Likely medicine match: '{resolved.medicine_name}' ({cand_score * 100:.1f}% evidence). "
                "Manual packaging verification recommended."
            )
        else:
            product_status = "PARTIAL_MATCH"
            final_recognized = False
            final_is_confident = False
            message = (
                f"Partial identification: Candidate '{top_cand.medicine_name}' ({cand_score * 100:.1f}% similarity) "
                "lacks active-ingredient corroboration in the extracted text. Manual verification required."
            )

    # Case F: Partial Evidence Extracted (0.50 <= cand_score < 0.65 or candidate with partial specs)
    elif top_cand and (cand_score >= 0.50 or structured_fields.strength.value or structured_fields.dosage_form.value):
        product_status = "PARTIAL_MATCH"
        final_recognized = False
        final_is_confident = False
        prefix = f"Low confidence ({top_conf * 100:.1f}% < threshold {applied_threshold * 100:.0f}%). " if not is_confident else ""
        message = f"{prefix}Some packaging information was extracted, but there is not enough evidence to verify the exact product."

    # Case G: Unknown / Not Enough Evidence (Never force a prediction!)
    else:
        product_status = "UNKNOWN"
        final_recognized = False
        final_is_confident = False
        message = (
            f"Low confidence ({top_conf * 100:.1f}% < threshold {applied_threshold * 100:.0f}%). "
            f"Medicine could not be identified with sufficient evidence. Please ensure the label is well-lit and clearly visible."
        )

    # Note if OCR engine was unavailable
    if ocr_status == "unavailable":
        message += (
            " Label-text evidence is unavailable in this environment (OCR engine not loaded), "
            "so this result rests on the visual model alone."
        )

    # 9. Provenance & Multi-Modal Evidence Checklist
    provenance = None
    if matched_medicine:
        provenance = {
            "source_name": matched_medicine.source,
            "source_identifier": matched_medicine.source_id or matched_medicine.medicine_id,
            "source_url": matched_medicine.source_url,
            "retrieved_at": matched_medicine.retrieved_at.isoformat() if matched_medicine.retrieved_at else None,
            "source_version": matched_medicine.source_version or "2026-03",
        }

    if exact_field_checks is not None:
        rel_val = exact_field_checks.get("release_profile")
        evidence_checklist = {
            "label_text": bool(raw_text and len(raw_text.strip()) > 3),
            "active_ingredients": bool(exact_field_checks.get("active_ingredients")),
            "strength": bool(exact_field_checks.get("strength")),
            "dosage_form": bool(exact_field_checks.get("dosage_form")),
            "release_profile": True if rel_val is None else bool(rel_val),
            "database_match": bool(top_cand and cand_score >= 0.65),
            "visual_classifier": bool(is_confident and matched_cv_row and (matched_medicine and matched_cv_row.medicine_id == matched_medicine.medicine_id)),
        }
    else:
        evidence_checklist = {
            "label_text": bool(raw_text and len(raw_text.strip()) > 3),
            "active_ingredients": bool(extracted_ings),
            "strength": bool(structured_fields.strength.value),
            "dosage_form": bool(structured_fields.dosage_form.value),
            "release_profile": bool(rel_type),
            "database_match": bool(top_cand and cand_score >= 0.65),
            "visual_classifier": bool(is_confident and matched_cv_row and (matched_medicine and matched_cv_row.medicine_id == matched_medicine.medicine_id)),
        }

    score_breakdown = {
        "text_identity_score": round(cand_score, 4) if top_cand else 0.0,
        "visual_score": round(top_conf, 4),
        "composite_score": round(max(cand_score, top_conf if is_confident else 0.0), 4),
    }

    total_latency_ms = round(cv_result["inference_time_ms"] + ocr_latency_ms, 2)

    # Determine general identification confidence:
    # If identified via open-world OCR retrieval, use the text similarity score;
    # If corroborated with CV, or identified solely via CV, use the relevant visual score.
    if product_status == "IDENTIFIED":
        if top_cand and cand_score >= max(0.80, applied_threshold):
            final_confidence = cand_score
        else:
            final_confidence = top_conf
    elif product_status == "LIKELY_MATCH":
        final_confidence = cand_score
    else:
        final_confidence = top_conf

    return ScanResponse(
        recognized=final_recognized,
        is_confident=final_is_confident,
        confidence=final_confidence,
        confidence_threshold=applied_threshold,
        predicted_class=top_class,
        top_predictions=predictions,
        recognition=RecognitionSummary(
            predicted_class=top_class,
            confidence=top_conf,
            confidence_threshold=applied_threshold,
            is_confident=final_is_confident,
            top_predictions=predictions,
        ),
        ocr=OCRSummary(
            raw_text=raw_text,
            fields=structured_fields,
            engine=ocr_engine_name if ocr_status == "completed" else "unavailable",
            candidate_matches=candidate_matches[:5],
            status=ocr_status,
            error=ocr_error,
        ),
        fusion=fusion_assessment,
        quality=quality,
        medicine=matched_medicine,
        storage_requirements=storage_summary,
        ocr_status=ocr_status,
        inference_time_ms=total_latency_ms,
        message=message,
        product_status=product_status,
        provenance=provenance,
        evidence_checklist=evidence_checklist,
        score_breakdown=score_breakdown,
        visual_model_score=top_conf,
        retrieval_match_score=round(cand_score, 4) if top_cand else 0.0,
        identification_status=product_status,
        match_level=match_level,
        missing_exact_fields=missing_exact_fields,
    )

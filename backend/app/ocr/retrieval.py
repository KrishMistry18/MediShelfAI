"""
MediShelf AI — Open-World Candidate Retrieval Engine
Searches the local master medicine knowledge base using multi-stage retrieval:
1. Exact Brand / Generic Title Match
2. Multi-Ingredient Set Intersection (for single & combination drugs)
3. SQLite FTS5 Full-Text Search with BM25 Ranking
4. OCR Error-Tolerant Fuzzy & N-Gram Search
"""

from __future__ import annotations

import difflib
import json
import logging
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("medishelf.ocr.retrieval")

# Candidate OCR character confusions
OCR_CONFUSIONS = {
    "0": "O",
    "O": "0",
    "1": "I",
    "I": "1",
    "5": "S",
    "S": "5",
    "8": "B",
    "B": "8",
}

# Stopwords / Packaging boilerplate that should never alone trigger a candidate
PACKAGING_BOILERPLATE = {
    "TABLET", "TABLETS", "TAB", "TABS", "CAPSULE", "CAPSULES", "CAP", "CAPS",
    "INJECTION", "VIAL", "VIALS", "SOLUTION", "SUSPENSION", "SYRUP", "CREAM",
    "OINTMENT", "GEL", "SPRAY", "AEROSOL", "INHALER", "MG", "MCG", "ML", "IU",
    "U", "USP", "BP", "EP", "IP", "RX", "ONLY", "EXP", "LOT", "BATCH", "DATE",
    "MFG", "FOR", "BY", "EACH", "CONTAINS", "KEEP", "OUT", "OF", "REACH",
    "CHILDREN", "STORE", "BELOW", "PROTECT", "FROM", "LIGHT", "MOISTURE",
    # Therapeutic class, Drug Facts headers, and clinical indication words
    "ANTIHISTAMINE", "ANALGESIC", "ANTIPYRETIC", "ANTIBIOTIC", "ANTIBACTERIAL",
    "ANTIINFLAMMATORY", "DECONGESTANT", "EXPECTORANT", "SUPPRESSANT", "LAXATIVE",
    "ALLERGY", "RELIEF", "RELIEVER", "RELIEVING", "REDUCER", "FEVER", "PAIN",
    "COLD", "FLU", "COUGH", "SINUS", "EXTRA", "EASY", "SWALLOW",
    "FACTS", "PURPOSE", "USES", "WARNINGS", "DIRECTIONS", "ACTIVE", "INACTIVE",
    "INGREDIENT", "INGREDIENTS", "ORIGINAL", "PRESCRIPTION", "STRENGTH",
    "SYMPTOMS", "TEMPORARILY", "RELIEVES", "QUESTIONS", "DISTRIBUTED",
    "INFECTION", "INFECTIONS", "INFECTIOUS", "DOSAGE", "FREQUENCY", "DURATION", "DURATIONS",
    "USUAL", "DOSE", "SINGLE", "EVERY", "HOURS", "DAYS", "WEEKS", "MONTHS",
    "SKIN", "BONE", "JOINT", "STRUCTURE", "DIARRHEA", "TYPHOID", "PLAGUE",
    "ANTHRAX", "SINUSITIS", "CYSTITIS", "PROSTATITIS", "URETHRAL", "CERVICAL",
    "URINARY", "RESPIRATORY", "TRACT", "COMPLICATED", "UNCOMPLICATED",
    "ACUTE", "CHRONIC", "EXPOSURE", "POST", "STING", "MEDICATED", "DRUG", "DRUGS",
    # Common English stopwords so multi-word phrases never match on connectors like "AND"
    "AND", "THE", "WITH", "THAT", "THIS", "ARE", "WAS", "INTO", "OVER", "UNDER",
    "THAN", "THEN", "WHEN", "WHERE", "WHO", "MAY", "CAN", "WILL", "ALL", "ANY",
    "PER", "MORE", "LESS", "SUCH", "LIKE", "OTHER", "YOUR", "HAVE", "ALSO", "NOT",
}

# RxNorm Terminology Normalization & Brand/Generic Cross-Walks (Section 6 & 21)
DRUG_SYNONYMS = {
    "paracetamol": "acetaminophen",
    "acetaminophen": "paracetamol",
    "hctz": "hydrochlorothiazide",
    "hydrochlorothiazide": "hctz",
    "asa": "aspirin",
    "aspirin": "asa",
    "amox": "amoxicillin",
    "clavulanate": "clavulanic acid",
    "augmentin": "amoxicillin",
    "calchek-t": "amlodipine",
    "twynsta": "telmisartan",
    "rifampicin": "rifampin",
    "rifampin": "rifampicin",
    "salbutamol": "albuterol",
    "albuterol": "salbutamol",
}


VERIFIED_KNOWLEDGE_DB_SHA256 = "da90287e76fead7ae66020b2e9536648d4af0de9021921d067d3f8dfc0ff1f82"


def ensure_knowledge_db(db_path: Path) -> Path:
    """
    Guarantees db_path exists on disk. On a clean checkout, prefers decompressing
    the committed byte-for-byte verified medicine_knowledge.db.gz archive (checking
    its SHA-256) before falling back to rebuilding from normalized_medicine_index.json.
    """
    if db_path.exists():
        return db_path

    gz_path = db_path.with_suffix(".db.gz")
    if gz_path.exists():
        import gzip
        import hashlib
        import os

        db_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = db_path.with_name(f".{db_path.name}.{os.getpid()}.tmp")
        digest = hashlib.sha256()
        with gzip.open(gz_path, "rb") as src, tmp_path.open("wb") as dst:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                digest.update(chunk)
                dst.write(chunk)
        actual_sha = digest.hexdigest()
        if db_path.name == "medicine_knowledge.db" and actual_sha != VERIFIED_KNOWLEDGE_DB_SHA256:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Decompressed knowledge DB SHA-256 mismatch: expected {VERIFIED_KNOWLEDGE_DB_SHA256}, got {actual_sha}"
            )
        tmp_path.replace(db_path)
        logger.info("Decompressed verified knowledge base %s -> %s (sha256=%s...)", gz_path, db_path, actual_sha[:16])
        return db_path

    from ml.data_ingestion.build_index import build_knowledge_base_db
    logger.info("Knowledge base SQLite DB and archive not found. Auto-building from normalized index...")
    build_knowledge_base_db(output_db_path=db_path)
    return db_path


class KnowledgeBaseRetriever:
    """
    Sub-millisecond local medicine retriever operating against SQLite FTS5 master database.
    """

    def __init__(self, db_path: Optional[Path] = None):
        base_dir = Path(__file__).resolve().parent.parent.parent.parent
        self.db_path = db_path or (base_dir / "data" / "medicines" / "medicine_knowledge.db")

    def _get_connection(self) -> sqlite3.Connection:
        ensure_knowledge_db(self.db_path)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def retrieve_candidates(
        self,
        extracted_tokens: List[str],
        extracted_ingredients: Optional[List[str]] = None,
        extracted_strength: Optional[str] = None,
        extracted_dosage_form: Optional[str] = None,
        extracted_manufacturer: Optional[str] = None,
        extracted_release_type: Optional[str] = None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Multi-modal candidate retrieval combining:
        1. Set-based active ingredient intersection with asymmetry penalties
        2. SQLite FTS5 prefix and token search
        3. OCR error correction variants (0<->O, 1<->I, 5<->S, 8<->B)
        4. RxNorm terminology normalization & brand-to-generic synonym lookups
        5. Strength, dosage form, release type, and manufacturer evidence re-ranking
        """
        if not self.db_path.exists():
            logger.warning(f"Master index not found at {self.db_path}. Building or using fallback.")
            return []

        conn = self._get_connection()
        cur = conn.cursor()

        candidates_map: Dict[str, Dict[str, Any]] = {}

        if not extracted_strength:
            for tok in extracted_tokens:
                m = re.search(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|u)(?:\s*(?:/|\bper\b)\s*\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml))?\b", tok, re.I)
                if m:
                    extracted_strength = m.group(0)
                    break

        if not extracted_dosage_form:
            for tok in extracted_tokens:
                m = re.search(r"\b(?:tablets?|capsules?|suspensions?|injections?|vials?|inhalers?|solutions?|syrups?|creams?|ointments?|drops?)\b", tok, re.I)
                if m:
                    extracted_dosage_form = m.group(0)
                    break

        # 1. Multi-Ingredient Set Search with Synonym Expansion
        if extracted_ingredients:
            clean_ings = set()
            for ing in extracted_ingredients:
                low = ing.lower().strip()
                if low:
                    clean_ings.add(low)
                    if low in DRUG_SYNONYMS:
                        clean_ings.add(DRUG_SYNONYMS[low])
            if clean_ings:
                self._search_by_ingredients(cur, list(clean_ings), candidates_map)

        # 2. Token & Brand Search (Direct, Synonyms & FTS5)
        for token in extracted_tokens:
            clean_token = token.strip()
            if len(clean_token) < 3 or clean_token.upper() in PACKAGING_BOILERPLATE:
                continue

            # Skip if token is purely numbers and packaging boilerplate units (e.g. "500 ML", "500 mg", "100 tabs")
            letters = re.findall(r"[A-Za-z]{2,}", clean_token)
            if not letters or all(w.upper() in PACKAGING_BOILERPLATE for w in letters):
                continue

            # Direct FTS5 Query with prefix matching
            self._search_fts(cur, clean_token, candidates_map)

            # RxNorm Synonyms & Brand Cross-Walk
            tok_low = clean_token.lower()
            for syn_key, syn_val in DRUG_SYNONYMS.items():
                if syn_key in tok_low:
                    self._search_fts(cur, syn_val, candidates_map, is_variant=True)

            # Generate OCR-corruption variants (e.g. AM0XICILLIN -> AMOXICILLIN)
            variants = self.generate_ocr_variants(clean_token)
            for var in variants:
                if var != clean_token:
                    self._search_fts(cur, var, candidates_map, is_variant=True)

        conn.close()

        # Score & Rank candidates with strength, dosage form, release profile, and manufacturer evidence
        ranked = list(candidates_map.values())
        for cand in ranked:
            final_score = cand.get("retrieval_score", 0.5)

            # Strength awareness (Section 9)
            if extracted_strength and cand.get("strength"):
                from ml.data_ingestion.normalize_products import normalize_strength_str
                norm_ext_str = normalize_strength_str(extracted_strength).lower()
                norm_cand_str = normalize_strength_str(cand["strength"]).lower()
                if norm_ext_str and norm_cand_str:
                    if norm_ext_str == norm_cand_str:
                        final_score += 0.15
                        cand["strength_match"] = True
                    elif "/" in norm_cand_str and norm_ext_str in norm_cand_str:
                        # Candidate is combination strength; if query was single-ingredient, penalize combination
                        cand_ings = cand.get("active_ingredients", [])
                        if len(cand_ings) > 1 and extracted_ingredients and len(extracted_ingredients) == 1:
                            final_score -= 0.25
                            cand["strength_match"] = False
                        else:
                            final_score += 0.05
                            cand["strength_match"] = True
                    elif norm_cand_str != "standard":
                        # Strength mismatch penalty (e.g. 500 mg != 650 mg or 160 mg != 500 mg)
                        final_score -= 0.25
                        cand["strength_match"] = False

            # Dosage form awareness (Section 10)
            if extracted_dosage_form and cand.get("dosage_form"):
                from ml.data_ingestion.normalize_products import normalize_dosage_form_str
                norm_ext_df = normalize_dosage_form_str(extracted_dosage_form).lower()
                norm_cand_df = normalize_dosage_form_str(cand["dosage_form"]).lower()
                if norm_ext_df == norm_cand_df:
                    final_score += 0.05
                    cand["dosage_form_match"] = True
                else:
                    # Incompatible dosage form penalty (e.g. Tablet != Suspension)
                    final_score -= 0.20
                    cand["dosage_form_match"] = False

            # Release profile awareness (SR, ER, XR, CR, DR vs IR)
            if extracted_release_type:
                cand_name_low = f"{cand.get('medicine_name', '')} {cand.get('dosage_form', '')}".lower()
                is_sr = any(tag in cand_name_low for tag in ["extended", "sustained", "delayed", "controlled", "sr", "er", "xr", "cr", "dr"])
                if extracted_release_type in ["SR", "ER", "XR", "CR", "DR"]:
                    if is_sr:
                        final_score += 0.08
                        cand["release_type_match"] = True
                    else:
                        final_score -= 0.20
                        cand["release_type_match"] = False
                elif extracted_release_type == "IR":
                    if is_sr:
                        final_score -= 0.20
                        cand["release_type_match"] = False
                    else:
                        cand["release_type_match"] = True

            # Manufacturer evidence (Section 11)
            if extracted_manufacturer and cand.get("manufacturer"):
                if extracted_manufacturer.lower() in cand["manufacturer"].lower() or cand["manufacturer"].lower() in extracted_manufacturer.lower():
                    final_score += 0.04
                    cand["manufacturer_match"] = True

            # Multi-ingredient completeness penalty applied consistently to FTS5 candidates too
            if extracted_ingredients and len(extracted_ingredients) > 1:
                ext_norm_set = set(parse_ingredient_tokens(extracted_ingredients))
                cand_norm_set = set(parse_ingredient_tokens(cand.get("active_ingredients", [])))
                if ext_norm_set and cand_norm_set:
                    missing_ext = ext_norm_set - cand_norm_set
                    if missing_ext:
                        final_score -= 0.20 * len(missing_ext)

            cand["retrieval_score"] = round(max(0.10, min(final_score, 0.99)), 4)

        ranked.sort(key=lambda x: x.get("retrieval_score", 0.0), reverse=True)
        return ranked[:limit]

    def _search_by_ingredients(
        self,
        cur: sqlite3.Cursor,
        ingredients: List[str],
        candidates_map: Dict[str, Dict[str, Any]],
    ) -> None:
        """Finds medicines containing any of the extracted active ingredients, with asymmetric penalties."""
        placeholders = ",".join("?" for _ in ingredients)
        query = f"""
            SELECT DISTINCT medicine_id, ingredient
            FROM ingredient_index
            WHERE ingredient IN ({placeholders})
        """
        try:
            cur.execute(query, ingredients)
            rows = cur.fetchall()
            med_ing_matches: Dict[str, Set[str]] = {}
            for r in rows:
                med_id = r["medicine_id"]
                ing = r["ingredient"]
                med_ing_matches.setdefault(med_id, set()).add(ing)

            # Load full records for matched medicines
            for med_id, matched_ings in med_ing_matches.items():
                cur.execute("SELECT * FROM medicines_master WHERE medicine_id = ?", (med_id,))
                row = cur.fetchone()
                if not row:
                    continue
                rec = dict(row)
                rec_ings = set(json.loads(rec["active_ingredients"]))
                extracted_set = set(ingredients)

                intersection = rec_ings.intersection(extracted_set)
                cand_coverage = len(intersection) / max(len(rec_ings), 1)
                ext_coverage = len(intersection) / max(len(extracted_set), 1)
                extra_ings = rec_ings - extracted_set
                missing_ings = extracted_set - rec_ings

                # Exact ingredient set match (both single and combination)
                if rec_ings == extracted_set:
                    if len(extracted_set) > 1:
                        score = 0.98
                    else:
                        score = 0.92
                else:
                    # Incomplete or over-complete candidate:
                    score = 0.50 + (0.25 * cand_coverage) + (0.15 * ext_coverage)
                    # Heavy penalties for unmentioned extra ingredients or missing required ingredients
                    score -= (0.20 * len(extra_ings))
                    score -= (0.20 * len(missing_ings))
                    score = max(0.10, score)

                if med_id not in candidates_map or candidates_map[med_id]["retrieval_score"] < score:
                    rec["active_ingredients"] = list(rec_ings)
                    rec["retrieval_score"] = round(min(score, 0.99), 4)
                    rec["match_reason"] = f"Matched active ingredients: {' + '.join(sorted(list(intersection)))}"
                    rec["matched_token"] = " + ".join(sorted(list(intersection)))
                    candidates_map[med_id] = rec
        except Exception as exc:
            logger.warning(f"Ingredient search failed: {exc}")

    def _search_fts(
        self,
        cur: sqlite3.Cursor,
        token: str,
        candidates_map: Dict[str, Dict[str, Any]],
        is_variant: bool = False,
    ) -> None:
        sanitized = re.sub(r"[^a-zA-Z0-9\s]", "", token).strip()
        words = [w for w in re.findall(r"[A-Za-z0-9]+", sanitized) if w.upper() not in PACKAGING_BOILERPLATE and not w.isdigit()]
        if not words:
            return

        fts_query = " ".join(f"{w}*" for w in words)
        try:
            cur.execute("""
                SELECT m.*, bm25(medicines_fts) as rank
                FROM medicines_fts f
                JOIN medicines_master m ON f.medicine_id = m.medicine_id
                WHERE medicines_fts MATCH ?
                ORDER BY rank ASC
                LIMIT 25
            """, (fts_query,))
            rows = cur.fetchall()
            for row in rows:
                rec = dict(row)
                med_id = rec["medicine_id"]
                # Convert bm25 negative rank to positive [0.65, 0.95]
                base_score = 0.88 if not is_variant else 0.82

                # Verify token similarity with title, generic, or brand at word level
                # using ONLY identity-bearing query words (never boilerplate substrings like "DRUG").
                def _word_sim(target_text: Optional[str]) -> float:
                    if not target_text:
                        return 0.0
                    target_words = [
                        w for w in re.findall(r"[A-Za-z0-9]+", target_text.upper())
                        if w not in PACKAGING_BOILERPLATE and not w.isdigit()
                    ]
                    if not target_words:
                        return 0.0
                    query_u = " ".join(w.upper() for w in words)
                    if query_u in target_words:
                        return 1.0
                    if len(words) == 1:
                        tok_u = words[0].upper()
                        if len(tok_u) >= 4 and any(tok_u in tw or tw in tok_u for tw in target_words if len(tw) >= 4):
                            return 0.95
                        return max(difflib.SequenceMatcher(None, tok_u, tw).ratio() for tw in target_words)
                    # Multi-word query: require strong per-word coverage rather than matching 1 word.
                    best_per_word = [
                        max(difflib.SequenceMatcher(None, qw.upper(), tw).ratio() for tw in target_words)
                        for qw in words
                    ]
                    return sum(best_per_word) / len(best_per_word)

                sim_name = _word_sim(rec["medicine_name"])
                sim_gen = _word_sim(rec["generic_name"])
                sim_brand = _word_sim(rec["brand_name"])
                best_sim = max(sim_name, sim_gen, sim_brand)

                if best_sim < 0.45:
                    continue

                score = base_score * best_sim

                if med_id not in candidates_map or candidates_map[med_id]["retrieval_score"] < score:
                    rec["active_ingredients"] = json.loads(rec["active_ingredients"]) if isinstance(rec["active_ingredients"], str) else rec["active_ingredients"]
                    rec["retrieval_score"] = round(score, 4)
                    rec["match_reason"] = f"FTS match on '{token}'"
                    rec["matched_token"] = token
                    candidates_map[med_id] = rec
        except Exception:
            # FTS syntax fallback
            pass

    def get_medicine_by_id(self, medicine_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a single verified medicine monograph from the knowledge base by medicine_id, rxnorm_cui, or numeric id."""
        conn = self._get_connection()
        if not conn:
            return None
        cur = conn.cursor()
        try:
            clean_id = medicine_id.strip()
            # 1. Direct medicine_id lookup (e.g. RXN-876528 or MED-001)
            cur.execute("SELECT * FROM medicines_master WHERE medicine_id = ?", (clean_id,))
            row = cur.fetchone()

            # 2. Lookup with normalized RXN- / RXCUI- prefix or rxnorm_cui
            if not row:
                cui = clean_id.replace("RXCUI-", "").replace("RXN-", "")
                cur.execute(
                    "SELECT * FROM medicines_master WHERE rxnorm_cui = ? OR source_id = ? OR medicine_id = ? OR medicine_id = ?",
                    (cui, cui, f"RXN-{cui}", f"RXCUI-{cui}"),
                )
                row = cur.fetchone()

            # 3. Lookup by numeric primary key
            if not row and clean_id.isdigit():
                cur.execute("SELECT * FROM medicines_master WHERE id = ?", (int(clean_id),))
                row = cur.fetchone()

            if row:
                rec = dict(row)
                if isinstance(rec.get("active_ingredients"), str):
                    try:
                        rec["active_ingredients_list"] = json.loads(rec["active_ingredients"])
                    except Exception:
                        rec["active_ingredients_list"] = []
                return rec
            return None
        except Exception as exc:
            logger.warning(f"Lookup by ID failed for '{medicine_id}': {exc}")
            return None

    @staticmethod
    def generate_ocr_variants(token: str) -> List[str]:
        """
        Generates candidate corrections for common OCR character confusions.
        Never replaces blindly; produces ranked alternatives (e.g. AM0XICILLIN -> AMOXICILLIN).
        """
        variants = [token]
        chars = list(token)
        # Check if digits appear inside letters (e.g. AM0XICILLIN)
        for i, c in enumerate(chars):
            if c in OCR_CONFUSIONS:
                # If surrounding characters are letters and current is digit, substitute
                prev_alpha = (i > 0 and chars[i-1].isalpha())
                next_alpha = (i < len(chars) - 1 and chars[i+1].isalpha())
                if prev_alpha and next_alpha and c.isdigit():
                    var_chars = list(chars)
                    var_chars[i] = OCR_CONFUSIONS[c]
                    variants.append("".join(var_chars))
        return variants


SALT_WORDS = {
    "besylate", "hydrochloride", "hcl", "maleate", "tartrate", "succinate",
    "fumarate", "potassium", "sodium", "calcium", "phosphate", "sulfate",
    "sulphate", "valerate", "dipropionate", "acetate", "hydrate", "monohydrate",
    "dihydrate", "trihydrate", "sesquihydrate", "disodium", "dipotassium", "mesylate", "camsylate"
}

CANONICAL_DRUGS = {
    "paracetamol": "acetaminophen",
    "acetaminophen": "acetaminophen",
    "hctz": "hydrochlorothiazide",
    "hydrochlorothiazide": "hydrochlorothiazide",
    "asa": "aspirin",
    "aspirin": "aspirin",
    "amox": "amoxicillin",
    "amoxicillin": "amoxicillin",
    "clavulanate": "clavulanic acid",
    "clavulanic acid": "clavulanic acid",
    "calchek-t": "amlodipine",
    "twynsta": "telmisartan",
    "rifampicin": "rifampin",
    "rifampin": "rifampin",
    "salbutamol": "albuterol",
    "albuterol": "albuterol",
}


def clean_drug_ingredient(name: str) -> str:
    if not name:
        return ""
    tokens = re.split(r"[\s\-_/]+", name.lower().strip())
    filtered = [t for t in tokens if t and t not in SALT_WORDS]
    clean = " ".join(filtered) if filtered else name.lower().strip()
    return CANONICAL_DRUGS.get(clean, DRUG_SYNONYMS.get(clean, clean))


def parse_ingredient_tokens(val: Any) -> List[str]:
    if not val:
        return []
    raw_list: List[str] = []
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                raw_list = [str(x) for x in parsed]
            else:
                raw_list = [val]
        except Exception:
            parts = re.split(r"[/+,;&]|\band\b", val)
            raw_list = [p.strip() for p in parts if p.strip()]
    elif isinstance(val, (list, tuple, set)):
        for item in val:
            if isinstance(item, str):
                parts = re.split(r"[/+,;&]|\band\b", item)
                raw_list.extend(p.strip() for p in parts if p.strip())
            elif item is not None:
                raw_list.append(str(item))

    cleaned = []
    for item in raw_list:
        c = clean_drug_ingredient(item)
        if c:
            cleaned.append(c)
    return cleaned


def extract_candidate_release_type(candidate_text: str) -> Optional[str]:
    """Extracts a canonical modified-release tag (DR, ER, SR, CR) from a catalog product title/form."""
    if not candidate_text:
        return None
    text = f" {candidate_text} "
    if re.search(r"\b(?:delayed[- ]release|dr(?!\.\s*[A-Za-z]))\b", text, re.IGNORECASE):
        return "DR"
    if re.search(r"\b(?:extended[- ]release|er|xr|xl)\b", text, re.IGNORECASE):
        return "ER"
    if re.search(r"\b(?:sustained[- ]release|sr)\b", text, re.IGNORECASE):
        return "SR"
    if re.search(r"\b(?:controlled[- ]release|cr)\b", text, re.IGNORECASE):
        return "CR"
    return None


INVALID_ATTRIBUTE_PLACEHOLDERS = {
    "",
    "standard",
    "unknown",
    "unspecified",
    "not specified",
    "not applicable",
    "n/a",
    "na",
    "none",
    "null",
    "varies",
    "tbd",
    "other",
    "misc",
    "miscellaneous",
    "see label",
    "not available",
    "unavailable",
    "-",
    "--",
}

_VALID_STRENGTH_UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|µg|ug|g|kg|ml|l|iu|u|unt|units?|%|meq|mmol)\b",
    re.IGNORECASE,
)


def normalize_validated_strength(raw: Optional[str]) -> Optional[str]:
    """
    Normalizes a pharmaceutical strength string and verifies it contains a concrete
    numeric quantity with a recognized dosage unit. Returns None for missing, empty,
    placeholder ('Standard', 'unknown', 'N/A', etc.), or unnormalizable strings.
    """
    from ml.data_ingestion.normalize_products import normalize_strength_str

    if not raw:
        return None
    stripped = str(raw).strip()
    if stripped.lower() in INVALID_ATTRIBUTE_PLACEHOLDERS:
        return None
    norm = normalize_strength_str(stripped).lower()
    if not norm or norm in INVALID_ATTRIBUTE_PLACEHOLDERS:
        return None
    if not _VALID_STRENGTH_UNIT_RE.search(norm):
        return None
    return norm


def evaluate_exact_product_evidence(
    candidate: Any,
    extracted_ingredients: Optional[List[str]],
    extracted_strength: Optional[str],
    extracted_dosage_form: Optional[str],
    extracted_release_type: Optional[str] = None,
    require_ingredient_evidence: bool = False,
    require_full_product_evidence: bool = False,
) -> Dict[str, Any]:
    """
    Deterministic evidence gate distinguishing exact-product verification from
    ingredient-only, conflicting, or insufficient catalog/packaging evidence.

    Evaluates four packaging attributes:
    1. Active Ingredient Completeness (exact ingredient set match; no missing/extra).
    2. Strength Equivalence (catalog strength must be present and valid/normalizable,
       and packaging strength must match it when require_full_product_evidence=True).
       Missing, placeholder ('Standard', 'unknown', 'N/A'), or unnormalizable catalog
       strength is treated as INSUFFICIENT evidence — never silently skipped.
    3. Base Dosage Form Compatibility (catalog dosage form must normalize to a known
       pharmaceutical form, and packaging dosage form must match it when
       require_full_product_evidence=True). Missing, placeholder, or unrecognized
       catalog dosage form is treated as INSUFFICIENT evidence — never silently skipped.
    4. Applicable Release Profile (DR/ER/SR/CR vs IR). When neither catalog nor
       packaging specifies a modified-release modifier, release_profile is recorded
       as genuinely inapplicable ('not_applicable', field_checks['release_profile']=None).
       Modified-release candidates require packaging corroboration when
       require_full_product_evidence=True, and any explicit packaging modifier must match.

    Returns a dict with:
      - is_exact: bool
      - match_level: 'EXACT_PRODUCT' | 'INGREDIENT_ONLY' | 'CONFLICTING' | 'INSUFFICIENT'
      - missing_fields: list[str]
      - inapplicable_fields: list[str]
      - conflict_reasons: list[str]
      - reasons: list[str]
      - field_checks: dict[str, bool | None]
      - field_status: dict[str, str]
      - candidate_release_type: str | None
    """
    from app.ocr.fusion import normalize_dosage_form

    conflict_reasons: List[str] = []
    missing_fields: List[str] = []
    missing_catalog_fields: List[str] = []
    missing_reasons: List[str] = []
    inapplicable_fields: List[str] = []
    field_status: Dict[str, str] = {}

    def _cand_val(field: str, default: Any = None) -> Any:
        if isinstance(candidate, dict):
            val = candidate.get(field, default)
        else:
            val = getattr(candidate, field, default)
        return val if val is not None else default

    cand_name = str(_cand_val("medicine_name", "") or "")
    cand_str = str(_cand_val("strength", "") or "").strip()
    cand_df = str(_cand_val("dosage_form", "") or "").strip()
    cand_ings = _cand_val("active_ingredients", [])

    cand_tokens = parse_ingredient_tokens(cand_ings)
    if not cand_tokens:
        cand_generic = str(_cand_val("generic_name", "") or cand_name)
        cand_tokens = parse_ingredient_tokens(cand_generic)

    cand_set = set(cand_tokens)

    # 1. Ingredient set comparison
    ext_tokens = parse_ingredient_tokens(extracted_ingredients) if extracted_ingredients else []
    ext_set = set(ext_tokens)
    ingredient_verified = False

    if ext_set:
        if cand_set:
            missing_ings = ext_set - cand_set
            extra_ings = cand_set - ext_set

            if missing_ings:
                conflict_reasons.append(
                    f"Missing active ingredient(s) on candidate: {', '.join(sorted(list(missing_ings)))}"
                )
            if extra_ings:
                conflict_reasons.append(
                    f"Candidate contains unmentioned active ingredient(s): {', '.join(sorted(list(extra_ings)))}"
                )
            if not missing_ings and not extra_ings:
                ingredient_verified = True
                field_status["active_ingredients"] = "verified"
            else:
                field_status["active_ingredients"] = "conflicting"
        else:
            missing_fields.append("active_ingredients")
            missing_catalog_fields.append("active_ingredients")
            missing_reasons.append("Catalog active ingredients are missing or incomplete")
            field_status["active_ingredients"] = "missing_or_invalid_catalog"
    elif require_ingredient_evidence or require_full_product_evidence:
        missing_fields.append("active_ingredients")
        missing_reasons.append("No active ingredient identified in packaging text to corroborate this candidate")
        field_status["active_ingredients"] = "missing_packaging"
    else:
        field_status["active_ingredients"] = "not_evaluated"

    # 2. Strength comparison (never skip missing, placeholder, or unnormalizable catalog strength)
    norm_cand_str = normalize_validated_strength(cand_str)
    norm_ext_str = normalize_validated_strength(extracted_strength)
    strength_verified: Optional[bool] = False

    if norm_cand_str is None:
        strength_verified = False
        if require_full_product_evidence:
            missing_fields.append("strength")
            missing_catalog_fields.append("strength")
            label = f"'{cand_str}'" if cand_str else "empty"
            missing_reasons.append(
                f"Catalog strength metadata is missing or unnormalizable ({label}); cannot verify exact strength"
            )
            field_status["strength"] = "missing_or_invalid_catalog"
        else:
            field_status["strength"] = "missing_or_invalid_catalog"
    elif norm_ext_str is not None:
        if norm_ext_str == norm_cand_str:
            strength_verified = True
            field_status["strength"] = "verified"
        else:
            strength_verified = False
            field_status["strength"] = "conflicting"
            conflict_reasons.append(
                f"Strength mismatch: packaging '{extracted_strength}' vs catalog '{cand_str}'"
            )
    elif require_full_product_evidence:
        strength_verified = False
        missing_fields.append("strength")
        if extracted_strength and str(extracted_strength).strip():
            missing_reasons.append(
                f"Packaging strength '{extracted_strength}' could not be normalized to verify catalog strength '{cand_str}'"
            )
        else:
            missing_reasons.append(
                f"Packaging strength not detected to verify exact product strength '{cand_str}'"
            )
        field_status["strength"] = "missing_packaging"
    else:
        field_status["strength"] = "missing_packaging"

    # 3. Base dosage form comparison (never skip missing, placeholder, or unrecognized catalog dosage form)
    norm_cand_df = normalize_dosage_form(cand_df)
    norm_ext_df = normalize_dosage_form(extracted_dosage_form)
    dosage_form_verified: Optional[bool] = False

    if norm_cand_df is None:
        dosage_form_verified = False
        if require_full_product_evidence:
            missing_fields.append("dosage_form")
            missing_catalog_fields.append("dosage_form")
            label = f"'{cand_df}'" if cand_df else "empty"
            missing_reasons.append(
                f"Catalog dosage form metadata is missing or unrecognized ({label}); cannot verify exact dosage form"
            )
            field_status["dosage_form"] = "missing_or_invalid_catalog"
        else:
            field_status["dosage_form"] = "missing_or_invalid_catalog"
    elif norm_ext_df is not None:
        if norm_ext_df == norm_cand_df:
            dosage_form_verified = True
            field_status["dosage_form"] = "verified"
        else:
            dosage_form_verified = False
            field_status["dosage_form"] = "conflicting"
            conflict_reasons.append(
                f"Dosage form mismatch: packaging '{extracted_dosage_form}' vs catalog '{cand_df}'"
            )
    elif require_full_product_evidence:
        dosage_form_verified = False
        missing_fields.append("dosage_form")
        if extracted_dosage_form and str(extracted_dosage_form).strip():
            missing_reasons.append(
                f"Packaging dosage form '{extracted_dosage_form}' could not be normalized to verify catalog form '{cand_df}'"
            )
        else:
            missing_reasons.append(
                f"Packaging dosage form not detected to verify exact product form '{cand_df}'"
            )
        field_status["dosage_form"] = "missing_packaging"
    else:
        field_status["dosage_form"] = "missing_packaging"

    # 4. Applicable release profile comparison
    # Genuinely inapplicable when neither catalog nor packaging specifies a modified-release profile.
    cand_rel = extract_candidate_release_type(f"{cand_name} {cand_df}")
    release_verified: Optional[bool] = None

    if cand_rel is not None:
        if extracted_release_type:
            if extracted_release_type == cand_rel:
                release_verified = True
                field_status["release_profile"] = "verified"
            elif extracted_release_type == "IR":
                release_verified = False
                field_status["release_profile"] = "conflicting"
                conflict_reasons.append(
                    f"Release profile mismatch: packaging immediate-release vs {cand_rel} candidate"
                )
            else:
                release_verified = False
                field_status["release_profile"] = "conflicting"
                conflict_reasons.append(
                    f"Release profile mismatch: packaging '{extracted_release_type}' vs catalog '{cand_rel}' formulation"
                )
        elif require_full_product_evidence:
            release_verified = False
            missing_fields.append("release_profile")
            missing_reasons.append(
                f"Packaging release profile not detected to verify '{cand_rel}' formulation"
            )
            field_status["release_profile"] = "missing_packaging"
        else:
            field_status["release_profile"] = "missing_packaging"
    elif extracted_release_type:
        if extracted_release_type in {"SR", "ER", "XR", "CR", "DR"}:
            release_verified = False
            field_status["release_profile"] = "conflicting"
            conflict_reasons.append(
                f"Release profile mismatch: packaging '{extracted_release_type}' vs immediate-release candidate"
            )
        elif extracted_release_type == "IR":
            release_verified = True
            field_status["release_profile"] = "verified"
    else:
        release_verified = None
        inapplicable_fields.append("release_profile")
        field_status["release_profile"] = "not_applicable"

    all_reasons = conflict_reasons + (
        missing_reasons if (require_full_product_evidence or require_ingredient_evidence) else []
    )
    if conflict_reasons:
        match_level = "CONFLICTING"
    elif "active_ingredients" in missing_fields or missing_catalog_fields:
        match_level = "INSUFFICIENT"
    elif missing_fields:
        match_level = "INGREDIENT_ONLY"
    else:
        match_level = "EXACT_PRODUCT"

    is_exact = (
        len(conflict_reasons) == 0
        and (not require_ingredient_evidence or "active_ingredients" not in missing_fields)
        and (not require_full_product_evidence or (len(missing_fields) == 0 and len(missing_catalog_fields) == 0))
    )

    return {
        "is_exact": is_exact,
        "match_level": match_level,
        "missing_fields": missing_fields,
        "inapplicable_fields": inapplicable_fields,
        "conflict_reasons": conflict_reasons,
        "reasons": all_reasons,
        "field_checks": {
            "active_ingredients": ingredient_verified,
            "strength": bool(strength_verified) if strength_verified is not None else None,
            "dosage_form": bool(dosage_form_verified) if dosage_form_verified is not None else None,
            "release_profile": release_verified,
        },
        "field_status": field_status,
        "candidate_release_type": cand_rel,
    }


def check_exact_product_match(
    candidate: Any,
    extracted_ingredients: Optional[List[str]],
    extracted_strength: Optional[str],
    extracted_dosage_form: Optional[str],
    extracted_release_type: Optional[str] = None,
    require_ingredient_evidence: bool = False,
    require_full_product_evidence: bool = False,
) -> Tuple[bool, List[str]]:
    """
    Deterministic gate that evaluates whether a candidate record satisfies exact-match
    requirements for IDENTIFIED status. Thin wrapper over evaluate_exact_product_evidence().
    """
    result = evaluate_exact_product_evidence(
        candidate=candidate,
        extracted_ingredients=extracted_ingredients,
        extracted_strength=extracted_strength,
        extracted_dosage_form=extracted_dosage_form,
        extracted_release_type=extracted_release_type,
        require_ingredient_evidence=require_ingredient_evidence,
        require_full_product_evidence=require_full_product_evidence,
    )
    return result["is_exact"], result["reasons"]


_retriever_instance: Optional[KnowledgeBaseRetriever] = None


def get_retriever() -> KnowledgeBaseRetriever:
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = KnowledgeBaseRetriever()
    return _retriever_instance

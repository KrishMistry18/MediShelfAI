"""Dual-engine OCR extractor: EasyOCR 1.7.2 (research) & Tesseract (slim production).

Selects engine via OCR_ENGINE env var:
  - 'tesseract' : Subprocess Tesseract OCR via pytesseract (~0 MiB persistent RAM; Render Free compatible)
  - 'easyocr'   : Full CRAFT + CRNN EasyOCR 1.7.2 pipeline (local research workflow)
  - 'auto'      : Uses EasyOCR when installed, else Tesseract when available
"""

from __future__ import annotations

import importlib.util
import io
import os
import shutil
import threading
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from app.ocr.preprocess import MAX_OCR_DIMENSION, assess_image_quality, preprocess_for_ocr
from app.ocr.schemas import ImageQualityAssessment, OCRTextLine

# Guard against decompression-bomb memory spikes on untrusted uploads.
Image.MAX_IMAGE_PIXELS = 25_000_000


def _resolve_ocr_engine(requested: Optional[str] = None) -> str:
    choice = (requested or os.getenv("OCR_ENGINE") or "auto").strip().lower()
    if choice in {"tesseract", "tess"}:
        return "tesseract"
    if choice == "easyocr":
        return "easyocr"
    if importlib.util.find_spec("easyocr") is not None:
        return "easyocr"
    if importlib.util.find_spec("pytesseract") is not None and shutil.which("tesseract"):
        return "tesseract"
    return "easyocr"


def _open_bounded_rgb(image_input: Union[bytes, bytearray, Image.Image, np.ndarray]) -> Image.Image:
    if isinstance(image_input, (bytes, bytearray)):
        pil_image = Image.open(io.BytesIO(image_input))
        try:
            pil_image.draft("RGB", (MAX_OCR_DIMENSION, MAX_OCR_DIMENSION))
        except Exception:
            pass
    elif isinstance(image_input, Image.Image):
        pil_image = image_input
    elif isinstance(image_input, np.ndarray):
        pil_image = Image.fromarray(image_input)
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    return pil_image


class OCRExtractor:
    """
    Production OCR wrapper supporting EasyOCR 1.7.2 (research) and Tesseract (slim CPU).
    Always exposes the true active engine via `engine_name` — never mislabels Tesseract output.
    """

    def __init__(self, languages: Optional[List[str]] = None, engine: Optional[str] = None):
        self.languages = languages or ["en"]
        self.engine = _resolve_ocr_engine(engine)
        self._reader = None
        self._tesseract_version: Optional[str] = None
        self._lock = threading.Lock()

    @property
    def engine_name(self) -> str:
        if self.engine == "tesseract":
            if self._tesseract_version is None:
                try:
                    import pytesseract
                    self._tesseract_version = str(pytesseract.get_tesseract_version()).splitlines()[0].strip()
                except Exception:
                    self._tesseract_version = "unknown"
            return f"Tesseract {self._tesseract_version}"
        return "EasyOCR 1.7.2"

    @property
    def reader(self):
        with self._lock:
            if self._reader is None:
                import easyocr
                self._reader = easyocr.Reader(self.languages, gpu=False, download_enabled=False)
            return self._reader

    def _run_tesseract(self, processed_rgb: np.ndarray) -> Tuple[str, List[OCRTextLine]]:
        import pytesseract
        from pytesseract import Output

        # Pass single-channel grayscale bounded to 1024px for ~3x faster CPU OCR on low-vCPU hosts.
        pil_gray = Image.fromarray(processed_rgb).convert("L")
        if max(pil_gray.size) > 1024:
            pil_gray.thumbnail((1024, 1024), Image.Resampling.BILINEAR)

        # Tesseract obeys OMP_THREAD_LIMIT (not OMP_NUM_THREADS); pinning to 1 eliminates
        # multi-thread thrashing and memory spikes on Render Free (0.1 vCPU / 512 MiB).
        tess_timeout = int(os.getenv("TESSERACT_TIMEOUT_SECONDS", "45"))
        os.environ["OMP_THREAD_LIMIT"] = "1"
        data = pytesseract.image_to_data(
            pil_gray,
            lang="eng",
            config="--oem 1 --psm 3",
            output_type=Output.DICT,
            timeout=tess_timeout,
        )

        # Group recognized words back into physical text lines preserving bounding boxes & confidences.
        grouped: Dict[Tuple[int, int, int], Dict[str, object]] = {}
        n = len(data.get("text", []))
        for i in range(n):
            raw_tok = str(data["text"][i]).strip()
            if not raw_tok:
                continue
            try:
                conf_val = float(data["conf"][i])
            except (TypeError, ValueError):
                conf_val = -1.0
            if conf_val < 0:
                continue

            key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
            x1 = int(data["left"][i])
            y1 = int(data["top"][i])
            x2 = x1 + int(data["width"][i])
            y2 = y1 + int(data["height"][i])
            if key not in grouped:
                grouped[key] = {
                    "words": [raw_tok],
                    "confs": [conf_val / 100.0],
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            else:
                entry = grouped[key]
                entry["words"].append(raw_tok)  # type: ignore[union-attr]
                entry["confs"].append(conf_val / 100.0)  # type: ignore[union-attr]
                entry["x1"] = min(int(entry["x1"]), x1)
                entry["y1"] = min(int(entry["y1"]), y1)
                entry["x2"] = max(int(entry["x2"]), x2)
                entry["y2"] = max(int(entry["y2"]), y2)

        lines: List[OCRTextLine] = []
        text_snippets: List[str] = []
        for entry in grouped.values():
            line_text = " ".join(entry["words"]).strip()  # type: ignore[arg-type]
            if not line_text:
                continue
            confs: List[float] = entry["confs"]  # type: ignore[assignment]
            mean_conf = sum(confs) / len(confs) if confs else 0.0
            x1, y1, x2, y2 = int(entry["x1"]), int(entry["y1"]), int(entry["x2"]), int(entry["y2"])
            lines.append(
                OCRTextLine(
                    text=line_text,
                    confidence=round(float(mean_conf), 4),
                    bounding_box=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                )
            )
            text_snippets.append(line_text)

        return "\n".join(text_snippets), lines

    def _run_easyocr(self, processed_rgb: np.ndarray) -> Tuple[str, List[OCRTextLine]]:
        ocr_results = self.reader.readtext(processed_rgb)
        lines: List[OCRTextLine] = []
        text_snippets: List[str] = []

        for bbox, text, conf in ocr_results:
            cleaned_text = str(text).strip()
            if not cleaned_text:
                continue
            poly_coords = [[int(pt[0]), int(pt[1])] for pt in bbox]
            lines.append(
                OCRTextLine(
                    text=cleaned_text,
                    confidence=round(float(conf), 4),
                    bounding_box=poly_coords,
                )
            )
            text_snippets.append(cleaned_text)

        return "\n".join(text_snippets), lines

    def extract_text(
        self,
        image_input: Union[bytes, Image.Image, np.ndarray],
    ) -> Tuple[str, List[OCRTextLine], ImageQualityAssessment, float]:
        start_time = time.perf_counter()
        pil_image = _open_bounded_rgb(image_input)

        # 1. Quality Assessment Gate
        quality = assess_image_quality(pil_image)
        if not quality.is_acceptable:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return "", [], quality, latency_ms

        # 2. Image Preprocessing for OCR (early bounded resize + CLAHE)
        processed_rgb = preprocess_for_ocr(pil_image)

        # 3. Execute configured OCR engine
        if self.engine == "tesseract":
            raw_text, lines = self._run_tesseract(processed_rgb)
        else:
            raw_text, lines = self._run_easyocr(processed_rgb)

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return raw_text, lines, quality, latency_ms

    def extract(
        self,
        image_input: Union[bytes, Image.Image, np.ndarray],
    ) -> Tuple[str, List[OCRTextLine], ImageQualityAssessment, float]:
        return self.extract_text(image_input)


_extractor_instance: Optional[OCRExtractor] = None
_extractor_engine: Optional[str] = None
_singleton_lock = threading.Lock()


def get_ocr_extractor() -> OCRExtractor:
    global _extractor_instance, _extractor_engine
    engine = _resolve_ocr_engine()
    with _singleton_lock:
        if _extractor_instance is None or _extractor_engine != engine:
            _extractor_instance = OCRExtractor(engine=engine)
            _extractor_engine = engine
        return _extractor_instance

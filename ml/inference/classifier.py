"""Dual-backend medicine packaging classifier (ONNX Runtime slim production + PyTorch research).

Selects backend via INFERENCE_BACKEND env var:
  - 'onnx'    : Uses onnxruntime + numpy + Pillow ONLY (zero PyTorch import; Render Free compatible)
  - 'pytorch' : Uses the original MobileNetV3-Small PyTorch checkpoint (full research workflow)
  - 'auto'    : Uses 'pytorch' when torch/torchvision are installed, else 'onnx'
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image

from ml.preprocessing.image_pipeline import IMAGENET_MEAN, IMAGENET_STD, get_eval_transforms, validate_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CHECKPOINT = PROJECT_ROOT / "ml" / "artifacts" / "model" / "medicine_classifier.pt"
DEFAULT_ONNX_MODEL = PROJECT_ROOT / "ml" / "artifacts" / "model" / "medicine_classifier.onnx"
DEFAULT_ONNX_META = PROJECT_ROOT / "ml" / "artifacts" / "model" / "medicine_classifier.onnx.json"
CONFIDENCE_THRESHOLD = 0.60


def _resolve_backend(requested: Optional[str] = None) -> str:
    choice = (requested or os.getenv("INFERENCE_BACKEND") or "auto").strip().lower()
    if choice in {"onnx", "onnxruntime"}:
        return "onnx"
    if choice in {"pytorch", "torch"}:
        return "pytorch"
    # Auto: keep PyTorch for local research installs; use ONNX in slim containers without torch.
    has_torch = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None
    if has_torch:
        return "pytorch"
    if DEFAULT_ONNX_MODEL.exists() and importlib.util.find_spec("onnxruntime") is not None:
        return "onnx"
    return "pytorch"


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class OnnxMedicineClassifier:
    """Lightweight CPU inference backend using ONNX Runtime (no PyTorch dependency)."""

    backend_name = "onnxruntime"

    def __init__(
        self,
        model_path: Union[str, Path] = DEFAULT_ONNX_MODEL,
        meta_path: Union[str, Path] = DEFAULT_ONNX_META,
        threshold: float = CONFIDENCE_THRESHOLD,
    ):
        import onnxruntime as ort

        self.checkpoint_path = Path(model_path)
        self.meta_path = Path(meta_path)
        self.threshold = threshold
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {self.checkpoint_path}")
        if not self.meta_path.exists():
            raise FileNotFoundError(f"ONNX metadata sidecar not found at {self.meta_path}")

        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.class_names: List[str] = list(meta.get("class_names", []))
        self.image_size: int = int(meta.get("image_size", 224))
        norm = meta.get("normalization") or {}
        mean = norm.get("mean", IMAGENET_MEAN)
        std = norm.get("std", IMAGENET_STD)
        self._mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
        self._std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        sess_opts.enable_mem_pattern = False
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self._session = ort.InferenceSession(
            str(self.checkpoint_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    def _preprocess(self, pil_image: Image.Image) -> np.ndarray:
        resized = pil_image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))
        arr = (arr - self._mean) / self._std
        return np.expand_dims(arr, axis=0).astype(np.float32)

    def predict(
        self,
        image_input: Union[str, Path, bytes, Image.Image],
        top_k: int = 3,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        active_threshold = threshold if threshold is not None else self.threshold
        start_time = time.perf_counter()

        pil_image = validate_image(image_input)
        ort_input = self._preprocess(pil_image)
        logits = self._session.run([self._output_name], {self._input_name: ort_input})[0]
        probs = _softmax_np(logits)[0]

        k = min(top_k, len(self.class_names))
        top_indices = np.argsort(-probs)[:k].tolist()
        predictions: List[Dict[str, Any]] = [
            {
                "class_name": self.class_names[idx],
                "confidence": round(float(probs[idx]), 4),
            }
            for idx in top_indices
        ]

        top_pred = predictions[0] if predictions else None
        top_confidence = top_pred["confidence"] if top_pred else 0.0
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "top_prediction": top_pred,
            "predictions": predictions,
            "is_confident": top_confidence >= active_threshold,
            "confidence_threshold": active_threshold,
            "inference_time_ms": elapsed_ms,
            "total_classes": len(self.class_names),
            "backend": self.backend_name,
            "closed_set_scope": "10-class closed-set; softmax confidence reflects relative class distribution over trained classes, not calibrated probability of real-world membership.",
        }


class MedicineClassifier:
    """
    Research/full PyTorch inference service for medicine packaging classification.
    Loads the fine-tuned MobileNetV3-Small checkpoint once and provides deterministic
    CPU/CUDA evaluation with confidence thresholding.
    """

    backend_name = "pytorch"

    def __init__(self, checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT, threshold: float = CONFIDENCE_THRESHOLD):
        self.checkpoint_path = Path(checkpoint_path)
        self.threshold = threshold
        self.device = None
        self.model = None
        self.class_names: List[str] = []
        self.image_size: int = 224
        self.transforms = None
        self._load_checkpoint()

    def _load_checkpoint(self) -> None:
        import torch
        import torch.nn as nn
        from torchvision import models

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found at {self.checkpoint_path}. "
                "Ensure training has completed before running inference."
            )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.class_names = checkpoint.get("class_names", [])
        self.image_size = checkpoint.get("image_size", 224)
        num_classes = len(self.class_names)

        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.Hardswish(),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes),
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()

        self.model = model
        self.transforms = get_eval_transforms(image_size=self.image_size)

    def predict(
        self,
        image_input: Union[str, Path, bytes, Image.Image],
        top_k: int = 3,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        import torch
        import torch.nn.functional as F

        active_threshold = threshold if threshold is not None else self.threshold
        start_time = time.perf_counter()

        pil_image = validate_image(image_input)
        tensor = self.transforms(pil_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0)

        k = min(top_k, len(self.class_names))
        top_probs, top_indices = torch.topk(probs, k=k)
        top_probs = top_probs.cpu().numpy().tolist()
        top_indices = top_indices.cpu().numpy().tolist()

        predictions: List[Dict[str, Any]] = [
            {"class_name": self.class_names[idx], "confidence": round(float(prob), 4)}
            for prob, idx in zip(top_probs, top_indices)
        ]

        top_pred = predictions[0] if predictions else None
        top_confidence = top_pred["confidence"] if top_pred else 0.0
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "top_prediction": top_pred,
            "predictions": predictions,
            "is_confident": top_confidence >= active_threshold,
            "confidence_threshold": active_threshold,
            "inference_time_ms": elapsed_ms,
            "total_classes": len(self.class_names),
            "backend": self.backend_name,
            "closed_set_scope": "10-class closed-set; softmax confidence reflects relative class distribution over trained classes, not calibrated probability of real-world membership.",
        }


_classifier_instance: Optional[Union[MedicineClassifier, OnnxMedicineClassifier]] = None
_classifier_backend: Optional[str] = None


def get_classifier() -> Union[MedicineClassifier, OnnxMedicineClassifier]:
    global _classifier_instance, _classifier_backend
    backend = _resolve_backend()
    if _classifier_instance is None or _classifier_backend != backend:
        if backend == "onnx":
            _classifier_instance = OnnxMedicineClassifier()
        else:
            _classifier_instance = MedicineClassifier()
        _classifier_backend = backend
    return _classifier_instance

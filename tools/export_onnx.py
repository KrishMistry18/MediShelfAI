"""Export the verified PyTorch MobileNetV3-Small checkpoint to ONNX and verify equivalence.

Generates:
  - ml/artifacts/model/medicine_classifier.onnx
  - ml/artifacts/model/medicine_classifier.onnx.json (sidecar metadata so ONNX
    runtime never imports PyTorch)

Verifies numerical equivalence (probabilities, top-1, top-3) against PyTorch
across all 50 held-out images in ml/datasets/test.

Usage:
  python tools/export_onnx.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from ml.inference.classifier import MedicineClassifier  # noqa: E402

PT_PATH = PROJECT_ROOT / "ml" / "artifacts" / "model" / "medicine_classifier.pt"
ONNX_PATH = PROJECT_ROOT / "ml" / "artifacts" / "model" / "medicine_classifier.onnx"
META_PATH = PROJECT_ROOT / "ml" / "artifacts" / "model" / "medicine_classifier.onnx.json"
TEST_DIR = PROJECT_ROOT / "ml" / "datasets" / "test"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def preprocess_numpy(pil_image: Image.Image, image_size: int) -> np.ndarray:
    resized = pil_image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.expand_dims(arr, axis=0).astype(np.float32)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def main() -> int:
    print(f"Loading PyTorch checkpoint: {PT_PATH}")
    pt_clf = MedicineClassifier(checkpoint_path=PT_PATH)
    pt_clf.model.eval()
    image_size = pt_clf.image_size
    class_names = list(pt_clf.class_names)

    dummy = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    print(f"Exporting ONNX model -> {ONNX_PATH} (opset 18, dynamic batch disabled for lean CPU runtime)")
    torch.onnx.export(
        pt_clf.model,
        dummy,
        str(ONNX_PATH),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
    )

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(ONNX_PATH), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    test_images = []
    for cdir in sorted(p for p in TEST_DIR.iterdir() if p.is_dir()):
        for img_path in sorted(cdir.glob("*.jpg")):
            test_images.append((img_path, cdir.name))

    max_prob_diff = 0.0
    top1_matches = 0
    top3_matches = 0
    onnx_top1_hits = 0
    onnx_top3_hits = 0

    for img_path, true_class in test_images:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            pt_tensor = pt_clf.transforms(rgb).unsqueeze(0)
            with torch.no_grad():
                pt_probs = torch.softmax(pt_clf.model(pt_tensor), dim=1).numpy()

            ort_in = preprocess_numpy(rgb, image_size)
            ort_logits = session.run(["logits"], {"input": ort_in})[0]
            ort_probs = softmax_np(ort_logits)

        diff = float(np.max(np.abs(pt_probs - ort_probs)))
        max_prob_diff = max(max_prob_diff, diff)

        pt_top3 = [class_names[i] for i in np.argsort(-pt_probs[0])[:3]]
        ort_top3 = [class_names[i] for i in np.argsort(-ort_probs[0])[:3]]
        if pt_top3[0] == ort_top3[0]:
            top1_matches += 1
        if pt_top3 == ort_top3:
            top3_matches += 1
        if ort_top3[0] == true_class:
            onnx_top1_hits += 1
        if true_class in ort_top3:
            onnx_top3_hits += 1

    meta = {
        "model_name": "MediShelf MobileNetV3-Small (ONNX Export)",
        "architecture": "mobilenet_v3_small",
        "source_checkpoint_path": "ml/artifacts/model/medicine_classifier.pt",
        "source_checkpoint_sha256": sha256_file(PT_PATH),
        "onnx_path": "ml/artifacts/model/medicine_classifier.onnx",
        "onnx_sha256": sha256_file(ONNX_PATH),
        "onnx_size_bytes": ONNX_PATH.stat().st_size,
        "opset_version": 17,
        "class_names": class_names,
        "image_size": image_size,
        "confidence_threshold": pt_clf.threshold,
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "equivalence_verification": {
            "dataset_split": "ml/datasets/test",
            "sample_count": len(test_images),
            "max_abs_probability_diff": round(max_prob_diff, 8),
            "top1_agreement": f"{top1_matches}/{len(test_images)}",
            "top3_agreement": f"{top3_matches}/{len(test_images)}",
            "onnx_test_top1_hits": onnx_top1_hits,
            "onnx_test_top1_accuracy": round(onnx_top1_hits / len(test_images), 4),
            "onnx_test_top3_hits": onnx_top3_hits,
            "onnx_test_top3_accuracy": round(onnx_top3_hits / len(test_images), 4),
        },
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"ONNX size: {ONNX_PATH.stat().st_size:,} bytes ({ONNX_PATH.stat().st_size / (1024*1024):.2f} MiB)")
    print(f"ONNX SHA-256: {meta['onnx_sha256']}")
    print(f"Equivalence on n={len(test_images)}: max_abs_diff={max_prob_diff:.2e}, top1={top1_matches}/{len(test_images)}, top3={top3_matches}/{len(test_images)}")
    print(f"ONNX accuracy: top1={onnx_top1_hits}/{len(test_images)} ({meta['equivalence_verification']['onnx_test_top1_accuracy']:.4f}), top3={onnx_top3_hits}/{len(test_images)} ({meta['equivalence_verification']['onnx_test_top3_accuracy']:.4f})")

    assert max_prob_diff < 1e-3, f"ONNX probability drift too high: {max_prob_diff}"
    assert top1_matches == len(test_images), "Top-1 mismatch between PyTorch and ONNX"
    assert top3_matches == len(test_images), "Top-3 mismatch between PyTorch and ONNX"
    print("ONNX_EXPORT_AND_EQUIVALENCE_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

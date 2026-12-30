# MediShelf AI — Production Backend Container (Render Free 512 MiB Compatible)
# Uses ONNX Runtime (MobileNetV3-Small export, zero PyTorch) + Tesseract OCR subprocess
# (zero persistent OCR model RAM) to stay safely below 512 MiB RSS.
# Full PyTorch + EasyOCR research environment remains in backend/requirements.txt.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    ENVIRONMENT=staging \
    PYTHONPATH="/app:/app/backend" \
    INFERENCE_BACKEND=onnx \
    OCR_ENGINE=tesseract \
    SCAN_MAX_CONCURRENCY=1 \
    OMP_NUM_THREADS=1 \
    OMP_THREAD_LIMIT=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    TESSERACT_TIMEOUT_SECONDS=45

WORKDIR /app

# Install lightweight system dependencies for OpenCV headless and Tesseract OCR
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && tesseract --version | head -n 1

# Install slim production Python dependencies (no torch, no torchvision, no easyocr)
COPY backend/requirements-render.txt ./backend/requirements-render.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r ./backend/requirements-render.txt

# Copy application code, pre-computed model checkpoints (including ONNX export), and knowledge base archive
COPY backend ./backend
COPY ml ./ml
COPY data ./data
COPY tools ./tools

# Unpack the committed, verified knowledge base archive and verify provenance + model artifacts
RUN python tools/unpack_knowledge_db.py --remove-archive && \
    python -c "from pathlib import Path; \
assert Path('ml/artifacts/model/medicine_classifier.onnx').exists(), 'Missing ONNX model'; \
assert Path('ml/artifacts/model/medicine_classifier.onnx.json').exists(), 'Missing ONNX metadata sidecar'; \
import importlib.util; \
assert importlib.util.find_spec('torch') is None, 'PyTorch must not be installed in slim Render image'; \
assert importlib.util.find_spec('easyocr') is None, 'EasyOCR must not be installed in slim Render image'; \
print('Verified slim ONNX + Tesseract runtime profile')"

# Pre-seed application database from curated monographs
RUN python -c "from app.database.session import engine, SessionLocal; from app.database.base import Base; from app.database.seed import seed_medicines; Base.metadata.create_all(bind=engine); db = SessionLocal(); seed_medicines(db); db.close()"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

CMD ["python", "tools/serve_api.py", "--host", "0.0.0.0", "--port", "8000", "--no-reload"]

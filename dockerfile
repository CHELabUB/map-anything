# ---------- Base: Python 3.12 ----------
FROM python:3.12-slim

# ---------- Build args / env ----------
ARG DEBIAN_FRONTEND=noninteractive
ARG TORCH_CUDA_INDEX_URL=https://download.pytorch.org/whl/cu121
ARG MAPANYTHING_MODEL=facebook/map-anything-apache

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HOME=/root/.cache/huggingface \
    TRANSFORMERS_CACHE=/root/.cache/huggingface/hub \
    OPENCV_IO_ENABLE_OPENEXR=1

# ---------- System packages ----------
# System packages: need build-essential for gcc/g++/make
RUN --mount=type=cache,target=/var/cache/apt \
    apt-get update && apt-get install -y --no-install-recommends \
      git curl ca-certificates \
      libglib2.0-0 libsm6 libxext6 libxrender1 libgl1 \
      ffmpeg unzip \
      build-essential pkg-config \
    && rm -rf /var/lib/apt/lists/*

# ---------- PyTorch (CUDA 12.1 wheels) ----------
# Torch first (CUDA 12.1 wheels as before)
RUN pip install --index-url $TORCH_CUDA_INDEX_URL torch torchvision torchaudio

# Tooling + make sure setuptools is compatible with older pyproject styles
RUN pip install -U pip wheel "setuptools<77"

# Preinstall build deps so editable install can see headers during compile
RUN pip install -U numpy cython

# ---------- Copy repo and install ----------
WORKDIR /workspace/map-anything
COPY . .

RUN pip install -e ".[all]"

# ---------- Optional: warm the HF cache ----------
RUN python - <<'PY'
import os
from mapanything.models import MapAnything
name = os.environ.get("MAPANYTHING_MODEL", "facebook/map-anything-apache")
try:
    m = MapAnything.from_pretrained(name)
    print("Cached:", m is not None)
except Exception as e:
    print("Skipping cache warmup:", e)
PY

# Default workdir and entrypoint
WORKDIR /workspace/map-anything
CMD ["bash"]

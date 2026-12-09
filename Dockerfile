# ---------------------------------------------------------------------------
# DocuMind container image          (full explanation: docs/03_DOCKER_GUIDE.md)
#   build:  docker build -t documind .
#   run:    docker run -p 8000:8000 --env-file .env documind
# ---------------------------------------------------------------------------

# 1) Base image: a minimal Debian Linux with Python 3.10 preinstalled.
#    "slim" drops compilers/docs we don't need -> much smaller image.
FROM python:3.10-slim

# 2) Environment variables for Python inside the container:
#    PYTHONDONTWRITEBYTECODE - don't write .pyc cache files
#    PYTHONUNBUFFERED        - print logs immediately (no buffering)
#    PIP_NO_CACHE_DIR        - don't keep pip's download cache in the image
#    HF_HOME                 - where Hugging Face stores the downloaded model
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache

# 3) All following commands run inside /app in the container.
WORKDIR /app

# 4) Install dependencies BEFORE copying the source code.
#    Docker caches each instruction as a "layer". requirements.txt rarely
#    changes, so editing app code later reuses this slow layer.
#    The CPU-only PyTorch wheel is ~200 MB instead of ~2 GB for the CUDA build.
#    --index-url REPLACES PyPI, so torch's own dependencies also come from the
#    PyTorch server; --extra-index-url keeps PyPI available for the ones it lacks.
#    torch==2.14.1 still resolves to the CPU build "2.14.1+cpu" (PEP 440).
COPY requirements.txt .
RUN pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
      --extra-index-url https://pypi.org/simple \
 && pip install -r requirements.txt

# 5) Security: create an unprivileged user (we will run as it, not as root).
#    Then download the embedding model at BUILD time (fast start, no internet
#    needed at runtime) and set ownership IN THE SAME RUN.
#    Why the same RUN? Layers are read-only: a later `chown` would copy every
#    file into a new layer (copy-on-write) and store the 90 MB model twice.
RUN useradd --create-home appuser \
 && python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
 && mkdir -p /app/storage \
 && chown -R appuser /opt/hf-cache /app/storage

# 6) Copy the application code (last, because it changes most often).
#    --chown sets the owner while copying - no extra layer.
COPY --chown=appuser app ./app

# 7) From here on, everything (including the running app) is appuser.
USER appuser

# 8) Document the port, and tell Docker how to check the app is healthy.
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# 9) The command the container runs. 0.0.0.0 = accept connections from outside
#    the container (127.0.0.1 would only be reachable from inside it).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# NOT-BUG-AGENT: API + nightly scheduler image, with the embedding model baked in (no download at start).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/models \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# 1. CPU-only PyTorch + Python dependencies (cached layer: changes only with requirements.txt)
RUN pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2. Bake the embedding model into the image (cached layer: changes only with these build args).
#    Defaults = the recommended BGE-M3. To bake another preset, change both args (see docker-compose.yml).
ARG EMBEDDING_MODEL=bge-m3
ARG MODEL_HF_ID=BAAI/bge-m3
ARG MODEL_TRUST_REMOTE_CODE=false
COPY docker/download_model.py /tmp/download_model.py
RUN python /tmp/download_model.py "$MODEL_HF_ID" /opt/models/model "$MODEL_TRUST_REMOTE_CODE" \
    && rm -rf /tmp/download_model.py /opt/models/hub /opt/models/model/.cache \
    && chmod -R a+rX /opt/models

# Containers never contact Hugging Face: the model folder above is all they use
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    EMBEDDING_MODEL=${EMBEDDING_MODEL} \
    EMBEDDING_MODEL_PATH=/opt/models/model

# 3. Application code (small layer: rebuilding after a code change takes seconds)
COPY notbug/ notbug/
RUN useradd --system --uid 10001 --no-create-home app
USER app

EXPOSE 8000
ENTRYPOINT ["python", "-m", "notbug"]
CMD ["api"]

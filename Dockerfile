FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/opt/models
WORKDIR /app

# CPU-only PyTorch: far smaller than the default GPU build.
RUN pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-prod.txt .
RUN pip install -r requirements-prod.txt

# Download the embedding model at build time so startup doesn't depend on HuggingFace.
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL}
RUN python -c "import os; from sentence_transformers import SentenceTransformer as S; S(os.environ['EMBEDDING_MODEL'])"

RUN useradd --uid 10001 --create-home app && chown -R app:app /opt/models
COPY app ./app
COPY frontend ./frontend
COPY start.sh .

# Safe production defaults; override any of them in your host's dashboard.
ENV ENVIRONMENT=production HF_HUB_OFFLINE=1 \
    UPLOAD_DIR=/app/data/uploads VECTORSTORE_DIR=/app/data/vectorstore \
    RATE_LIMIT_CHAT_PER_MINUTE=20 RATE_LIMIT_UPLOAD_PER_MINUTE=10 RATE_LIMIT_GLOBAL_PER_MINUTE=60 \
    TRUSTED_PROXY_HOPS=1 MAX_DOCUMENTS_PER_SESSION=20 MAX_STORAGE_MB=500

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health/ready' % os.getenv('PORT','8000'))"
CMD ["sh", "/app/start.sh"]

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/huggingface \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-eng \
        libgomp1 \
        poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to avoid pulling multi-GB CUDA wheels
RUN python -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu torch

COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

# Pre-download pinned embedding model (and optional reranker) at build time
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
    SentenceTransformer('BAAI/bge-small-en-v1.5', revision='5c38ec7c405ec4b44b94cc5a9bb96e735b38267a', device='cpu'); \
    CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2', max_length=512, \
        revision='233902d25c440f23af6f7d6e94d2946bac0bee0a', device='cpu')"

# Prevent network calls to Hugging Face at runtime
ENV HF_HUB_OFFLINE=1

COPY api ./api
COPY config ./config
COPY documents ./documents
COPY eval ./eval
COPY ingest ./ingest
COPY llm ./llm
COPY optimize ./optimize
COPY tests ./tests
COPY data/supersession.yaml ./data/supersession.yaml

RUN python -m ingest.extract \
    && python -m ingest.clean \
    && python -m ingest.chunk \
    && python -m ingest.build_index --config config/search.yaml

RUN mkdir -p /app/reports

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
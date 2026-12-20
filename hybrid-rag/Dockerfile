# Build from the shared-workspace root so the context includes shared/:
#   docker build -f hybrid-rag/Dockerfile -t hybrid-rag .
# platform_shared is the separate package under shared/, installed editable
# before this project so its platform-shared dependency is satisfied locally.
# CPU-only PyTorch keeps the image around ~1.2 GB.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PLATFORM_ROOT=/app \
    HF_HOME=/data/hf \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app
COPY shared /app/shared
COPY hybrid-rag /app/

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install --no-cache-dir -e /app/shared \
 && pip install --no-cache-dir -e /app

EXPOSE 8002

HEALTHCHECK --interval=20s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8002/health', timeout=4).status == 200 else 1)"

# Mount the built indexes + corpus (or bake them in) at /app/data (or point
# RAG_INDEX_DIR / RAG_CORPUS_DIR elsewhere). The Hugging Face embedding/reranker
# weights are cached under /data/hf.
CMD ["python", "-m", "rag.cli", "serve", "--host", "0.0.0.0", "--port", "8002"]

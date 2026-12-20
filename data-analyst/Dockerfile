# Build from the shared-workspace root so the context includes shared/:
#   docker build -f data-analyst/Dockerfile -t data-analyst .
# platform_shared is the separate package under shared/, installed editable
# before this project so its platform-shared dependency is satisfied locally.
# Runtime mounts needed:
#   Spider raw data (parquet + spider_data/database) -> /data/spider (SPIDER_DIR)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PLATFORM_ROOT=/app \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app
COPY shared /app/shared
COPY data-analyst /app/

RUN pip install --no-cache-dir -e /app/shared \
 && pip install --no-cache-dir -e /app

EXPOSE 8501

HEALTHCHECK --interval=20s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).status == 200 else 1)"

CMD ["streamlit", "run", "ui/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

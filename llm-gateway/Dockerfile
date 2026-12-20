# Build from the shared-workspace root so the context includes shared/:
#   docker build -f llm-gateway/Dockerfile -t llm-gateway .
# platform_shared is the separate package under shared/, installed editable
# before this project so its platform-shared dependency is satisfied locally.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PLATFORM_ROOT=/app

WORKDIR /app
COPY shared /app/shared
COPY llm-gateway /app/

RUN pip install --no-cache-dir -e /app/shared \
 && pip install --no-cache-dir -e /app

EXPOSE 8001

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=3).status == 200 else 1)"

# The default config lives at /app/configs/gateway.yaml. Override it with
#   -e GATEWAY_CONFIG=/app/configs/gateway.hosted.yaml
# (or mount your own config at that path).
CMD ["python", "-m", "gateway.cli", "serve", "--host", "0.0.0.0", "--port", "8001"]

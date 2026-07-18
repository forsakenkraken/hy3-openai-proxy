# ─── Builder stage ─────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# Install build deps for any compiled packages (none in our tree, but
# keeps the Dockerfile robust if we add lxml / orjson later).
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt


# ─── Runtime stage ─────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# Bring in the user-site packages from the builder.
COPY --from=builder /root/.local /root/.local

# Make sure the user-installed scripts/binaries are on PATH.
ENV PATH=/root/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Copy the proxy source.
COPY hy3_proxy/ ./hy3_proxy/
COPY .env.example ./config.example
COPY README.md ./README.md
COPY requirements.txt ./requirements.txt
COPY pytest.ini ./pytest.ini
COPY tests/ ./tests/

EXPOSE 8787

# Default env values (override at docker run -e ...).
ENV HY3_SPACE_URL=https://tencent-hy3.hf.space \
    HY3_API_NAME=/chat \
    HY3_MODEL_NAME=hy3 \
    PORT=8787 \
    HOST=0.0.0.0 \
    LOG_LEVEL=INFO

# Healthcheck hits our own /v1/health endpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os,sys,urllib.request; \
        urllib.request.urlopen('http://127.0.0.1:%s/v1/health' % os.environ.get('PORT','8787')).read(); \
        sys.exit(0)" || exit 1

CMD ["python", "-m", "hy3_proxy.server"]

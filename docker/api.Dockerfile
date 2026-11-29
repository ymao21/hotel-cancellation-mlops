# FastAPI prediction service. Self-contained image: code + config are copied in, the model
# is pulled from MLflow at startup (models:/hotel_cancel_model@champion).
#   docker compose up -d --build api        http://localhost:8000/docs
FROM python:3.11-slim

# LightGBM and XGBoost need the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app

# Dependencies first, so code edits don't reinstall them.
COPY requirements.txt requirements-api.txt ./
RUN pip install --upgrade pip && pip install -r requirements-api.txt

COPY config/ config/
COPY src/ src/

# Run as a non-root user.
RUN useradd --create-home --uid 1000 app && mkdir -p /app/logs && chown app /app/logs
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]

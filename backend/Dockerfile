# Build with repository root as context:
#   docker build -f backend/Dockerfile -t freshguard-backend .
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend:/app

WORKDIR /app

RUN groupadd --system appgroup \
    && useradd --system --gid appgroup --create-home appuser

# Preserve /app/ml and /app/backend layout so `-r ../ml/requirements.txt` resolves cleanly
COPY ml/requirements.txt /app/ml/requirements.txt
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy only required ML runtime code, v2 model artifacts, Alembic migrations, and FastAPI app
COPY ml/__init__.py /app/ml/__init__.py
COPY ml/vision /app/ml/vision
COPY ml/artifacts/mobilenet_v3_large_v2 /app/ml/artifacts/mobilenet_v3_large_v2
COPY backend/alembic.ini /app/backend/alembic.ini
COPY backend/alembic /app/backend/alembic
COPY backend/app /app/backend/app

RUN chown -R appuser:appgroup /app

WORKDIR /app/backend
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

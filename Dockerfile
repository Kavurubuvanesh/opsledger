FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY scripts ./scripts
COPY evals/dataset.json ./evals/dataset.json

# Ensure /app and /app/app/kb are writable for SQLite opsledger.db and kb_embeddings.npz
# (compatible with both Cloud Run and non-root Hugging Face Spaces containers)
RUN chmod -R a+rwx /app

EXPOSE 8080

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]

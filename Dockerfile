FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/app/.cache/huggingface \
    CHROMA_DB_PATH=/data/chroma_db \
    ANONYMIZED_TELEMETRY=False

# Run as a normal user, not root. /data holds the vector database.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app /data /home/app/.cache/huggingface \
    && chown -R app:app /app /data /home/app

WORKDIR /app

# CPU-only PyTorch keeps the image much smaller than the default build.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=app:app app ./app
COPY --chown=app:app .streamlit ./.streamlit

USER app
EXPOSE 8000 8501

# The API by default; docker-compose.yml starts the Streamlit app from this same image.
CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]

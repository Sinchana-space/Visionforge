FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=7860 \
    TORCH_HOME=/app/.cache/torch

# Non-root user (required by Hugging Face Spaces, good practice elsewhere)
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
# CPU-only PyTorch keeps the image ~1 GB instead of ~5 GB
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
RUN mkdir -p data models .cache && chown -R user /app
USER user

EXPOSE 7860
WORKDIR /app/backend
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]

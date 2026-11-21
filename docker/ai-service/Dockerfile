FROM python:3.11-slim

WORKDIR /app

# Step 1: Explicitly install the tiny, CPU-only PyTorch first
RUN pip install --no-cache-dir torch \
    --index-url https://download.pytorch.org/whl/cpu

# Step 2: Install everything else. It will see PyTorch is already there and
# skip the NVIDIA bloat
RUN pip install --no-cache-dir fastapi uvicorn pydantic \
    sentence-transformers "transformers<5.0.0" einops

COPY app.py .

EXPOSE 8002

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8002"]

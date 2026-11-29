# Single-container Dockerfile for ImmuCore (API + Static Frontend)
FROM python:3.10-slim

WORKDIR /app

# Install Python dependencies first to reuse Docker layer cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY model/ ./model/
COPY api/ ./api/
COPY web/ ./web/

# Train and export model artifacts inside the container image
RUN python model/src/train_model.py

# Expose port 8000 (Render/Railway/Fly.io may pass $PORT)
EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

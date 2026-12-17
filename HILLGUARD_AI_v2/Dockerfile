# Multi-stage Dockerfile for HILLGUARD-AI v2
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY . .

# Generate demonstration dataset and train ensemble on image build
RUN python -m src.generate_data && python -m src.train

# Expose ports: 8501 for Streamlit UI, 8000 for FastAPI
EXPOSE 8501 8000

# Default entrypoint runs Streamlit dashboard
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]

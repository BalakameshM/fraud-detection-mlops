import os
from pathlib import Path

# 1. Define the Dockerfile content (using Python 3.11 as discussed)
dockerfile_content = """
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    build-essential \\
    curl \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the source code
COPY . .
"""

# 2. Define docker-compose.yml content
compose_content = """
services:
  api:
    build: 
      context: .
      dockerfile: Dockerfile
    container_name: fraud-api
    command: uvicorn src.api.main:app --host 0.0.0.0 --port 8000
    ports:
      - "8000:8000"
    volumes:
      - ./artifacts:/app/artifacts
      - ./data:/app/data
    environment:
      - CONFIG_PATH=src/config/config.yaml

  dashboard:
    build: 
      context: .
      dockerfile: Dockerfile
    container_name: fraud-dashboard
    command: streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0
    ports:
      - "8501:8501"
    volumes:
      - ./artifacts:/app/artifacts
      - ./data:/app/data
    environment:
      - API_URL=http://api:8000
    depends_on:
      - api
"""

# 3. Write files to the PROJECT ROOT
def create_files():
    root = Path(".")
    
    # Save Dockerfile
    (root / "Dockerfile").write_text(dockerfile_content.strip())
    print(" Created Dockerfile in root")
    
    # Save docker-compose.yml
    (root / "docker-compose.yml").write_text(compose_content.strip())
    print(" Created docker-compose.yml in root")

if __name__ == "__main__":
    create_files()
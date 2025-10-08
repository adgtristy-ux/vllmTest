# Multi-stage Dockerfile for vLLM with Flask Web Interface
FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime AS base

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_VISIBLE_DEVICES=0

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create working directory
WORKDIR /app

# Install Python dependencies first (for better caching)
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Note: PyTorch with CUDA 12.8 is already included in the base image

# Install vLLM
RUN pip3 install --no-cache-dir vllm==0.8.1

# Set Flash Attention version for Blackwell architecture
ENV VLLM_FLASH_ATTN_VERSION=2

# Copy application files
COPY app.py .
COPY templates/ ./templates/
COPY start.sh .

# Make start script executable
RUN chmod +x start.sh

# Expose ports
EXPOSE 5000 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:5000/health || exit 1

# Default command
CMD ["./start.sh"]

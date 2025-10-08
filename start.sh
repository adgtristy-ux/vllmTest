#!/bin/bash

# start.sh - Script to launch vLLM server and Flask web interface

set -e

# Default environment variables
VLLM_PORT=${VLLM_PORT:-8000}
FLASK_PORT=${FLASK_PORT:-5000}
MODEL_NAME=${MODEL_NAME:-"meta-llama/Llama-3-8B-Instruct"}
DEVICE=${DEVICE:-"cuda"}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.9}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096}
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-1}

echo "========================================="
echo "🚀 Starting vLLM + Flask Application"
echo "========================================="
echo "Model: $MODEL_NAME"
echo "Device: $DEVICE"
echo "vLLM Port: $VLLM_PORT"
echo "Flask Port: $FLASK_PORT"
echo "GPU Memory Utilization: $GPU_MEMORY_UTILIZATION"
echo "Max Model Length: $MAX_MODEL_LEN"
echo "Tensor Parallel Size: $TENSOR_PARALLEL_SIZE"
echo "========================================="

# Function to cleanup processes on exit
cleanup() {
    echo "🛑 Shutting down services..."
    if [ ! -z "$VLLM_PID" ]; then
        kill $VLLM_PID 2>/dev/null || true
    fi
    if [ ! -z "$FLASK_PID" ]; then
        kill $FLASK_PID 2>/dev/null || true
    fi
    exit 0
}

# Set up signal handlers
trap cleanup SIGTERM SIGINT

# Check if CUDA is available
if command -v nvidia-smi &> /dev/null; then
    echo "✅ NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits
    echo ""
else
    echo "⚠️  No NVIDIA GPU detected. Consider using CPU mode."
    DEVICE="cpu"
fi

# Start vLLM server in background
echo "🔧 Starting vLLM server..."

if [ "$DEVICE" = "cpu" ]; then
    # CPU mode
    python3 -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_NAME" \
        --host 0.0.0.0 \
        --port $VLLM_PORT \
        --device cpu \
        --dtype bfloat16 \
        --max-model-len $MAX_MODEL_LEN \
        --trust-remote-code \
        --disable-log-requests \
        &
else
    # GPU mode with RTX 5080 optimizations
    export VLLM_FLASH_ATTN_VERSION=2  # Use Flash Attention 2 for Blackwell
    python3 -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_NAME" \
        --host 0.0.0.0 \
        --port $VLLM_PORT \
        --gpu-memory-utilization $GPU_MEMORY_UTILIZATION \
        --max-model-len $MAX_MODEL_LEN \
        --tensor-parallel-size $TENSOR_PARALLEL_SIZE \
        --trust-remote-code \
        --disable-log-requests \
        --enforce-eager \
        &
fi

VLLM_PID=$!
echo "📡 vLLM server started with PID: $VLLM_PID"

# Wait for vLLM server to be ready
echo "⏳ Waiting for vLLM server to be ready..."
VLLM_URL="http://localhost:$VLLM_PORT"
VLLM_HEALTH_URL="$VLLM_URL/health"

for i in {1..30}; do
    if curl -s "$VLLM_HEALTH_URL" > /dev/null 2>&1; then
        echo "✅ vLLM server is ready!"
        break
    fi
    if [ $i -eq 30 ]; then
        echo "❌ vLLM server failed to start within 5 minutes"
        cleanup
        exit 1
    fi
    echo "   Attempt $i/30 - waiting 10 seconds..."
    sleep 10
done

# Set environment variables for Flask
export VLLM_BASE_URL="http://localhost:$VLLM_PORT/v1"
export MODEL_NAME="$MODEL_NAME"

# Start Flask application
echo "🌐 Starting Flask web interface..."

if command -v gunicorn &> /dev/null; then
    # Production mode with Gunicorn
    gunicorn --bind 0.0.0.0:$FLASK_PORT \
             --workers 2 \
             --timeout 120 \
             --access-logfile - \
             --error-logfile - \
             app:app &
else
    # Development mode with built-in server
    python3 app.py &
fi

FLASK_PID=$!
echo "📱 Flask application started with PID: $FLASK_PID"

# Wait for Flask to be ready
echo "⏳ Waiting for Flask application to be ready..."
for i in {1..10}; do
    if curl -s "http://localhost:$FLASK_PORT/health" > /dev/null 2>&1; then
        echo "✅ Flask application is ready!"
        break
    fi
    if [ $i -eq 10 ]; then
        echo "❌ Flask application failed to start"
        cleanup
        exit 1
    fi
    sleep 2
done

echo ""
echo "========================================="
echo "🎉 Application started successfully!"
echo "========================================="
echo "📱 Web Interface: http://localhost:$FLASK_PORT"
echo "📡 vLLM API: http://localhost:$VLLM_PORT"
echo "🔍 Health Check: http://localhost:$FLASK_PORT/health"
echo "========================================="
echo ""
echo "🔍 Monitoring logs. Press Ctrl+C to stop all services."

# Keep script running and monitor processes
while true; do
    # Check if vLLM process is still running
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "❌ vLLM server process died unexpectedly"
        cleanup
        exit 1
    fi
    
    # Check if Flask process is still running
    if ! kill -0 $FLASK_PID 2>/dev/null; then
        echo "❌ Flask application process died unexpectedly"
        cleanup
        exit 1
    fi
    
    sleep 5
done
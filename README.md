# vLLM Flask Web Interface

A complete Docker-based deployment solution for running vLLM (Virtual Large Language Model) with a modern web interface built using Flask and HTML/CSS/JavaScript.

## 🚀 Quick Start

### Prerequisites

- **Docker & Docker Compose**
- **NVIDIA GPU** with CUDA 12.8+ (for RTX 5080)
- **NVIDIA Container Toolkit** 
- **32GB RAM** (recommended)
- **50GB+ free disk space** for models

### RTX 5080 Specific Requirements

- CUDA 12.8 or higher
- PyTorch 2.6+ with CUDA 12.8 support  
- Flash Attention 2 (automatically configured)

## 📁 Project Structure

```
vllm-flask-app/
├── Dockerfile              # Multi-stage Docker build
├── docker-compose.yml      # Docker Compose configuration
├── requirements.txt        # Python dependencies
├── app.py                  # Flask web application
├── start.sh               # Startup script
├── templates/
│   └── index.html         # Web interface template
└── README.md              # This file
```

## 🔧 Installation & Deployment

### Option 1: Docker Compose (Recommended)

1. **Clone or download all files to a directory**:
```bash
mkdir vllm-flask-app && cd vllm-flask-app
# Copy all provided files here
```

2. **Build and start the services**:
```bash
# Basic deployment
docker-compose up --build

# Run in background
docker-compose up -d --build

# With custom model
MODEL_NAME=microsoft/DialoGPT-large docker-compose up --build
```

3. **Access the application**:
- **Web Interface**: http://localhost:5000
- **vLLM API**: http://localhost:8000
- **Health Check**: http://localhost:5000/health

### Option 2: Direct Docker Build

```bash
# Build the image
docker build -t vllm-flask-app .

# Run the container
docker run -d \
  --name vllm-app \
  --gpus all \
  -p 5000:5000 \
  -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e MODEL_NAME="meta-llama/Llama-3-8B-Instruct" \
  vllm-flask-app
```

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_NAME` | `meta-llama/Llama-3-8B-Instruct` | HuggingFace model name |
| `VLLM_PORT` | `8000` | vLLM API server port |
| `FLASK_PORT` | `5000` | Flask web interface port |
| `GPU_MEMORY_UTILIZATION` | `0.9` | GPU memory usage (0.0-1.0) |
| `MAX_MODEL_LEN` | `4096` | Maximum sequence length |
| `TENSOR_PARALLEL_SIZE` | `1` | Number of GPUs for tensor parallelism |
| `TEMPERATURE` | `0.7` | Default response randomness |
| `MAX_TOKENS` | `512` | Default max response tokens |

### Custom Model Example

```bash
# Use a different model
docker-compose up -e MODEL_NAME="microsoft/DialoGPT-large"

# For CPU-only deployment
docker-compose up -e DEVICE="cpu"
```

## 🖥️ Web Interface Features

- **Modern responsive design** that works on desktop and mobile
- **Real-time chat interface** with typing indicators  
- **Adjustable parameters** (temperature, max tokens)
- **Server status monitoring** with health indicators
- **Clear chat history** functionality
- **Error handling** with user-friendly messages

## 📊 API Endpoints

### Flask Application (Port 5000)

- `GET /` - Web interface
- `GET /health` - Health check and status
- `POST /api/chat` - Chat completion
- `POST /api/stream` - Streaming chat completion  
- `GET /api/models` - Available models
- `GET /api/config` - Current configuration
- `POST /api/config` - Update configuration

### vLLM Server (Port 8000)

- `POST /v1/completions` - OpenAI-compatible completions
- `POST /v1/chat/completions` - OpenAI-compatible chat
- `GET /v1/models` - Available models
- `GET /health` - vLLM health status

## 🔧 Troubleshooting

### Common Issues

**1. CUDA Version Mismatch (RTX 5080)**
```bash
# Check CUDA version
nvidia-smi

# Build with specific CUDA version
docker build --build-arg CUDA_VERSION=12.8 .
```

**2. Out of Memory Errors**
```bash
# Reduce GPU memory utilization
docker-compose up -e GPU_MEMORY_UTILIZATION=0.7

# Use smaller model
docker-compose up -e MODEL_NAME="microsoft/DialoGPT-small"
```

**3. Model Download Issues**
```bash
# Pre-download models
docker run --rm -v ~/.cache/huggingface:/cache \
  huggingface/transformers-pytorch-gpu \
  python -c "from transformers import AutoModel; AutoModel.from_pretrained('meta-llama/Llama-3-8B-Instruct', cache_dir='/cache')"
```

**4. Flash Attention Issues**
```bash
# Force Flash Attention 2 for RTX 5080
docker-compose up -e VLLM_FLASH_ATTN_VERSION=2
```

### Performance Optimization

**For RTX 5080 (32GB RAM):**
```yaml
environment:
  - MODEL_NAME=meta-llama/Llama-3-70B-Instruct  # Larger model
  - GPU_MEMORY_UTILIZATION=0.95
  - MAX_MODEL_LEN=8192
  - TENSOR_PARALLEL_SIZE=1
```

**For Multiple GPUs:**
```yaml
environment:
  - TENSOR_PARALLEL_SIZE=2  # Use 2 GPUs
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 2  # Request 2 GPUs
```

## 📝 Usage Examples

### Python API Client

```python
import requests
import json

# Chat with the model
response = requests.post('http://localhost:5000/api/chat', 
    json={
        'message': 'Explain quantum computing',
        'temperature': 0.7,
        'max_tokens': 512
    })

result = response.json()
print(result['response'])
```

### cURL Examples

```bash
# Health check
curl http://localhost:5000/health

# Send chat message
curl -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello, world!", "temperature": 0.7}'

# Direct vLLM API
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3-8B-Instruct",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

## 🔐 Production Deployment

### Using Production Profile
```bash
# Start with Nginx reverse proxy
docker-compose --profile production up -d

# Access via Nginx (port 80)
curl http://localhost/health
```

### Security Considerations

1. **Enable authentication** in production
2. **Use HTTPS** with SSL certificates  
3. **Configure rate limiting**
4. **Set up monitoring** and logging
5. **Regular security updates**

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

## 📄 License

This project is open source. Please check individual component licenses.

## 🔗 References

- [vLLM Documentation](https://docs.vllm.ai/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [Docker Documentation](https://docs.docker.com/)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/)

---

**Built for RTX 5080 with vLLM + Flask + Docker** 🚀
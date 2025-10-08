#!/usr/bin/env python3
"""
Flask Web Interface for vLLM
A web-based chat interface for interacting with vLLM-served language models
"""

import os
import json
import time
import threading
from flask import Flask, request, jsonify, render_template, Response, stream_template
from flask_cors import CORS
from openai import OpenAI
import requests
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Configuration
VLLM_BASE_URL = os.getenv('VLLM_BASE_URL', 'http://localhost:8000/v1')
MODEL_NAME = os.getenv('MODEL_NAME', 'meta-llama/Llama-3-8B-Instruct')
MAX_TOKENS = int(os.getenv('MAX_TOKENS', '512'))
TEMPERATURE = float(os.getenv('TEMPERATURE', '0.7'))

# Global variables
vllm_client = None
model_status = "Starting..."

def initialize_vllm_client():
    """Initialize OpenAI client configured for vLLM"""
    global vllm_client, model_status
    try:
        vllm_client = OpenAI(
            api_key="EMPTY",  # vLLM doesn't require API key
            base_url=VLLM_BASE_URL
        )
        model_status = "Ready"
        print(f"vLLM client initialized with base URL: {VLLM_BASE_URL}")
    except Exception as e:
        model_status = f"Error: {str(e)}"
        print(f"Failed to initialize vLLM client: {e}")

def check_vllm_health():
    """Check if vLLM server is responsive"""
    try:
        response = requests.get(f"{VLLM_BASE_URL.replace('/v1', '')}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

@app.route('/')
def index():
    """Serve the main chat interface"""
    return render_template('index.html', 
                         model_name=MODEL_NAME,
                         status=model_status)

@app.route('/health')
def health():
    """Health check endpoint"""
    vllm_healthy = check_vllm_health()
    return jsonify({
        "status": "healthy" if vllm_healthy else "unhealthy",
        "vllm_status": model_status,
        "vllm_url": VLLM_BASE_URL,
        "model_name": MODEL_NAME,
        "timestamp": datetime.now().isoformat()
    })

@app.route('/api/models')
def get_models():
    """Get available models from vLLM"""
    try:
        if vllm_client:
            models = vllm_client.models.list()
            return jsonify([model.id for model in models.data])
        return jsonify([MODEL_NAME])
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat completion requests"""
    global vllm_client
    
    if not vllm_client:
        return jsonify({"error": "vLLM client not initialized"}), 503
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
        
        message = data.get('message', '').strip()
        if not message:
            return jsonify({"error": "Empty message"}), 400
        
        # Extract optional parameters
        temperature = data.get('temperature', TEMPERATURE)
        max_tokens = data.get('max_tokens', MAX_TOKENS)
        system_prompt = data.get('system_prompt', 'You are a helpful AI assistant.')
        
        # Prepare messages for chat completion
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message}
        ]
        
        # Call vLLM via OpenAI-compatible API
        response = vllm_client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False
        )
        
        # Extract the response
        if response.choices:
            assistant_message = response.choices[0].message.content
            return jsonify({
                "response": assistant_message,
                "model": MODEL_NAME,
                "timestamp": datetime.now().isoformat(),
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                    "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                    "total_tokens": response.usage.total_tokens if response.usage else 0
                }
            })
        else:
            return jsonify({"error": "No response generated"}), 500
            
    except Exception as e:
        print(f"Chat error: {e}")
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500

@app.route('/api/stream', methods=['POST'])
def stream_chat():
    """Handle streaming chat completion requests"""
    global vllm_client
    
    if not vllm_client:
        return jsonify({"error": "vLLM client not initialized"}), 503
    
    def generate():
        try:
            data = request.get_json()
            message = data.get('message', '').strip()
            temperature = data.get('temperature', TEMPERATURE)
            max_tokens = data.get('max_tokens', MAX_TOKENS)
            system_prompt = data.get('system_prompt', 'You are a helpful AI assistant.')
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message}
            ]
            
            # Stream response from vLLM
            response = vllm_client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True
            )
            
            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    yield f"data: {json.dumps({'content': content})}\n\n"
            
            yield f"data: {json.dumps({'done': True})}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
    
    return Response(generate(), mimetype='text/event-stream')

@app.route('/api/config')
def get_config():
    """Get current configuration"""
    return jsonify({
        "model_name": MODEL_NAME,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "vllm_url": VLLM_BASE_URL,
        "status": model_status
    })

@app.route('/api/config', methods=['POST'])
def update_config():
    """Update configuration"""
    global MAX_TOKENS, TEMPERATURE
    
    try:
        data = request.get_json()
        if 'max_tokens' in data:
            MAX_TOKENS = int(data['max_tokens'])
        if 'temperature' in data:
            TEMPERATURE = float(data['temperature'])
        
        return jsonify({
            "message": "Configuration updated",
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    print("Starting Flask application...")
    print(f"Model: {MODEL_NAME}")
    print(f"vLLM URL: {VLLM_BASE_URL}")
    
    # Initialize vLLM client in background
    init_thread = threading.Thread(target=initialize_vllm_client)
    init_thread.start()
    
    # Run Flask app
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
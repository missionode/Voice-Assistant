#!/bin/bash

# Define environment name
VENV_NAME="ai_assistant"

# 1. Setup Virtual Environment
if [ ! -d "$VENV_NAME" ]; then
    echo "Creating virtual environment..."
    python3 -m venv $VENV_NAME
fi

# Activate venv
source $VENV_NAME/bin/activate

# 2. Install Dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# 3. Download Models and Tools
echo "Checking/Downloading models..."
python setup_resources.py

# 4. Run Assistant
echo "Starting Jarvis..."
export GGML_METAL_DISABLE=1
python main.py

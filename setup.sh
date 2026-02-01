#!/bin/bash
# Setup script for RealNVP Normalizing Flow project

echo "Setting up RealNVP Normalizing Flow environment..."

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}' | cut -d. -f1,2)
PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)

echo "Detected Python version: $PYTHON_VERSION"

# TensorFlow supports Python 3.8-3.11
if [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -gt 11 ]; then
    echo "WARNING: Python $PYTHON_VERSION detected."
    echo "TensorFlow may not support Python 3.12+. Recommended: Python 3.8-3.11"
    echo ""
    echo "Options:"
    echo "1. Create a conda environment with Python 3.11:"
    echo "   conda create -n realnvp-flow python=3.11"
    echo "   conda activate realnvp-flow"
    echo "   ./setup.sh"
    echo ""
    echo "2. Try installing tensorflow-cpu (may work on newer Python):"
    echo "   pip install tensorflow-cpu"
    echo ""
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Install dependencies
echo "Installing Python dependencies..."
pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo ""
    echo "ERROR: Installation failed. This is likely due to Python version incompatibility."
    echo "Please use Python 3.8-3.11. Create a conda environment:"
    echo "  conda create -n realnvp-flow python=3.11"
    echo "  conda activate realnvp-flow"
    echo "  ./setup.sh"
    exit 1
fi

# Install Jupyter kernel
echo "Installing Jupyter kernel..."
python -m ipykernel install --user --name realnvp-flow --display-name "Python 3 (RealNVP Flow)"

echo ""
echo "Setup complete!"
echo "You can now run the notebooks in order:"
echo "  1. 01_data_preparation.ipynb"
echo "  2. 02_model_architecture.ipynb"
echo "  3. 03_training.ipynb"
echo "  4. 04_evaluation.ipynb"

#!/bin/bash

# MLOps Project Setup Script
# This script sets up the environment and builds the models

echo "🚀 Setting up MLOps House Price & Job Description API..."

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p models data logs

# Install Python dependencies
echo "📦 Installing Python dependencies..."
pip install --no-cache-dir -r requirements.txt

# Set Python path
echo "🐍 Setting up Python path..."
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"

# Train the house price model
echo "🤖 Training house price model..."
python src/utils/train_model.py

# Check if LSTM model exists
if [ ! -f "models/my_lstm_deep_for_inference.pt" ]; then
    echo "⚠️  LSTM model not found. Please ensure the PyTorch model is available."
    echo "   Expected location: models/my_lstm_deep_for_inference.pt"
fi

# Download NLTK data if needed
echo "📚 Setting up NLTK data..."
python -c "import nltk; nltk.download('punkt', quiet=True)"

echo "✅ Setup completed!"
echo ""
echo "🎯 Next steps:"
echo "   • Start FastAPI: uvicorn src.api.main:app --host 0.0.0.0 --port 8000"
echo "   • Start Streamlit: streamlit run src/apps/streamlit_app.py"
echo "   • Use Docker: docker-compose up"
echo ""
echo "📖 See README.md for detailed instructions."

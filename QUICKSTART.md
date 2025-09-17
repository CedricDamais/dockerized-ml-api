# Quick Start Guide

## 🚀 Get Started in 5 Minutes

### Option 1: Docker (Recommended)
```bash
# Clone and ensure LFS files are downloaded
git clone <your-repo-url>
cd dockerized-ml-api
git lfs pull  # Download large model files

# Start all services
docker-compose up --build

# Access applications:
# - API Documentation: http://localhost:8000/docs
# - Streamlit App: http://localhost:8501
# - API via Nginx: http://localhost/api/
```

### Option 2: Local Development
```bash
# Clone repository and get LFS files
git clone <your-repo-url>
cd dockerized-ml-api
git lfs pull  # Download large model files

# Run setup script
./scripts/setup.sh

# Start FastAPI
export PYTHONPATH=$PYTHONPATH:$(pwd)/src
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# Start Streamlit (in another terminal)
streamlit run src/apps/streamlit_app.py
```

## 🧪 Test the API

### House Price Prediction
```bash
curl -X POST "http://localhost:8000/predict/house_price" \
     -H "Content-Type: application/json" \
     -d '{"size": 100, "nb_rooms": 3, "garden": 1}'
```

### Job Description Generation
```bash
curl -X POST "http://localhost:8000/predict/job_description" \
     -H "Content-Type: application/json" \
     -d '{"job_title": "Data Scientist"}'
```

## 📁 Key Files

- `src/api/main.py` - FastAPI application
- `src/apps/streamlit_app.py` - Streamlit web app
- `src/models/lstm_model.py` - LSTM model for job descriptions
- `src/utils/prediction.py` - Prediction utilities
- `docker/Dockerfile` - API container
- `docker/Dockerfile.streamlit` - Streamlit container
- `docker-compose.yml` - Multi-service deployment

## 🔧 Configuration

- Models are stored in `models/` directory
- Data files are in `data/` directory
- Configuration is in `pyproject.toml`
- Environment variables in Docker Compose files

For detailed documentation, see the full [README.md](README.md).
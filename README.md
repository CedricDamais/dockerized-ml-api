# MLOps House Price & Job Description API

A comprehensive machine learning API project featuring house price prediction and job description generation, built with FastAPI, scikit-learn, and PyTorch.

## 🚀 Features

- **House Price Prediction**: Linear regression model for predicting house prices based on size, number of rooms, and garden presence
- **Job Description Generation**: LSTM-based model for generating job descriptions from job titles
- **REST API**: FastAPI-based REST endpoints for both models
- **Web Interface**: Streamlit web application for house price prediction
- **Containerized**: Docker support for easy deployment
- **Production Ready**: Optimized models with caching and performance improvements

## 📁 Project Structure

```
dockerized-ml-api/
├── src/                          # Source code
│   ├── api/                      # FastAPI application
│   │   ├── __init__.py
│   │   └── main.py              # Main API endpoints
│   ├── apps/                     # Applications
│   │   ├── __init__.py
│   │   └── streamlit_app.py     # Streamlit web interface
│   ├── models/                   # ML model definitions
│   │   ├── __init__.py
│   │   └── lstm_model.py        # LSTM model for job descriptions
│   ├── utils/                    # Utility functions
│   │   ├── __init__.py
│   │   ├── prediction.py        # Prediction utilities
│   │   └── train_model.py       # Model training utilities
│   └── __init__.py
├── data/                         # Data files
│   └── houses.csv               # House price dataset
├── models/                       # Trained model files
│   ├── regression.joblib        # Scikit-learn regression model
│   └── my_lstm_deep_for_inference.pt  # PyTorch LSTM model
├── notebooks/                    # Jupyter notebooks
│   └── quantization_II.ipynb   # Model analysis notebook
├── docker/                       # Docker configurations
│   ├── Dockerfile              # FastAPI Docker image
│   └── Dockerfile.streamlit    # Streamlit Docker image
├── scripts/                      # Utility scripts
│   └── setup.sh                # Setup script
├── requirements.txt             # Python dependencies
└── README.md                   # This file
```

## 🛠️ Installation

### Prerequisites

- Python 3.9+ 
- Git with Git LFS support (for large model files)
- Docker (optional, for containerized deployment)

**Important**: This project uses Git LFS for large model files. Make sure you have Git LFS installed:
```bash
# Install Git LFS (if not already installed)
git lfs install

# Clone with LFS files
git clone <repository-url>
cd dockerized-ml-api
git lfs pull  # Download large model files
```

### Local Development

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd dockerized-ml-api
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the house price model**
   ```bash
   python src/utils/train_model.py
   ```

4. **Set environment variable**
   ```bash
   export PYTHONPATH=$PYTHONPATH:$(pwd)/src
   ```

### Docker Deployment

#### FastAPI Application
```bash
# Build and run FastAPI
docker build -f docker/Dockerfile -t mlops-api .
docker run -p 8000:8000 mlops-api
```

#### Streamlit Application
```bash
# Build and run Streamlit
docker build -f docker/Dockerfile.streamlit -t mlops-streamlit .
docker run -p 8501:8501 mlops-streamlit
```

## 🔗 API Endpoints

### FastAPI Server (Port 8000)

- **GET /** - API information and available endpoints
- **POST /predict/house_price** - Predict house price
- **POST /predict/job_description** - Generate job description
- **GET /health** - Health check

### Example API Usage

#### House Price Prediction
```bash
curl -X POST "http://localhost:8000/predict/house_price" \
     -H "Content-Type: application/json" \
     -d '{
       "size": 100,
       "nb_rooms": 3,
       "garden": 1
     }'
```

Response:
```json
{
  "predicted_price": 250000.0
}
```

#### Job Description Generation
```bash
curl -X POST "http://localhost:8000/predict/job_description" \
     -H "Content-Type: application/json" \
     -d '{
       "job_title": "Data Scientist"
     }'
```

Response:
```json
{
  "description": "A data scientist analyzes complex data to help organizations make informed decisions..."
}
```

## 🌐 Web Interface

Access the Streamlit web interface at `http://localhost:8501` (when running locally) or the appropriate Docker port.

The web interface provides:
- Interactive form for house characteristics input
- Real-time price prediction
- Visual feedback and explanations

## 🧪 Model Details

### House Price Prediction
- **Algorithm**: Linear Regression (scikit-learn)
- **Features**: House size (m²), number of rooms, garden presence
- **Output**: Predicted price in currency units

### Job Description Generation
- **Architecture**: LSTM with Sentence Transformers
- **Input**: Job title string
- **Output**: Generated job description text
- **Features**: Optimized inference with caching, temperature sampling

## 📊 Dataset

The house price dataset (`data/houses.csv`) contains:
- `size`: House size in square meters
- `nb_rooms`: Number of rooms
- `garden`: Binary indicator for garden presence (0/1)
- `price`: House price (target variable)

## 🔧 Development

### Running Tests
```bash
# Add your test commands here
python -m pytest tests/
```

### Code Style
```bash
# Format code
black src/
isort src/

# Lint code
flake8 src/
```

## 📦 Dependencies

Main dependencies:
- `fastapi==0.116.1` - Web framework
- `uvicorn==0.35.0` - ASGI server
- `torch==2.2.0` - PyTorch for LSTM model
- `sentence-transformers==2.7.0` - Sentence embeddings
- `scikit-learn==1.7.1` - Machine learning library
- `pandas==2.3.2` - Data manipulation
- `streamlit` - Web application framework
- `joblib==1.5.2` - Model serialization

See `requirements.txt` for complete list.

### 📁 Large Files

This project includes large model files that may not be available in the GitHub repository:

**LSTM Model**: `models/my_lstm_deep_for_inference.pt` (664MB)
- Required for job description generation
- Due to GitHub file size limits, this file may need to be obtained separately
- See `models/README.md` for instructions on obtaining the model file

**Available without large models**:
- House price prediction (uses smaller scikit-learn model)
- API structure and codebase
- Docker configuration and deployment setup

If contributing large model files, use Git LFS:
```bash
git lfs track "*.pt"
git add .gitattributes
git add your_large_model.pt
git commit -m "Add large model file with LFS"
```

## 🚀 Production Deployment

### Environment Variables
- `PYTHONPATH`: Set to include the `src` directory
- `MODEL_PATH`: Custom path for model files (optional)

### Health Checks
The API includes a health check endpoint at `/health` for monitoring.

### Scaling
- The API is stateless and can be horizontally scaled
- Models are loaded once and cached in memory
- Consider using a model serving framework for production loads

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is developed as part of the EPITA SCIA S9 MLOps course.

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Streamlit     │    │    FastAPI      │    │   ML Models     │
│   Web App       │    │    REST API     │    │                 │
│   (Port 8501)   │    │   (Port 8000)   │    │ • Regression    │
└─────────────────┘    └─────────────────┘    │ • LSTM          │
         │                       │             └─────────────────┘
         │              ┌────────┴────────┐             │
         │              │                 │             │
         └──────────────┼─── HTTP ────────┼─────────────┘
                        │                 │
                   ┌────▼────┐       ┌────▼────┐
                   │  House  │       │   Job   │
                   │  Price  │       │  Desc.  │
                   │ Predict │       │ Generate│
                   └─────────┘       └─────────┘
```

## 📞 Support

For questions or issues, please open an issue in the repository or contact the development team.

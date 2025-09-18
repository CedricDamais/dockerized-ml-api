"""
FastAPI application for ML model inference.

This module provides REST API endpoints for:
- House price prediction using scikit-learn regression
- Job description generation using LSTM model
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Any
import joblib
import os
import sys

# Add src to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.prediction import predict_house_price
from models.lstm_model import generate_job_description


app = FastAPI(
    title="MLOps House Price & Job Description API",
    description="API for house price prediction and job description generation",
    version="1.0.0"
)


# Global model storage
_house_price_model = None


def load_house_price_model(model_path: str = None) -> Any:
    """Load the house price prediction model."""
    global _house_price_model
    
    if _house_price_model is not None:
        return _house_price_model
    
    if model_path is None:
        # Default path
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        model_path = os.path.join(project_root, "models", "regression.joblib")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    _house_price_model = joblib.load(model_path)
    return _house_price_model


# Pydantic models for request/response
class HousePredictionRequest(BaseModel):
    """Request model for house price prediction."""
    size: int = Field(..., ge=0, description="House size in square meters")
    nb_rooms: int = Field(..., ge=0, description="Number of rooms")
    garden: int = Field(..., ge=0, le=1, description="Has garden (0 or 1)")


class HousePredictionResponse(BaseModel):
    """Response model for house price prediction."""
    predicted_price: float = Field(..., description="Predicted house price")


class JobDescriptionRequest(BaseModel):
    """Request model for job description generation."""
    job_title: str = Field(..., min_length=1, description="Job title to generate description for")


class JobDescriptionResponse(BaseModel):
    """Response model for job description generation."""
    description: str = Field(..., description="Generated job description")


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "MLOps House Price & Job Description API",
        "version": "1.0.0",
        "endpoints": {
            "house_price": "/predict/house_price",
            "job_description": "/predict/job_description"
        }
    }


@app.post("/predict/house_price", response_model=HousePredictionResponse)
async def predict_house_price_endpoint(request: HousePredictionRequest):
    """
    Predict house price based on size, number of rooms, and garden.
    
    Returns the predicted price for a house given its characteristics.
    """
    try:
        model = load_house_price_model()
        predicted_price = predict_house_price(
            model, 
            request.size, 
            request.nb_rooms, 
            request.garden
        )
        return HousePredictionResponse(predicted_price=predicted_price)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(exc)}")


@app.post("/predict/job_description", response_model=JobDescriptionResponse)
async def generate_job_description_endpoint(request: JobDescriptionRequest):
    """
    Generate a job description based on the job title using LSTM model.
    
    Returns a generated job description for the given job title.
    Note: This endpoint requires the large LSTM model file to be available.
    """
    try:
        description = generate_job_description(request.job_title)
        
        if description is None:
            raise HTTPException(
                status_code=503, 
                detail="Job description generation not available - LSTM model file not found. "
                       "Please check models/README.md for instructions on obtaining the model file."
            )
        
        return JobDescriptionResponse(description=description)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(exc)}")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "message": "API is running"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
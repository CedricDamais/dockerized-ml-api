"""
Model training utilities for the ML project.
"""

import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib
import os


def build_house_price_model(data_path: str = None, output_path: str = None) -> None:
    """
    Build and save a linear regression model for house price prediction.
    
    Parameters
    ----------
    data_path : str, optional
        Path to the CSV file containing house data. 
        If None, defaults to '../data/houses.csv'
    output_path : str, optional
        Path to save the trained model.
        If None, defaults to '../models/regression.joblib'
    """
    if data_path is None:
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        data_path = os.path.join(project_root, 'data', 'houses.csv')
    
    if output_path is None:
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        output_path = os.path.join(project_root, 'models', 'regression.joblib')
    
    print(f"Loading data from: {data_path}")
    df = pd.read_csv(data_path)
    
    X = df[['size', 'nb_rooms', 'garden']]
    y = df['price']
    
    print("Training linear regression model...")
    model = LinearRegression()
    model.fit(X, y)
    
    print(f"Saving model to: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(model, output_path)
    
    print("Model training completed successfully!")


if __name__ == "__main__":
    build_house_price_model()
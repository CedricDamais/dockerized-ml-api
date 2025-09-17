"""
Streamlit web application for house price prediction.

A user-friendly web interface for predicting house prices using
the trained scikit-learn regression model.
"""

import streamlit as st
import joblib
import os
import sys

# Add src to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.prediction import predict_house_price


@st.cache_data
def load_model(model_path: str = None):
    """Load the house price prediction model with caching."""
    if model_path is None:
        # Default path
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        model_path = os.path.join(project_root, "models", "regression.joblib")
    
    if not os.path.exists(model_path):
        st.error(f"Model file not found: {model_path}")
        return None
    
    return joblib.load(model_path)


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="House Price Predictor",
        page_icon="🏠",
        layout="centered"
    )
    
    st.title("🏠 House Price Predictor")
    st.markdown("*Predict house prices based on size, rooms, and garden*")
    
    # Load model
    model = load_model()
    if model is None:
        st.error("Failed to load the prediction model. Please check the model file.")
        return
    
    # Create input form
    st.subheader("House Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        size = st.number_input(
            "Size (square meters)", 
            min_value=0, 
            value=50,
            help="Enter the house size in square meters"
        )
        nb_rooms = st.number_input(
            "Number of rooms", 
            min_value=0, 
            value=2,
            help="Enter the total number of rooms"
        )
    
    with col2:
        garden = st.selectbox(
            "Garden", 
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
            help="Select whether the house has a garden"
        )
        
        # Display current inputs
        st.info(f"**Current Selection:**\n- Size: {size} m²\n- Rooms: {nb_rooms}\n- Garden: {'Yes' if garden else 'No'}")
    
    # Prediction button
    if st.button("🔮 Predict House Price", type="primary"):
        try:
            with st.spinner("Calculating prediction..."):
                prediction = predict_house_price(model, int(size), int(nb_rooms), int(garden))
            
            # Display result
            st.success("Prediction completed!")
            st.metric(
                label="Predicted House Price", 
                value=f"${prediction:,.2f}",
                help="This is the estimated price based on the provided house characteristics"
            )
            
            # Additional information
            st.subheader("About the Prediction")
            st.write("""
            This prediction is based on a linear regression model trained on house data.
            The model considers three main factors:
            - **House size** (square meters)
            - **Number of rooms**
            - **Presence of a garden**
            
            *Note: Predictions are estimates and actual prices may vary based on location, 
            market conditions, and other factors not included in this model.*
            """)
            
        except Exception as e:
            st.error(f"Prediction failed: {str(e)}")
    
    # Footer
    st.markdown("---")
    st.markdown("*Built with Streamlit and scikit-learn • MLOps Project*")


if __name__ == "__main__":
    main()
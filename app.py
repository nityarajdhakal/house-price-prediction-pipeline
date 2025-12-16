"""
Streamlit Web Application for House Price Prediction (King County Data)
"""

import streamlit as st
import pandas as pd
import joblib
import numpy as np
from datetime import datetime

# Page configuration
st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")

# Custom CSS
st.markdown("""
    <style>
    .main-header {font-size: 2.5rem; color: #1f77b4; text-align: center; margin-bottom: 1rem;}
    .prediction-box {background-color: #f0f2f6; padding: 2rem; border-radius: 10px; border: 2px solid #1f77b4;}
    </style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header"> House Price </h1>', unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_models():
    try:
        model = joblib.load('best_house_price_model.pkl')
        scaler = joblib.load('feature_scaler.pkl')
        encoders = joblib.load('label_encoders.pkl')
        return model, scaler, encoders
    except FileNotFoundError:
        return None, None, None

model, scaler, encoders = load_models()

if model is None:
    st.error(" Model files not found. Please run the notebook to generate .pkl files.")
    st.stop()

# Sidebar Inputs
st.sidebar.header(" Property Details")

col1, col2 = st.columns(2)

with col1:
    area = st.number_input("Living Area (SqFt)", 300, 10000, 2000, step=50)
    bedrooms = st.slider("Bedrooms", 1, 10, 3)
    bathrooms = st.slider("Bathrooms", 0.0, 8.0, 2.0, step=0.25)
    floors = st.slider("Floors", 1.0, 3.5, 1.0, step=0.5)
    year_built = st.number_input("Year Built", 1900, 2024, 1990)

with col2:
    location = st.selectbox("Location Category", ['Downtown', 'Urban', 'Suburban', 'Rural'])
    condition = st.selectbox("Condition", ['Excellent', 'Good', 'Fair', 'Poor'])
    
    # NEW FEATURES
    st.markdown("---")
    st.markdown("###  Luxury Features")
    grade = st.slider("Construction Grade (1-13)", 1, 13, 7, help="1-3: Low, 7: Average, 11-13: Mansion")
    waterfront_input = st.selectbox("Waterfront View", ["No", "Yes"])
    waterfront = 1 if waterfront_input == "Yes" else 0

# Prediction Logic
if st.button(" Predict Price", type="primary", use_container_width=True):
    try:
        # 1. Feature Engineering
        current_year = datetime.now().year
        house_age = current_year - year_built
        total_rooms = bedrooms + bathrooms
        room_density = total_rooms / area
        bed_bath_ratio = bedrooms / (bathrooms + 1)
        area_per_floor = area / floors if floors > 0 else area
        is_new = 1 if house_age <= 10 else 0
        is_old = 1 if house_age > 50 else 0
        is_luxury = 1 if area > 3000 else 0
        
        # 2. Create DataFrame
        input_data = pd.DataFrame({
            'Area': [area],
            'Bedrooms': [bedrooms],
            'Bathrooms': [bathrooms],
            'Floors': [floors],
            'YearBuilt': [year_built],
            'Location': [location],
            'Condition': [condition],
            'Grade': [grade],           # NEW
            'Waterfront': [waterfront], # NEW
            # Derived
            'House_Age': [house_age],
            'Total_Rooms': [total_rooms],
            'Room_Density': [room_density],
            'Bedroom_Bathroom_Ratio': [bed_bath_ratio],
            'Area_per_Floor': [area_per_floor],
            'Is_New_House': [is_new],
            'Is_Old_House': [is_old],
            'Is_Luxury_Size': [is_luxury]
        })

        # 3. Encoding
        for col in ['Location', 'Condition']:
            if col in encoders:
                input_data[col] = encoders[col].transform(input_data[col])

        # 4. Scaling (Strict Order Matching)
        feature_order = ['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'YearBuilt', 
                         'Location', 'Condition', 'Grade', 'Waterfront',
                         'House_Age', 'Total_Rooms', 'Room_Density', 
                         'Bedroom_Bathroom_Ratio', 'Area_per_Floor', 
                         'Is_New_House', 'Is_Old_House', 'Is_Luxury_Size']
        
        input_data = input_data[feature_order]
        input_scaled = scaler.transform(input_data)

        # 5. Predict
        prediction = model.predict(input_scaled)[0]
        
        # Display
        st.markdown("---")
        st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
        st.markdown(f"###  Valuation: ${prediction:,.2f}")
        
        # Confidence
        lower = prediction * 0.85
        upper = prediction * 1.15
        st.caption(f"Estimated Range: ${lower:,.0f} - ${upper:,.0f}")
        st.markdown('</div>', unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Error: {str(e)}")

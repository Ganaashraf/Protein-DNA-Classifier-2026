import streamlit as st
import pandas as pd
import joblib

# Load models
model = joblib.load('macromolecule_model.pkl')
le = joblib.load('label_encoder.pkl')
features = joblib.load('selected_columns.pkl')

st.title("Macromolecule Classifier (Protein vs DNA)")
st.write("Enter physical properties to classify the macromolecule.")

# Inputs
length = st.number_input("Sequence Length", min_value=1.0, value=250.0)
weight = st.number_input("Molecular Weight", min_value=1.0, value=30000.0)
temp = st.number_input("Temp (K)", min_value=1.0, value=293.0)
matthews = st.number_input("Matthews Coefficient", min_value=1.0, value=2.5)

# Calculate engineered feature
mw_per_residue = weight / length

if st.button("Predict Type"):
    # Build a dictionary of ALL possible features
    input_dict = {
        'Temp (K)': temp,
        'Polymer Entity Sequence Length': length,
        'Molecular Weight (Entity)': weight,
        'Matthews Coefficient': matthews,
        'MW_per_Residue': mw_per_residue
    }
    
    # Filter only the columns the model expects
    input_data = pd.DataFrame([input_dict])[features]
    
    # Predict
    pred_encoded = model.predict(input_data)
    pred_label = le.inverse_transform(pred_encoded)
    
    st.success(f"Predicted Entity Type: {pred_label[0]}")
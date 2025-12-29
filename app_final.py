import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import os

# --- CONFIGURATION ---
MODEL_PATH = r"C:\dataset\best_clinical_only_model.pth"

# The exact columns your model was trained on (Copied from your log)
MODEL_COLUMNS = [
    'Gender', 'Smoking', 'Alcohol', 'Diabetes', 'Hypertension',
    'FOV_full jaw', 'FOV_lower jaw', 'FOV_lower jaw only', 'FOV_narrowFOV',
    'FOV_partial jaw – right side', 'FOV_partial mandible (posterior)', 'FOV_posterior',
    'FOV_upper jaw', 'FOV_upper jaw only',
    'years_placed_ 1 YEAR ', 'years_placed_ 1.5 YEARS ', 'years_placed_ 10 MONTHS ',
    'years_placed_ 11 MONTHS ', 'years_placed_ 3 MONTHS ', 'years_placed_ 4 MONTHS ',
    'years_placed_ 5 MONTHS ', 'years_placed_ 6 MONTHS ', 'years_placed_ 6 MONTHS ',
    'years_placed_ 7 MONTHS ', 'years_placed_ 8 MONTHS ', 'years_placed_ 9 MONTHS ',
    'years_placed_1 YEAR',
    'bone density Misch_D3'
]


# --- 1. DEFINE MODEL ARCHITECTURE (Must match Clinical-Only Script) ---
class SurvivalNet(nn.Module):
    def __init__(self, input_dim):
        super(SurvivalNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)


# --- 2. STREAMLIT UI ---
st.set_page_config(page_title="Implant Survival AI", layout="centered")

st.title("🦷 Dental Implant Prognosis AI")
st.markdown(f"### Accuracy: **81.5%** (Clinical Factors Model)")
st.write("Enter patient details below to predict implant longevity.")

# --- FORM ---
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Patient History")
        gender = st.selectbox("Gender", ["Male", "Female"])
        diabetes = st.selectbox("Diabetes", ["No", "Yes"])
        smoking = st.selectbox("Smoker", ["No", "Yes"])
        alcohol = st.selectbox("Alcohol Consumption", ["No", "Yes"])
        hypertension = st.selectbox("Hypertension", ["No", "Yes"])

    with col2:
        st.subheader("Implant Details")
        # Map user friendly names to model columns
        fov = st.selectbox("Scan Field of View (FOV)", [
            "Posterior", "Anterior", "Full Jaw", "Lower Jaw", "Upper Jaw", "Narrow"
        ])

        bone_density = st.selectbox("Bone Density (Misch Class)", [
            "D1 (Dense)", "D2 (Porous)", "D3 (Porous/Trabecular)", "D4 (Fine)"
        ])

        time_placed = st.selectbox("Time Since Placement", [
            "3 Months", "6 Months", "9 Months", "1 Year", "1.5 Years"
        ])

    submitted = st.form_submit_button("🚀 Predict Survival Years")

# --- PREDICTION LOGIC ---
if submitted:
    # 1. Initialize input vector with Zeros
    input_data = pd.DataFrame(0, index=[0], columns=MODEL_COLUMNS)

    # 2. Fill Binary Features
    input_data['Gender'] = 1 if gender == "Male" else 0  # Assuming 1=Male in training (check data if unsure)
    input_data['Diabetes'] = 1 if diabetes == "Yes" else 0
    input_data['Smoking'] = 1 if smoking == "Yes" else 0
    input_data['Alcohol'] = 1 if alcohol == "Yes" else 0
    input_data['Hypertension'] = 1 if hypertension == "Yes" else 0

    # 3. Fill One-Hot Features (FOV)
    # We map user selection to the closest column name
    if fov == "Full Jaw":
        input_data['FOV_full jaw'] = 1
    elif fov == "Lower Jaw":
        input_data['FOV_lower jaw'] = 1
    elif fov == "Upper Jaw":
        input_data['FOV_upper jaw'] = 1
    elif fov == "Posterior":
        input_data['FOV_posterior'] = 1
    elif fov == "Narrow":
        input_data['FOV_narrowFOV'] = 1

    # 4. Fill Bone Density
    # In your log, only 'bone density Misch_D3' exists as a column.
    # This implies D1/D2/D4 were the "baseline" (0).
    # So if user selects D3, we set it to 1. Otherwise 0.
    if "D3" in bone_density:
        input_data['bone density Misch_D3'] = 1

    # 5. Fill Years Placed
    # Map selection to specific column
    if time_placed == "3 Months":
        input_data['years_placed_ 3 MONTHS '] = 1
    elif time_placed == "6 Months":
        input_data['years_placed_ 6 MONTHS '] = 1
    elif time_placed == "9 Months":
        input_data['years_placed_ 9 MONTHS '] = 1
    elif time_placed == "1 Year":
        input_data['years_placed_1 YEAR'] = 1
    elif time_placed == "1.5 Years":
        input_data['years_placed_ 1.5 YEARS '] = 1

    # 6. Load Model & Predict
    device = torch.device("cpu")  # Clinical model is tiny, CPU is fine

    try:
        model = SurvivalNet(input_dim=len(MODEL_COLUMNS))
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()

        # Convert DF to Tensor
        input_tensor = torch.tensor(input_data.values, dtype=torch.float32)

        # Predict
        with torch.no_grad():
            prediction = model(input_tensor).item()

        # Display
        st.success(f"Predicted Survival: **{prediction:.2f} Years**")

        # Interpretation
        if prediction > 10:
            st.balloons()
            st.info(" prognosis: Excellent. Low risk factors identified.")
        elif prediction > 7:
            st.warning("Prognosis: Moderate. Regular maintenance required.")
        else:
            st.error("Prognosis: High Risk. Strict monitoring advised.")

    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
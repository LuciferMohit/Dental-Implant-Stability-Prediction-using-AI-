import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import SimpleITK as sitk
import matplotlib.pyplot as plt
import tempfile
import zipfile
import os
import shutil

# --- CONFIGURATION ---
MODEL_PATH = r"C:\dataset\best_clinical_only_model.pth"

# Exact columns from the training phase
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


# --- 1. MODEL ARCHITECTURE ---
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


# --- 2. DICOM HELPER FUNCTIONS ---
def process_dicom_zip(zip_file):
    """Extracts a ZIP of DICOMs and returns a SimpleITK Image."""
    # Create a temporary directory
    temp_dir = tempfile.mkdtemp()

    try:
        # Extract Zip
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)

        # Find DICOM series
        reader = sitk.ImageSeriesReader()
        # Look recursively for DICOMs
        dicom_names = reader.GetGDCMSeriesFileNames(temp_dir)

        if not dicom_names:
            # Maybe they are in a subfolder?
            for root, dirs, files in os.walk(temp_dir):
                dicom_names = reader.GetGDCMSeriesFileNames(root)
                if dicom_names:
                    break

        if not dicom_names:
            return None, "No DICOM series found in the ZIP."

        reader.SetFileNames(dicom_names)
        image = reader.Execute()
        return image, None

    except Exception as e:
        return None, str(e)
    finally:
        # Cleanup is tricky in Windows if file handles are open,
        # but we try our best.
        try:
            shutil.rmtree(temp_dir)
        except:
            pass


# --- 3. STREAMLIT UI ---
st.set_page_config(page_title="Implant Survival AI", layout="wide")

st.title("🦷 Dental Implant Prognosis AI")
st.markdown("### Clinical + Imaging Dashboard")

# Layout: Left column for Scan, Right for Data
col_img, col_data = st.columns([1, 1])

# --- LEFT COLUMN: DICOM VIEWER ---
with col_img:
    st.header("1. CBCT Scan Viewer")
    uploaded_file = st.file_uploader("Upload DICOM Series (.zip)", type="zip")

    if uploaded_file is not None:
        with st.spinner("Processing DICOM Series..."):
            img_3d, error = process_dicom_zip(uploaded_file)

            if error:
                st.error(f"Error: {error}")
            else:
                st.success("DICOM Loaded Successfully!")

                # Get dimensions
                size = img_3d.GetSize()
                st.caption(f"Volume Size: {size[0]}x{size[1]}x{size[2]}")

                # Convert to numpy for display
                # SimpleITK is (Z, Y, X), we want to show a middle slice Z
                nda = sitk.GetArrayFromImage(img_3d)

                # Slider to scroll through slices
                slice_idx = st.slider("Select Slice (Axial)", 0, nda.shape[0] - 1, nda.shape[0] // 2)

                # Display Slice
                fig, ax = plt.subplots()
                # Use bone windowing (approx 1500 max) for better contrast
                ax.imshow(nda[slice_idx, :, :], cmap='gray', clim=(-1000, 2000))
                ax.axis('off')
                st.pyplot(fig)
    else:
        st.info("Upload a .zip file containing the patient's DICOM folder to visualize the scan.")
        # Placeholder image
        st.image("https://upload.wikimedia.org/wikipedia/commons/4/43/Cbct_dental.jpg", caption="Example View",
                 width=300)

# --- RIGHT COLUMN: CLINICAL INPUTS ---
with col_data:
    st.header("2. Patient & Implant Data")

    with st.form("prediction_form"):
        st.subheader("Patient History")
        col_a, col_b = st.columns(2)
        with col_a:
            gender = st.selectbox("Gender", ["Male", "Female"])
            diabetes = st.selectbox("Diabetes", ["No", "Yes"])
            smoking = st.selectbox("Smoker", ["No", "Yes"])
        with col_b:
            alcohol = st.selectbox("Alcohol Consumption", ["No", "Yes"])
            hypertension = st.selectbox("Hypertension", ["No", "Yes"])

        st.subheader("Implant Details")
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
    # 1. Initialize input vector
    input_data = pd.DataFrame(0, index=[0], columns=MODEL_COLUMNS)

    # 2. Map Features
    input_data['Gender'] = 1 if gender == "Male" else 0
    input_data['Diabetes'] = 1 if diabetes == "Yes" else 0
    input_data['Smoking'] = 1 if smoking == "Yes" else 0
    input_data['Alcohol'] = 1 if alcohol == "Yes" else 0
    input_data['Hypertension'] = 1 if hypertension == "Yes" else 0

    # FOV Mapping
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

    # Bone Density
    if "D3" in bone_density:
        input_data['bone density Misch_D3'] = 1

    # Time Placed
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

    # 3. Load & Predict
    device = torch.device("cpu")
    try:
        model = SurvivalNet(input_dim=len(MODEL_COLUMNS))
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()

        input_tensor = torch.tensor(input_data.values, dtype=torch.float32)

        with torch.no_grad():
            prediction = model(input_tensor).item()

        st.divider()
        st.markdown(f"### 🎯 Predicted Survival: **{prediction:.2f} Years**")

        # Color-coded result
        if prediction > 10:
            st.success("✅ Excellent Prognosis (> 10 Years)")
        elif prediction > 7:
            st.warning("⚠️ Moderate Prognosis (7-10 Years)")
        else:
            st.error("🚨 High Risk (< 7 Years) - Close monitoring required.")

        st.caption(f"Prediction based on Clinical-Only Model (Accuracy: 81.5%)")

    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
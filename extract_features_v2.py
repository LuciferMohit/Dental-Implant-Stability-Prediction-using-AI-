import pandas as pd
import os
import radiomics
from radiomics import featureextractor
import logging
import SimpleITK as sitk
import numpy as np

# --- CONFIGURATION ---
ROI_SUMMARY_FILE = r"C:\dataset\roi_patches\roi_summary_v3.csv"
OUTPUT_FILE = r"C:\dataset\radiomics_features.xlsx"

# Configure logging to reduce noise
radiomics.logger.setLevel(logging.ERROR)


def extract_radiomics():
    if not os.path.exists(ROI_SUMMARY_FILE):
        print(f"Error: Could not find {ROI_SUMMARY_FILE}")
        return

    df = pd.read_csv(ROI_SUMMARY_FILE)
    df = df[df['status'] == 'ok'].copy()

    print(f"Found {len(df)} ROIs to process.")

    extractor = featureextractor.RadiomicsFeatureExtractor()
    # Enable all features (First Order, GLCM, etc.)
    extractor.enableAllFeatures()

    feature_rows = []

    for idx, row in df.iterrows():
        implant_id = row['implant_id']
        image_path = row['roi_path']

        if not os.path.exists(image_path):
            print(f"[{implant_id}] File not found. Skipping.")
            continue

        print(f"Processing {implant_id}...", end=" ")

        try:
            img = sitk.ReadImage(image_path)

            # --- PRE-CHECK: IS THE IMAGE EMPTY? ---
            # Get the raw pixel data
            arr = sitk.GetArrayFromImage(img)

            # Our padding value is -1000.
            # If the maximum value in the image is <= -999, it means the whole image is air/padding.
            if np.max(arr) <= -999:
                print("SKIPPED (Image is empty/out of bounds)")
                continue

            # Create Mask: anything that is NOT padding (-1000) is considered tissue
            mask = sitk.BinaryThreshold(img, lowerThreshold=-999, upperThreshold=10000, insideValue=1, outsideValue=0)

            # Check if mask has any pixels
            mask_arr = sitk.GetArrayFromImage(mask)
            if np.sum(mask_arr) == 0:
                print("SKIPPED (Mask is empty)")
                continue

            # --- EXTRACTION ---
            result = extractor.execute(img, mask)

            # Keep only the features
            clean_result = {'implant_id': implant_id}
            for key, val in result.items():
                if key.startswith("original_"):
                    clean_result[key] = float(val)

            feature_rows.append(clean_result)
            print("DONE")

        except Exception as e:
            print(f"ERROR: {e}")

    # Save
    if feature_rows:
        print(f"\nExtraction complete. Saving {len(feature_rows)} rows...")
        df_features = pd.DataFrame(feature_rows)

        # Put implant_id first
        cols = ['implant_id'] + [c for c in df_features.columns if c != 'implant_id']
        df_features = df_features[cols]

        df_features.to_excel(OUTPUT_FILE, index=False)
        print(f"Saved to: {OUTPUT_FILE}")
    else:
        print("No features extracted. Something went wrong.")


if __name__ == "__main__":
    extract_radiomics()
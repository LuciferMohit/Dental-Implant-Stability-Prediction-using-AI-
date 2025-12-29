import pandas as pd
import os
import radiomics
from radiomics import featureextractor
import logging

# --- CONFIGURATION ---
ROI_SUMMARY_FILE = r"C:\dataset\roi_patches\roi_summary_v3.csv"
OUTPUT_FILE = r"C:\dataset\radiomics_features.xlsx"

# Configure logging to hide debug messages
radiomics.logger.setLevel(logging.ERROR)


def extract_radiomics():
    # 1. Load the list of ROIs
    if not os.path.exists(ROI_SUMMARY_FILE):
        print(f"Error: Could not find {ROI_SUMMARY_FILE}")
        return

    df = pd.read_csv(ROI_SUMMARY_FILE)

    # Filter only successful extractions
    df = df[df['status'] == 'ok'].copy()

    print(f"Found {len(df)} ROIs to process.")

    # 2. Initialize Extractor
    # We use a default setup but can customize if needed
    extractor = featureextractor.RadiomicsFeatureExtractor()

    # Enable all image types? No, just Original for now is usually enough.
    # Enable all features
    extractor.enableAllFeatures()

    # We don't have a 'mask' file because the whole 30mm cube IS the ROI.
    # So we can't strictly use pyradiomics in "Mask" mode easily without a mask file.
    # TRICK: We will treat the entire image as the ROI.
    # To do this properly, pyradiomics usually expects an Image and a Mask.
    # If we only give an image, it might complain.
    # FIX: We will create a temporary "Full Mask" (all ones) for each image on the fly
    # OR simpler: We rely on the fact that our background is padded with -1000.

    # Let's use a simpler approach:
    # We will generate a mask on the fly that covers the whole volume
    # OR we let pyradiomics handle the image.

    feature_rows = []

    for idx, row in df.iterrows():
        implant_id = row['implant_id']
        image_path = row['roi_path']

        if not os.path.exists(image_path):
            print(f"Skipping {implant_id}: File not found.")
            continue

        print(f"Extracting: {implant_id}...", end='\r')

        try:
            # We need to provide a mask. Since our ROI *is* the cube,
            # we can technically use the image itself as the mask if we threshold it,
            # but better: Create a dummy mask of the same size.

            import SimpleITK as sitk
            import numpy as np

            img = sitk.ReadImage(image_path)

            # Create a mask of all 1s (foreground)
            # The padding is -1000. We can mask OUT the padding if we want.
            # Let's create a mask where pixel > -999 (i.e., actual bone/tissue, not air padding)
            # This is CRITICAL for the "Small FOV" scans we padded.

            mask = sitk.BinaryThreshold(img, lowerThreshold=-999, upperThreshold=10000, insideValue=1, outsideValue=0)

            # Extract features
            # We pass the image and the generated mask
            result = extractor.execute(img, mask)

            # The result is a dictionary. We want to keep the keys starting with 'original_'
            clean_result = {'implant_id': implant_id}
            for key, val in result.items():
                if key.startswith("original_"):
                    clean_result[key] = float(val)  # Convert numpy types to float

            feature_rows.append(clean_result)

        except Exception as e:
            print(f"\nError extracting {implant_id}: {e}")

    # 3. Save Results
    print(f"\nExtraction complete. Saving {len(feature_rows)} rows...")
    df_features = pd.DataFrame(feature_rows)

    # Reorder columns to put ID first
    cols = ['implant_id'] + [c for c in df_features.columns if c != 'implant_id']
    df_features = df_features[cols]

    df_features.to_excel(OUTPUT_FILE, index=False)
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    extract_radiomics()
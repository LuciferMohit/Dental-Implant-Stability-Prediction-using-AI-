import pandas as pd
import SimpleITK as sitk
import os
import numpy as np

# --- CONFIGURATION ---
CLINIC_FILE = r"C:\dataset\clinic_implant_level.xlsx"
DICOM_ROOT = r"C:\dataset\0"
OUTPUT_DIR = r"C:\dataset\roi_patches"
ROI_SIZE_MM = 30  # 30mm cube
TARGET_SPACING = 0.2  # 0.2mm isotropic
# Calculate voxel dimensions: 30mm / 0.2mm = 150 pixels
ROI_DIM = int(ROI_SIZE_MM / TARGET_SPACING)

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)


def extract_roi_robust():
    df = pd.read_excel(CLINIC_FILE)
    results = []

    print(f"Processing {len(df)} implants with ROBUST pipeline...")

    for idx, row in df.iterrows():
        implant_id = row['implant_id']
        scan_id = row['scan_id']

        # 1. Folder Mapping
        folder_num = int(scan_id) - 100
        dicom_dir = os.path.join(DICOM_ROOT, str(folder_num))

        res = {
            'implant_id': implant_id,
            'scan_id': scan_id,
            'status': 'pending',
            'roi_path': ''
        }

        if not os.path.exists(dicom_dir):
            res['status'] = 'dicom_folder_missing'
            results.append(res)
            continue

        try:
            # 2. Load DICOM
            reader = sitk.ImageSeriesReader()
            dicom_names = reader.GetGDCMSeriesFileNames(dicom_dir)
            reader.SetFileNames(dicom_names)
            image = reader.Execute()

            # 3. COORDINATE FIX (RAS -> LPS)
            # We negate X and Y. Z stays same.
            center_x = -1 * row['x_mm']
            center_y = -1 * row['y_mm']
            center_z = row['z_mm']

            # 4. DEFINE ROI GEOMETRY
            # We want a 30mm box centered at (center_x, center_y, center_z)
            # Origin of the ROI image = Center - (Size_mm / 2)
            offset = ROI_SIZE_MM / 2.0
            roi_origin = [center_x - offset, center_y - offset, center_z - offset]

            # 5. RESAMPLE DIRECTLY INTO ROI (The "Uncrashable" Step)
            resampler = sitk.ResampleImageFilter()

            # Set the desired grid (150x150x150 pixels @ 0.2mm spacing)
            resampler.SetSize([ROI_DIM, ROI_DIM, ROI_DIM])
            resampler.SetOutputSpacing([TARGET_SPACING] * 3)
            resampler.SetOutputOrigin(roi_origin)
            resampler.SetOutputDirection([1, 0, 0, 0, 1, 0, 0, 0, 1])  # Identity matrix

            # Fill outside areas with -1000 (Air in Hounsfield units)
            resampler.SetDefaultPixelValue(-1000)

            resampler.SetInterpolator(sitk.sitkLinear)

            # Execute
            roi_image = resampler.Execute(image)

            # 6. Save
            out_name = f"roi_{implant_id}.nii.gz"
            out_path = os.path.join(OUTPUT_DIR, out_name)
            sitk.WriteImage(roi_image, out_path)

            res['status'] = 'ok'
            res['roi_path'] = out_path
            print(f"Success {implant_id}")

        except Exception as e:
            res['status'] = f"error: {str(e)}"
            print(f"Error {implant_id}: {e}")

        results.append(res)

    # Save summary V3
    pd.DataFrame(results).to_csv(os.path.join(OUTPUT_DIR, "roi_summary_v3.csv"), index=False)
    print("Done. Summary V3 saved.")


if __name__ == "__main__":
    extract_roi_robust()
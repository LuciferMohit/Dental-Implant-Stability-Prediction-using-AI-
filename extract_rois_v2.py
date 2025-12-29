import pandas as pd
import SimpleITK as sitk
import os
import numpy as np

# --- CONFIGURATION ---
CLINIC_FILE = r"C:\dataset\clinic_implant_level.xlsx"
DICOM_ROOT = r"C:\dataset\0"  # Folder containing 1, 2, 3...
OUTPUT_DIR = r"C:\dataset\roi_patches"
ROI_SIZE_MM = 30  # 30mm cube
TARGET_SPACING = (0.2, 0.2, 0.2)  # Resample resolution

# --- CREATE OUTPUT DIR ---
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)


def resample_image(image, target_spacing):
    """Resample image to isotropic target spacing."""
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()

    new_size = [
        int(round(osz * osp / tsp))
        for osz, osp, tsp in zip(original_size, original_spacing, target_spacing)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(image.GetPixelIDValue())
    resampler.SetInterpolator(sitk.sitkLinear)

    return resampler.Execute(image)


def extract_roi():
    df = pd.read_excel(CLINIC_FILE)
    results = []

    print(f"Processing {len(df)} implants...")

    for idx, row in df.iterrows():
        implant_id = row['implant_id']
        scan_id = row['scan_id']

        # 1. Folder Mapping
        folder_num = int(scan_id) - 100
        dicom_dir = os.path.join(DICOM_ROOT, str(folder_num))

        # Initialize result row
        res = {
            'implant_id': implant_id,
            'scan_id': scan_id,
            'status': 'pending',
            'roi_path': ''
        }

        # Check if DICOM exists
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
            # We negate X and Y to convert from Slicer RAS to ITK LPS
            # If this doesn't work, we will revert it.
            coord_x = -1 * row['x_mm']
            coord_y = -1 * row['y_mm']
            coord_z = row['z_mm']  # Z usually stays the same

            center_point = (coord_x, coord_y, coord_z)

            # 4. Check Bounds (Physical Point check)
            # Before resampling, check if the point is physically inside the image volume
            is_inside = True
            # SimpleITK doesn't have a direct "IsInside" for physical points easily,
            # so we use TransformPhysicalPointToIndex to check.
            try:
                idx_check = image.TransformPhysicalPointToIndex(center_point)
                # Check if index is within image dimensions
                size = image.GetSize()
                if not (0 <= idx_check[0] < size[0] and
                        0 <= idx_check[1] < size[1] and
                        0 <= idx_check[2] < size[2]):
                    is_inside = False
            except:
                is_inside = False

            if not is_inside:
                # OPTIONAL: If failed, try WITHOUT flipping (Original coords)
                # This handles cases where some files might be different
                center_point_orig = (row['x_mm'], row['y_mm'], row['z_mm'])
                try:
                    idx_check = image.TransformPhysicalPointToIndex(center_point_orig)
                    size = image.GetSize()
                    if (0 <= idx_check[0] < size[0] and
                            0 <= idx_check[1] < size[1] and
                            0 <= idx_check[2] < size[2]):
                        center_point = center_point_orig  # Revert to original
                        is_inside = True
                        print(f"Implant {implant_id}: Used original coords (no flip).")
                except:
                    pass

            if not is_inside:
                res['status'] = 'not_covered:out_of_bounds'
                print(f"Failed {implant_id}: Point {center_point} is outside image.")
                results.append(res)
                continue

            # 5. Resample Image
            resampled_img = resample_image(image, TARGET_SPACING)

            # 6. Extract ROI
            # Convert physical point to index in the RESAMPLED image
            center_index = resampled_img.TransformPhysicalPointToIndex(center_point)

            # Calculate extraction bounds (pixels)
            roi_radius_px = int((ROI_SIZE_MM / 2) / 0.2)  # 15mm / 0.2 = 75 pixels

            roi_start = [c - roi_radius_px for c in center_index]
            roi_size = [roi_radius_px * 2] * 3

            # Perform Crop
            roi = sitk.RegionOfInterest(resampled_img, roi_size, roi_start)

            # 7. Save
            out_name = f"roi_{implant_id}.nii.gz"
            out_path = os.path.join(OUTPUT_DIR, out_name)
            sitk.WriteImage(roi, out_path)

            res['status'] = 'ok'
            res['roi_path'] = out_path
            print(f"Success {implant_id}")

        except Exception as e:
            res['status'] = f"error: {str(e)}"
            print(f"Error {implant_id}: {e}")

        results.append(res)

    # Save summary
    pd.DataFrame(results).to_csv(os.path.join(OUTPUT_DIR, "roi_summary_v2.csv"), index=False)
    print("Done. Summary saved.")


if __name__ == "__main__":
    extract_roi()
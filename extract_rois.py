# extract_rois.py (UPDATED for scan_id -> folder mapping)
# Run in your Latest_ML environment (PyCharm).
# Edit the 3 variables under SETTINGS if needed before running.

import os
from pathlib import Path
import SimpleITK as sitk
import numpy as np
import pandas as pd
from tqdm import tqdm
import math

# ================== SETTINGS - EDIT if needed ==================
CLINIC_IMPLANT_XLSX = r"C:\dataset\clinic_implant_level.xlsx"   # input produced earlier
DICOM_ROOT = r"C:\dataset\0"                                   # root containing per-scan folders: DICOM_ROOT\<folder_name>\
OUT_PATCH_DIR = r"C:\dataset\roi_patches"                      # where roi_*.nii.gz will be saved
OUT_SUMMARY = r"C:\dataset\roi_summary.csv"
# ROI physical size (mm) - change if you prefer 20 or 40 mm
ROI_SIZE_MM = 30.0
# Resample spacing (mm) - set to common spacing (0.2 recommended)
TARGET_SPACING_MM = 0.2
# interpolation for image resampling
INTERPOLATOR = sitk.sitkLinear
# If your scan_id numbers are offset differently (e.g., 1000->1 mapping), change OFFSET accordingly
SCAN_ID_TO_FOLDER_OFFSET = 100
# ===============================================================

os.makedirs(OUT_PATCH_DIR, exist_ok=True)

def load_dicom_series(series_folder: str):
    reader = sitk.ImageSeriesReader()
    try:
        ids = reader.GetGDCMSeriesIDs(series_folder)
    except Exception as e:
        raise RuntimeError(f"SimpleITK GDCM error reading folder: {e}")
    if not ids:
        raise FileNotFoundError(f"No DICOM series found in folder: {series_folder}")
    # pick the first series
    file_names = reader.GetGDCMSeriesFileNames(series_folder, ids[0])
    reader.SetFileNames(file_names)
    img = reader.Execute()
    return img

def resample_to_isotropic(img: sitk.Image, new_spacing_mm: float, interpolator=INTERPOLATOR):
    orig_spacing = img.GetSpacing()
    orig_size = img.GetSize()
    new_spacing = (new_spacing_mm, new_spacing_mm, new_spacing_mm)
    new_size = [
        int(round(orig_size[i] * (orig_spacing[i] / new_spacing[i]))) for i in range(3)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetInterpolator(interpolator)
    resampled = resampler.Execute(img)
    return resampled

def world_to_index(img: sitk.Image, x_mm, y_mm, z_mm):
    # SimpleITK TransformPhysicalPointToIndex expects a tuple in the image's physical coordinate system.
    return img.TransformPhysicalPointToIndex((float(x_mm), float(y_mm), float(z_mm)))

def crop_patch_by_world_center(img: sitk.Image, center_world_mm, half_size_mm):
    # Returns (patch_img, covered_flag, reason)
    spacing = img.GetSpacing()
    size = img.GetSize()
    try:
        center_idx = img.TransformPhysicalPointToIndex(center_world_mm)
    except Exception as e:
        return None, False, f"world_to_index_failed:{e}"
    # compute half voxels per axis using current spacing (use ceil to be safe)
    half_vox = [int(math.ceil(half_size_mm / spacing[i])) for i in range(3)]  # [x,y,z] in voxels
    # SimpleITK indexing: (i,j,k) == (x,y,z)
    start = [center_idx[i] - half_vox[i] for i in range(3)]
    end = [center_idx[i] + half_vox[i] for i in range(3)]
    # check coverage
    for i in range(3):
        if start[i] < 0 or end[i] >= size[i]:
            return None, False, "out_of_bounds"
    # RegionOfInterest expects size and index in (x,y,z)
    extractor = sitk.RegionOfInterestImageFilter()
    extract_size = [end[i] - start[i] + 1 for i in range(3)]
    extractor.SetSize(extract_size)
    extractor.SetIndex(start)
    patch = extractor.Execute(img)
    return patch, True, "ok"

def save_patch(patch_img: sitk.Image, out_path: str):
    # compressing .nii.gz
    sitk.WriteImage(patch_img, out_path, True)

def scan_id_to_folder(scan_id_str: str):
    """
    Convert scan_id like '101' -> folder name '1' using SCAN_ID_TO_FOLDER_OFFSET.
    Falls back to original scan_id string if conversion fails.
    """
    s = str(scan_id_str).strip()
    try:
        n = int(float(s))  # handle numeric-like strings
        folder_num = n - SCAN_ID_TO_FOLDER_OFFSET
        if folder_num <= 0:
            # fallback to original if mapping gives non-positive
            return s
        return str(folder_num)
    except Exception:
        # fallback: maybe the folder uses the same name as scan_id
        return s

def process_row(row):
    implant_id = str(row['implant_id'])
    scan_id = str(row['scan_id'])
    x, y, z = row.get('x_mm'), row.get('y_mm'), row.get('z_mm')
    if pd.isna(x) or pd.isna(y) or pd.isna(z):
        return {'implant_id': implant_id, 'scan_id': scan_id, 'status': 'no_coords', 'out_file': ''}
    folder_name = scan_id_to_folder(scan_id)
    dicom_folder = os.path.join(DICOM_ROOT, folder_name)
    if not os.path.exists(dicom_folder):
        return {'implant_id': implant_id, 'scan_id': scan_id, 'status': f'dicom_folder_missing:{dicom_folder}', 'out_file': ''}
    try:
        img = load_dicom_series(dicom_folder)
    except Exception as e:
        return {'implant_id': implant_id, 'scan_id': scan_id, 'status': f'dicom_load_error:{e}', 'out_file': ''}
    # resample to target spacing for consistent voxel counts
    try:
        img_rs = resample_to_isotropic(img, TARGET_SPACING_MM)
    except Exception as e:
        return {'implant_id': implant_id, 'scan_id': scan_id, 'status': f'resample_error:{e}', 'out_file': ''}
    half_mm = ROI_SIZE_MM / 2.0
    try:
        patch_img, covered, reason = crop_patch_by_world_center(img_rs, (float(x), float(y), float(z)), half_mm)
    except Exception as e:
        return {'implant_id': implant_id, 'scan_id': scan_id, 'status': f'crop_exception:{e}', 'out_file': ''}
    if not covered:
        return {'implant_id': implant_id, 'scan_id': scan_id, 'status': f'not_covered:{reason}', 'out_file': ''}
    # Save patch
    out_fname = f"roi_{implant_id}.nii.gz"
    out_path = os.path.join(OUT_PATCH_DIR, out_fname)
    try:
        save_patch(patch_img, out_path)
        return {'implant_id': implant_id, 'scan_id': scan_id, 'status': 'ok', 'out_file': out_path}
    except Exception as e:
        return {'implant_id': implant_id, 'scan_id': scan_id, 'status': f'write_error:{e}', 'out_file': ''}

def main():
    df = pd.read_excel(CLINIC_IMPLANT_XLSX, dtype=str)
    required = ['implant_id', 'scan_id', 'x_mm', 'y_mm', 'z_mm']
    for c in required:
        if c not in df.columns:
            print(f"ERROR: required column missing in clinic implant file: {c}")
            return
    results = []
    print("Processing", len(df), "implant rows...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        # convert numeric strings to floats
        try:
            row2 = row.copy()
            row2['x_mm'] = float(row2['x_mm']) if row2['x_mm'] not in (None, '', 'nan', 'NaN') else np.nan
            row2['y_mm'] = float(row2['y_mm']) if row2['y_mm'] not in (None, '', 'nan', 'NaN') else np.nan
            row2['z_mm'] = float(row2['z_mm']) if row2['z_mm'] not in (None, '', 'nan', 'NaN') else np.nan
        except Exception:
            row2 = row
        res = process_row(row2)
        results.append(res)
    # save summary CSV
    summary_df = pd.DataFrame(results)
    summary_df.to_csv(OUT_SUMMARY, index=False)
    print("Wrote ROI summary to:", OUT_SUMMARY)
    # print short stats
    print(summary_df['status'].value_counts())

if __name__ == "__main__":
    main()

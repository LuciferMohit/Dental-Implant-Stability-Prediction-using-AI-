import pandas as pd
import numpy as np
import os

# --- CONFIGURATION ---
CLINIC_FILE = r"C:\dataset\clinic_implant_level.xlsx"
RADIOMICS_FILE = r"C:\dataset\radiomics_features.xlsx"
OUTPUT_FILE = r"C:\dataset\cleaned_data.csv"


def clean_data():
    print("🧹 Starting Data Cleaning Process...")

    # 1. Load Data
    try:
        df_c = pd.read_excel(CLINIC_FILE)
        df_r = pd.read_excel(RADIOMICS_FILE)
    except:
        print("   Warning: Excel not found, trying CSV...")
        df_c = pd.read_csv(CLINIC_FILE.replace('.xlsx', '.csv'))
        df_r = pd.read_csv(RADIOMICS_FILE.replace('.xlsx', '.csv'))

    # 2. Rename Columns (Fix Typos)
    df_c = df_c.rename(columns={'Alchol': 'Alcohol', ' years placed ': 'years_placed'})
    # Strip whitespace from all column names
    df_c.columns = [c.strip() for c in df_c.columns]

    # 3. Standardize IDs
    df_c['implant_id'] = df_c['implant_id'].astype(str).str.strip()
    df_r['implant_id'] = df_r['implant_id'].astype(str).str.strip()

    # 4. Merge
    df = pd.merge(df_c, df_r, on='implant_id', how='inner')
    print(f"   Merged rows: {len(df)}")

    # 5. Clean Specific Columns

    # --- DIABETES FIX ---
    # Issue: Values like "'1" (typo) or "0" or "No"
    if 'Diabetes' in df.columns:
        print("   Fixing Diabetes column...")
        # Convert to string first
        df['Diabetes'] = df['Diabetes'].astype(str).str.strip().str.replace("`", "").str.replace("'", "")
        # Map to 0/1
        dia_map = {'0': 0, '0.0': 0, 'No': 0, 'False': 0,
                   '1': 1, '1.0': 1, 'Yes': 1, 'True': 1}
        df['Diabetes'] = df['Diabetes'].map(dia_map).fillna(0)  # Default to 0 if unknown

    # --- BINARY FLAGS FIX ---
    # Smoking, Alcohol, Hypertension: Fill NaNs with 0
    binary_cols = ['Smoking', 'Alcohol', 'Hypertension']
    for col in binary_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

    # --- TARGET VARIABLE FIX ---
    TARGET = 'survival years predicted'
    if TARGET in df.columns:
        original_len = len(df)
        df = df.dropna(subset=[TARGET])
        if len(df) < original_len:
            print(f"   Dropped {original_len - len(df)} rows missing target '{TARGET}'")

    # 6. Save
    df.to_csv(OUTPUT_FILE, index=False)
    print("-" * 30)
    print(f"✅ CLEANING COMPLETE!")
    print(f"   Saved to: {OUTPUT_FILE}")
    print(f"   Final Shape: {df.shape}")
    print("-" * 30)

    # Validation Check
    if 'Diabetes' in df.columns:
        print(f"   Diabetes Unique Values: {df['Diabetes'].unique()} (Should be [0 1])")


if __name__ == "__main__":
    clean_data()
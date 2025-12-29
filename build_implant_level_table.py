"""
Updated build_implant_level_table.py

- Reads clinic Excel (patient-level)
- Reads .mrk.json/.fcsv files from an implants folder (one file per implant; filenames like 101.mrk.json or 102_1.mrk.json)
- Extracts (x,y,z) coordinates from each file
- Expands the clinic table so each implant gets its own row (implant_id column)
- Merges coordinates into the expanded table
- Writes result to clinic_implant_level.xlsx

EDIT THESE PATHS BEFORE RUNNING:
- CLINIC_XLSX: path to your clinical Excel (e.g. r"C:\dataset\clinic.xlsx")
- IMPLANT_DIR: path to folder with .mrk.json/.fcsv files (e.g. r"C:\dataset\implants_points")
"""

import os
import json
import glob
from pathlib import Path
import pandas as pd

# --------------------- EDIT THESE ---------------------
CLINIC_XLSX = r"C:\dataset\clinic.xlsx"
IMPLANT_DIR = r"C:\dataset\implants_points"
OUT_XLSX = r"C:\dataset\clinic_implant_level.xlsx"
# If your markups used LPS coordinates and you prefer RAS, set this True (LPS->RAS: x'=-x, y'=-y, z'=z)
CONVERT_LPS_TO_RAS = False
# -----------------------------------------------------

def parse_mrk_json(path: Path):
    """Return list of (label, [x,y,z]) from mrk.json file."""
    pts = []
    try:
        with path.open('r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"[ERROR] Failed to load JSON {path.name}: {e}")
        return pts

    # Common new Slicer structure: {"markups": [ { "controlPoints": [...] }, ... ] }
    if isinstance(data, dict):
        entries = data.get("markups", None)
        if entries is None and "markups" in data:
            entries = data["markups"]
        if isinstance(entries, dict):
            entries = [entries]
        if isinstance(entries, list):
            for entry in entries:
                cps = entry.get("controlPoints") or entry.get("controlPointsList") or entry.get("points") or []
                for cp in cps:
                    pos = cp.get("position") or cp.get("positionWorld") or cp.get("position_ras")
                    label = cp.get("label") or cp.get("id") or ""
                    if pos:
                        try:
                            x = float(pos[0]); y = float(pos[1]); z = float(pos[2])
                            pts.append((label, [x, y, z]))
                        except Exception:
                            pass
    # fallback recursive search
    if not pts:
        def walk(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k.lower().startswith("control") and isinstance(v, list):
                        for cp in v:
                            if isinstance(cp, dict) and "position" in cp:
                                yield (cp.get("label",""), cp["position"])
                    else:
                        yield from walk(v)
            elif isinstance(obj, list):
                for it in obj:
                    yield from walk(it)
        for lab, pos in walk(data):
            try:
                pts.append((lab, [float(pos[0]), float(pos[1]), float(pos[2])]))
            except Exception:
                pass
    return pts

def parse_fcsv(path: Path):
    """Return list of (label, [x,y,z]) from .fcsv file."""
    pts = []
    try:
        with path.open('r', encoding='utf-8') as f:
            for line in f:
                if line.strip().startswith("#"):
                    continue
                parts = [p.strip() for p in line.strip().split(",")]
                if len(parts) >= 4:
                    label = parts[0]
                    try:
                        x = float(parts[1]); y = float(parts[2]); z = float(parts[3])
                        pts.append((label, [x, y, z]))
                    except Exception:
                        continue
    except Exception as e:
        print(f"[ERROR] Failed to read fcsv {path.name}: {e}")
    return pts

def collect_implant_points(implant_dir: Path):
    files = sorted(list(implant_dir.glob("*.mrk.json")) + list(implant_dir.glob("*.fcsv")))
    if not files:
        raise SystemExit(f"No .mrk.json or .fcsv files found in: {implant_dir}")
    rows = []
    for p in files:
        fname = p.name
        stem = p.stem  # e.g., "102_1" or "101"
        pts = []
        if p.suffix.lower() == ".json" and stem.endswith(".mrk"):
            # handle double extension like "101.mrk.json" -> Path.stem returns "101.mrk"
            # get base without ".mrk"
            stem = stem[:-4]  # remove .mrk
        try:
            if p.suffix.lower().endswith("json"):
                pts = parse_mrk_json(p)
            else:
                pts = parse_fcsv(p)
        except Exception as e:
            print(f"[WARN] failed parsing {fname}: {e}")
            pts = []
        if not pts:
            rows.append({"implant_id": stem, "scan_id": stem.split("_")[0], "x_mm": None, "y_mm": None, "z_mm": None, "file": fname, "label": None})
        else:
            for label, pos in pts:
                x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
                if CONVERT_LPS_TO_RAS:
                    x, y = -x, -y
                rows.append({"implant_id": stem, "scan_id": stem.split("_")[0], "x_mm": x, "y_mm": y, "z_mm": z, "file": fname, "label": label})
    impl_df = pd.DataFrame(rows)
    return impl_df

def detect_scan_column(clinic_df: pd.DataFrame):
    """Try to detect a column in clinic_df that contains the scan/patient id matching filenames."""
    candidates = [c for c in clinic_df.columns if c.lower().replace(" ", "") in ("scanid","scan_id","id","patientid","patient_id","studyid","study_id","patientname")]
    if candidates:
        return candidates[0]
    # fallback: try to find a numeric column that looks like the scan ids in implants
    return None

def main():
    clinic_path = Path(CLINIC_XLSX)
    implant_dir = Path(IMPLANT_DIR)
    out_path = Path(OUT_XLSX)

    if not clinic_path.exists():
        raise SystemExit(f"Clinic file not found: {clinic_path}")
    if not implant_dir.exists():
        raise SystemExit(f"Implant folder not found: {implant_dir}")

    print("Collecting implant markup files from:", implant_dir)
    impl_df = collect_implant_points(implant_dir)
    print(f"Found {len(impl_df)} implant point rows from {len(impl_df['file'].unique())} files.")

    clinic = pd.read_excel(clinic_path, dtype=str)
    print("Clinic columns:", list(clinic.columns))

    scan_col = detect_scan_column(clinic)
    if scan_col is None:
        raise SystemExit("Could not auto-detect scan id column in clinic.xlsx. Please rename the scan-id column to 'scan_id' or 'ScanID' or 'PatientID' and re-run.")
    print("Auto-detected scan id column in clinic table:", scan_col)

    # Build mapping from base scan id -> list of implant ids
    mapping = impl_df.groupby("scan_id")["implant_id"].apply(list).to_dict()

    # Expand clinic table to implant level
    expanded_rows = []
    for _, crow in clinic.iterrows():
        base_id = str(crow.get(scan_col)).strip()
        implants = mapping.get(base_id)
        if implants:
            for iid in implants:
                newrow = crow.to_dict().copy()
                newrow["implant_id"] = iid
                newrow["scan_id"] = base_id
                expanded_rows.append(newrow)
        else:
            newrow = crow.to_dict().copy()
            newrow["implant_id"] = base_id
            newrow["scan_id"] = base_id
            expanded_rows.append(newrow)

    expanded_df = pd.DataFrame(expanded_rows)
    print(f"Expanded clinic table from {len(clinic)} patients to {len(expanded_df)} implant-level rows.")

    # Merge coordinates into expanded table
    merged = expanded_df.merge(impl_df, how="left", left_on="implant_id", right_on="implant_id")

    # Normalize scan_id column in merged (handle pandas suffixing)
    if "scan_id" not in merged.columns:
        if "scan_id_x" in merged.columns:
            merged["scan_id"] = merged["scan_id_x"]
            drop_cols = [c for c in ("scan_id_x", "scan_id_y") if c in merged.columns]
            if drop_cols:
                merged = merged.drop(columns=drop_cols)
        elif "scan_id_y" in merged.columns:
            merged["scan_id"] = merged["scan_id_y"]
            merged = merged.drop(columns=["scan_id_y"])

    cols_front = ["implant_id", "scan_id", "x_mm", "y_mm", "z_mm", "file", "label"]
    other_cols = [c for c in merged.columns if c not in cols_front]
    final = merged[cols_front + other_cols]

    # Write output
    final.to_excel(out_path, index=False)
    print("Wrote implant-level clinic table with coordinates to:", out_path)

if __name__ == "__main__":
    main()

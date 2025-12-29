import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
import os

# --- CONFIGURATION ---
CLINIC_FILE = r"C:\dataset\clinic_implant_level.xlsx"
RADIOMICS_FILE = r"C:\dataset\radiomics_features.xlsx"
MODEL_SAVE_PATH = r"C:\dataset\best_hybrid_elite_model.pth"

BATCH_SIZE = 16
EPOCHS = 1500
LEARNING_RATE = 0.0005

# Check for GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Training HYBRID ELITE Model (Clinical + Top 5 Radiomics) on: {device}")


# --- 1. DATA LOADING ---
def load_hybrid_data():
    print("Loading data...")
    try:
        df_c = pd.read_excel(CLINIC_FILE)
        df_r = pd.read_excel(RADIOMICS_FILE)
    except:
        df_c = pd.read_csv(CLINIC_FILE.replace('.xlsx', '.csv'))
        df_r = pd.read_csv(RADIOMICS_FILE.replace('.xlsx', '.csv'))

    # Merge
    df_c['implant_id'] = df_c['implant_id'].astype(str)
    df_r['implant_id'] = df_r['implant_id'].astype(str)
    df = pd.merge(df_c, df_r, on='implant_id', how='inner')

    TARGET = 'survival years predicted'
    df = df.dropna(subset=[TARGET])

    # --- STEP 1: PREPARE CLINICAL DATA ---
    # Fix Typos
    df = df.rename(columns={'Alchol': 'Alcohol', ' years placed ': 'years_placed'})
    df.columns = [c.strip() for c in df.columns]

    # Fix Diabetes
    if 'Diabetes' in df.columns:
        df['Diabetes'] = df['Diabetes'].astype(str).str.strip().str.replace("`", "").str.replace("'", "")
        dia_map = {'0': 0, '0.0': 0, 'No': 0, 'False': 0, '1': 1, '1.0': 1, 'Yes': 1, 'True': 1}
        df['Diabetes'] = df['Diabetes'].map(dia_map).fillna(0)

    # Fill NaNs
    for col in ['Smoking', 'Alcohol', 'Hypertension', 'Gender']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # --- STEP 2: SELECT FEATURES ---

    # A. Define the Clinical Columns we want to KEEP
    # We drop metadata but keep all predictive clinical cols
    ignore_meta = ['implant_id', 'scan_id', 'patient_name', 'file', 'label',
                   'dimensions', 'spacing', 'slice_count', 'StudyDate_ISO',
                   'roi_path', 'x_mm', 'y_mm', 'z_mm', TARGET]

    # Get all columns that are NOT radiomics (do not start with 'original_') and NOT metadata
    clinical_cols = [c for c in df.columns if not c.startswith('original_') and c not in ignore_meta]

    # B. Define the "Golden" Radiomics Features (Top 5 from analysis)
    # These are the ones that actually carry signal
    golden_radiomics = [
        'original_glcm_ClusterShade',
        'original_firstorder_Skewness',
        'original_glszm_SmallAreaLowGrayLevelEmphasis',
        'original_glszm_ZoneEntropy',
        'original_shape_MinorAxisLength'
    ]

    # Check if they exist in df (just in case)
    valid_radiomics = [c for c in golden_radiomics if c in df.columns]

    print(f"   Selected {len(valid_radiomics)} Golden Radiomics features.")

    # Combine
    final_features = clinical_cols + valid_radiomics
    X = df[final_features]
    y = df[TARGET]

    # One-Hot Encoding (for Clinical Categoricals)
    X = pd.get_dummies(X, drop_first=True)
    X = X.fillna(X.mean())

    print(f"   Total Input Features: {len(X.columns)}")
    print(f"   (Clinical + {len(valid_radiomics)} Radiomics)")

    return X.values.astype(np.float32), y.values.astype(np.float32)


# --- 2. DATASET ---
class ImplantDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# --- 3. MODEL ARCHITECTURE ---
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


# --- 4. TRAINING LOOP ---
def train_hybrid_elite():
    X, y = load_hybrid_data()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Augmentation (5x)
    print(f"Original Training Size: {len(X_train)}")
    print(f"Applying 5x Augmentation...")

    X_aug_list = [X_train]
    y_aug_list = [y_train]
    for i in range(4):
        noise = np.random.normal(0, 0.03, X_train.shape)  # Slightly more noise allowed now
        X_aug_list.append(X_train + noise)
        y_aug_list.append(y_train)

    X_train_aug = np.vstack(X_aug_list)
    y_train_aug = np.concatenate(y_aug_list)
    print(f"Augmented Training Size: {len(X_train_aug)}")

    train_ds = ImplantDataset(X_train_aug, y_train_aug)
    test_ds = ImplantDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=len(test_ds))

    model = SurvivalNet(input_dim=X.shape[1]).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=40, factor=0.5)

    best_r2 = -float('inf')
    best_mae = float('inf')

    print(f"\n🔥 Starting Hybrid Elite Training...")

    for epoch in range(EPOCHS):
        model.train()

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            out = model(batch_X)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            for val_X, val_y in test_loader:
                val_X, val_y = val_X.to(device), val_y.to(device)
                val_preds = model(val_X)
                val_loss = criterion(val_preds, val_y)

                y_true = val_y.cpu().numpy()
                y_pred = val_preds.cpu().numpy()
                r2 = r2_score(y_true, y_pred)
                mae = mean_absolute_error(y_true, y_pred)

        scheduler.step(val_loss)

        if r2 > best_r2:
            best_r2 = r2
            best_mae = mae
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            best_epoch = epoch

        if epoch % 100 == 0:
            print(f"Epoch {epoch:04d} | Val MAE: {mae:.4f} years | R2: {r2:.4f}")

    print("-" * 50)
    print(f"🏆 FINAL HYBRID RESULT")
    print(f"Best R2 Score: {best_r2:.4f}")
    print(f"Best MAE:      {best_mae:.4f} years")
    print(f"💾 Model saved to: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train_hybrid_elite()
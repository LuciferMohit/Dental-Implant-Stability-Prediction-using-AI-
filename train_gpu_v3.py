import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import os

# --- CONFIGURATION ---
CLINIC_FILE = r"C:\dataset\clinic_implant_level.xlsx"
RADIOMICS_FILE = r"C:\dataset\radiomics_features.xlsx"
MODEL_SAVE_PATH = r"C:\dataset\best_implant_model_v3.pth"
BATCH_SIZE = 64  # Larger batch for 10x data
EPOCHS = 2000  # Give it time
LEARNING_RATE = 0.0005  # Slower, more precise learning
TOP_N_FEATURES = 25  # Keep only the best 25 features

# Check for GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(
    f"🚀 Training V3 (Selected Features + 10x Aug) on: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")


# --- 1. DATA PREPARATION ---
def load_and_process_data():
    print("Loading data...")
    try:
        df_c = pd.read_excel(CLINIC_FILE)
        df_r = pd.read_excel(RADIOMICS_FILE)
    except:
        df_c = pd.read_csv(CLINIC_FILE.replace('.xlsx', '.csv'))
        df_r = pd.read_csv(RADIOMICS_FILE.replace('.xlsx', '.csv'))

    df_c['implant_id'] = df_c['implant_id'].astype(str)
    df_r['implant_id'] = df_r['implant_id'].astype(str)
    df = pd.merge(df_c, df_r, on='implant_id', how='inner')

    TARGET = 'survival years predicted'
    df = df.dropna(subset=[TARGET])

    ignore = ['implant_id', 'scan_id', 'patient_name', 'file', 'label',
              'dimensions', 'spacing', 'StudyDate_ISO', 'roi_path', TARGET]

    X = df.drop(columns=[c for c in ignore if c in df.columns])
    y = df[TARGET]

    X = pd.get_dummies(X, drop_first=True)
    X = X.fillna(X.mean())

    return X, y  # Return as pandas/series for now


# --- 2. DATASET CLASS ---
class ImplantDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# --- 3. NEURAL NETWORK ARCHITECTURE ---
class SurvivalNet(nn.Module):
    def __init__(self, input_dim):
        super(SurvivalNet, self).__init__()
        self.net = nn.Sequential(
            # Layer 1
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1),  # Leaky ReLU prevents "dead neurons"
            nn.Dropout(0.5),  # High dropout because we have 10x augmentation

            # Layer 2
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.4),

            # Layer 3
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Output
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)


# --- 4. TRAINING LOOP ---
def train_model():
    X_df, y_df = load_and_process_data()
    feature_names = X_df.columns
    X_raw = X_df.values.astype(np.float32)
    y_raw = y_df.values.astype(np.float32)

    # --- 🌟 STEP 1: SMART FEATURE SELECTION ---
    print(f"\n🧠 Analyzing {X_raw.shape[1]} features to find the Top {TOP_N_FEATURES}...")
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_raw, y_raw)

    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]  # Sort descending
    top_indices = indices[:TOP_N_FEATURES]

    print(f"✅ Selected Top Features:")
    for i in top_indices:
        print(f"   - {feature_names[i]} ({importances[i]:.4f})")

    # Filter dataset to only these columns
    X_selected = X_raw[:, top_indices]

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_raw, test_size=0.2, random_state=42)

    # --- 🌟 STEP 2: 10x AUGMENTATION ---
    print(f"\n🧬 Applying 10x Synthetic Augmentation...")
    X_aug_list = [X_train]
    y_aug_list = [y_train]

    for i in range(9):  # Create 9 copies (Total 10x)
        noise = np.random.normal(0, 0.03, X_train.shape)  # 3% noise (tighter than before)
        X_new = X_train + noise
        X_aug_list.append(X_new)
        y_aug_list.append(y_train)

    X_train_aug = np.vstack(X_aug_list)
    y_train_aug = np.concatenate(y_aug_list)

    print(f"🚀 Training set expanded from {len(X_train)} to {len(X_train_aug)} samples.")

    # Loaders
    train_ds = ImplantDataset(X_train_aug, y_train_aug)
    test_ds = ImplantDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=len(test_ds))

    # Model
    model = SurvivalNet(input_dim=TOP_N_FEATURES).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=50, factor=0.5)

    print(f"\n🔥 Starting GPU Training...")
    best_r2 = -float('inf')

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        # Validation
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
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            best_epoch = epoch
            best_mae = mae

        if epoch % 100 == 0:
            print(f"Epoch {epoch:04d} | Val MAE: {mae:.4f} years | R2: {r2:.4f}")

    print("-" * 50)
    print(f"🏆 Best R2 Score: {best_r2:.4f}")
    print(f"📉 Best MAE: {best_mae:.4f} years")
    print(f"💾 Optimized Model saved to: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train_model()
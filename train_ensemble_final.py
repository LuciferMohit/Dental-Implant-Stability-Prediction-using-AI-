import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor
import os

# --- CONFIGURATION ---
CLEAN_DATA_FILE = r"C:\dataset\cleaned_data.csv"  # <--- NEW SOURCE
MODEL_SAVE_PATH = r"C:\dataset\best_ensemble_model.pth"

# Check for GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Training Ensemble on Cleaned Data...")


# --- 1. LOAD CLEAN DATA ---
def load_data():
    if not os.path.exists(CLEAN_DATA_FILE):
        print(f"Error: {CLEAN_DATA_FILE} not found. Run clean_data.py first!")
        exit()

    df = pd.read_csv(CLEAN_DATA_FILE)

    # Identify Target
    TARGET = 'survival years predicted'

    # Drop Metadata (keep only features for training)
    # Note: We keep 'bone density Misch' and 'FOV' as they contain info, but need encoding
    # 'years placed' might be useful if converted to number, but for now we drop complex text
    ignore = ['implant_id', 'scan_id', 'patient_name', 'file', 'label',
              'dimensions', 'spacing', 'StudyDate_ISO', 'roi_path',
              'years_placed', TARGET]

    X = df.drop(columns=[c for c in ignore if c in df.columns])
    y = df[TARGET]

    # One-Hot Encoding (for categorical like FOV, Bone Density)
    X = pd.get_dummies(X, drop_first=True)

    return X.values.astype(np.float32), y.values.astype(np.float32), X.columns


# --- 2. NEURAL NETWORK CLASS ---
class SurvivalNet(nn.Module):
    def __init__(self, input_dim):
        super(SurvivalNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.4),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)


def train_final_ensemble():
    X, y, feature_names = load_data()

    # Scale Data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    print(f"   Training on {len(X_train)} samples | Testing on {len(X_test)} samples")
    print(f"   Features: {X.shape[1]}")

    # --- 🤖 MODEL A: XGBOOST (Structured Data Expert) ---
    print("\n🌲 Training XGBoost...")
    xgb = XGBRegressor(n_estimators=1000, learning_rate=0.01, max_depth=4,
                       subsample=0.7, colsample_bytree=0.7, random_state=42, n_jobs=-1)
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)
    xgb_r2 = r2_score(y_test, xgb_pred)
    print(f"   >> XGBoost R2: {xgb_r2:.4f}")

    # --- 🧠 MODEL B: NEURAL NETWORK (Complex Pattern Expert) ---
    print("\n🧠 Training Neural Network (with 10x Augmentation)...")

    # 10x Augmentation for Neural Net Only
    X_aug_list = [X_train]
    y_aug_list = [y_train]
    for i in range(9):
        noise = np.random.normal(0, 0.04, X_train.shape)
        X_aug_list.append(X_train + noise)
        y_aug_list.append(y_train)
    X_train_aug = np.vstack(X_aug_list)
    y_train_aug = np.concatenate(y_aug_list)

    # PyTorch Tensors
    train_x = torch.tensor(X_train_aug, dtype=torch.float32).to(device)
    train_y = torch.tensor(y_train_aug, dtype=torch.float32).view(-1, 1).to(device)
    test_x = torch.tensor(X_test, dtype=torch.float32).to(device)

    model = SurvivalNet(input_dim=X.shape[1]).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-3)
    criterion = nn.MSELoss()

    # Training Loop
    EPOCHS = 800
    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        out = model(train_x)
        loss = criterion(out, train_y)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        nn_pred = model(test_x).cpu().numpy().flatten()

    nn_r2 = r2_score(y_test, nn_pred)
    print(f"   >> Neural Net R2: {nn_r2:.4f}")

    # --- ⚖️ ENSEMBLE ---
    # Smart Weighting: Give more weight to the better model
    w_xgb = 0.5
    w_nn = 0.5

    if xgb_r2 > nn_r2:
        w_xgb = 0.6;
        w_nn = 0.4
    else:
        w_xgb = 0.4;
        w_nn = 0.6

    final_pred = (w_xgb * xgb_pred) + (w_nn * nn_pred)
    final_r2 = r2_score(y_test, final_pred)
    final_mae = mean_absolute_error(y_test, final_pred)

    print("-" * 40)
    print(f"🏆 ENSEMBLE RESULTS (Weights: XGB={w_xgb}, NN={w_nn})")
    print(f"R2 Score: {final_r2:.4f}")
    print(f"MAE:      {final_mae:.4f} years")
    print("-" * 40)


if __name__ == "__main__":
    train_final_ensemble()
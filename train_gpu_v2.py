import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import os

# --- CONFIGURATION ---
CLINIC_FILE = r"C:\dataset\clinic_implant_level.xlsx"
RADIOMICS_FILE = r"C:\dataset\radiomics_features.xlsx"
MODEL_SAVE_PATH = r"C:\dataset\best_implant_model_v2.pth"
BATCH_SIZE = 32  # Increased batch size for larger augmented data
EPOCHS = 1500  # More epochs for more data
LEARNING_RATE = 0.001

# Check for GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Training V2 (Augmented) on: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")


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

    return X.values.astype(np.float32), y.values.astype(np.float32), X.columns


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
        # Deeper and wider to handle more data
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),  # Higher dropout to handle noise

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x)


# --- 4. TRAINING LOOP ---
def train_model():
    X_raw, y_raw, feature_names = load_and_process_data()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_raw, test_size=0.2, random_state=42)

    # --- 🔥 DATA AUGMENTATION SECTION 🔥 ---
    print(f"Original Training Size: {len(X_train)} samples")
    print(f"Applying Synthetic Augmentation (5x multiplier)...")

    X_aug_list = [X_train]
    y_aug_list = [y_train]

    # Create 4 fake copies with noise
    for i in range(4):
        # Add 5% random noise relative to the standard deviation (which is 1.0 after scaling)
        noise = np.random.normal(0, 0.05, X_train.shape)
        X_new = X_train + noise

        X_aug_list.append(X_new)
        y_aug_list.append(y_train)  # Labels stay the same

    X_train_aug = np.vstack(X_aug_list)
    y_train_aug = np.concatenate(y_aug_list)

    print(f"🚀 New Augmented Training Size: {len(X_train_aug)} samples")
    # ---------------------------------------

    train_ds = ImplantDataset(X_train_aug, y_train_aug)
    test_ds = ImplantDataset(X_test, y_test)  # NEVER augment test data!

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=len(test_ds))

    model = SurvivalNet(input_dim=X_train.shape[1]).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=30, factor=0.5)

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
            print(f"Epoch {epoch:04d} | Loss: {epoch_loss / len(train_loader):.4f} | Val MAE: {mae:.4f} | R2: {r2:.4f}")

    print("-" * 50)
    print(f"🏆 Best R2 Score: {best_r2:.4f} (at Epoch {best_epoch})")
    print(f"📉 Best MAE: {best_mae:.4f} years")
    print(f"💾 Model saved to: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train_model()
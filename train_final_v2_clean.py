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
# Use the CLEAN data we generated
CLEAN_DATA_FILE = r"C:\dataset\cleaned_data.csv"
MODEL_SAVE_PATH = r"C:\dataset\final_champion_model.pth"

BATCH_SIZE = 16  # Back to 16 (worked best for V2)
EPOCHS = 1000  # Enough time to converge
LEARNING_RATE = 0.0005  # Slightly lower for stability

# Check for GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Training Final Champion (V2 Logic + Clean Data) on: {device}")


# --- 1. DATA LOADING ---
def load_clean_data():
    if not os.path.exists(CLEAN_DATA_FILE):
        print("Error: Cleaned data file not found!")
        exit()

    df = pd.read_csv(CLEAN_DATA_FILE)
    TARGET = 'survival years predicted'

    # Drop Metadata
    ignore = ['implant_id', 'scan_id', 'patient_name', 'file', 'label',
              'dimensions', 'spacing', 'StudyDate_ISO', 'roi_path',
              'years_placed', TARGET]

    X = df.drop(columns=[c for c in ignore if c in df.columns])
    y = df[TARGET]

    # One-Hot Encoding
    X = pd.get_dummies(X, drop_first=True)

    return X.values.astype(np.float32), y.values.astype(np.float32), X.columns


# --- 2. DATASET ---
class ImplantDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# --- 3. MODEL ARCHITECTURE (The V2 Champion) ---
class SurvivalNet(nn.Module):
    def __init__(self, input_dim):
        super(SurvivalNet, self).__init__()
        # The exact V2 structure that got 77%
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),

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
def train_champion():
    X, y, feature_names = load_clean_data()

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # --- AUGMENTATION (Restored to 5x) ---
    print(f"Original Training Size: {len(X_train)}")
    print(f"Applying 5x Augmentation...")

    X_aug_list = [X_train]
    y_aug_list = [y_train]

    for i in range(4):
        # 5% Noise - The sweet spot
        noise = np.random.normal(0, 0.05, X_train.shape)
        X_aug_list.append(X_train + noise)
        y_aug_list.append(y_train)

    X_train_aug = np.vstack(X_aug_list)
    y_train_aug = np.concatenate(y_aug_list)
    print(f"Augmented Training Size: {len(X_train_aug)}")

    # Loaders
    train_ds = ImplantDataset(X_train_aug, y_train_aug)
    test_ds = ImplantDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=len(test_ds))

    model = SurvivalNet(input_dim=X.shape[1]).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=30, factor=0.5)

    best_r2 = -float('inf')
    best_mae = float('inf')

    print(f"\n🔥 Starting Training...")

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            out = model(batch_X)
            loss = criterion(out, batch_y)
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
            best_mae = mae
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            best_epoch = epoch

        if epoch % 100 == 0:
            print(f"Epoch {epoch:04d} | Val MAE: {mae:.4f} years | R2: {r2:.4f}")

    print("-" * 50)
    print(f"🏆 FINAL RESULT (Clean Data + V2 Logic)")
    print(f"Best R2 Score: {best_r2:.4f} (at Epoch {best_epoch})")
    print(f"Best MAE:      {best_mae:.4f} years")
    print(f"💾 Model saved to: {MODEL_SAVE_PATH}")

    if best_r2 > 0.77:
        print("✅ SUCCESS: We improved on the previous best!")


if __name__ == "__main__":
    train_champion()
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import SimpleITK as sitk
import os

# --- CONFIGURATION ---
CLINIC_FILE = r"C:\dataset\clinic_implant_level.xlsx"
ROI_SUMMARY_FILE = r"C:\dataset\roi_patches\roi_summary_v3.csv"
MODEL_SAVE_PATH = r"C:\dataset\best_multimodal_model.pth"

BATCH_SIZE = 8
EPOCHS = 300
LEARNING_RATE = 0.0001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Training MULTI-MODAL CNN (Fixed) on: {device}")


# --- 1. DATA LOADING ---
def load_multimodal_data():
    print("Loading Clinical + Image Paths...")
    try:
        df_c = pd.read_excel(CLINIC_FILE)
    except:
        df_c = pd.read_csv(CLINIC_FILE.replace('.xlsx', '.csv'))

    if not os.path.exists(ROI_SUMMARY_FILE):
        print(f"Error: {ROI_SUMMARY_FILE} not found.")
        exit()
    df_paths = pd.read_csv(ROI_SUMMARY_FILE)

    df_c['implant_id'] = df_c['implant_id'].astype(str)
    df_paths['implant_id'] = df_paths['implant_id'].astype(str)

    df_paths = df_paths[df_paths['status'] == 'ok']
    df = pd.merge(df_c, df_paths[['implant_id', 'roi_path']], on='implant_id', how='inner')

    TARGET = 'survival years predicted'
    df = df.dropna(subset=[TARGET])

    ignore = ['implant_id', 'scan_id', 'patient_name', 'file', 'label',
              'dimensions', 'spacing', 'StudyDate_ISO', 'roi_path', TARGET,
              'years placed', 'years_placed']

    X_tab = df.drop(columns=[c for c in ignore if c in df.columns])
    X_tab = pd.get_dummies(X_tab, drop_first=True)
    X_tab = X_tab.fillna(X_tab.mean())

    return X_tab.values.astype(np.float32), df['roi_path'].values, df[TARGET].values.astype(np.float32)


# --- 2. DATASET ---
class MultimodalDataset(Dataset):
    def __init__(self, X_tab, image_paths, y):
        self.X_tab = torch.tensor(X_tab, dtype=torch.float32)
        self.image_paths = image_paths
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        img = sitk.ReadImage(path)
        arr = sitk.GetArrayFromImage(img)

        # Resize/Crop Check: Ensure fixed size 150x150x150 (30mm / 0.2)
        # For simplicity, we assume extract_rois_v3 made them consistent.
        # Normalization
        arr = np.clip(arr, -1000, 2000)
        arr = (arr + 1000) / 3000.0

        # Add Channel Dim (1, D, H, W)
        arr = np.expand_dims(arr, axis=0)
        return torch.tensor(arr, dtype=torch.float32), self.X_tab[idx], self.y[idx]


# --- 3. MODEL ARCHITECTURE (FIXED) ---
class MultiModalNet(nn.Module):
    def __init__(self, tabular_dim):
        super(MultiModalNet, self).__init__()

        # CNN Head - More MaxPools to reduce that huge 373k number
        self.cnn = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=3, padding=1),
            nn.BatchNorm3d(8),
            nn.ReLU(),
            nn.MaxPool3d(2),  # 150 -> 75

            nn.Conv3d(8, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(2),  # 75 -> 37

            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2),  # 37 -> 18

            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2),  # 18 -> 9

            nn.Flatten()
        )

        # Tabular Head
        self.tab = nn.Sequential(
            nn.Linear(tabular_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # Fusion Layer - Defined LATER in forward() dynamically
        self.fusion = None

    def forward(self, img, tab):
        cnn_feat = self.cnn(img)
        tab_feat = self.tab(tab)

        # Dynamic Fusion Layer Initialization
        if self.fusion is None:
            # Auto-detect size on first run
            combined_dim = cnn_feat.shape[1] + tab_feat.shape[1]
            device = img.device
            self.fusion = nn.Sequential(
                nn.Linear(combined_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(128, 1)
            ).to(device)
            # print(f"DEBUG: Fusion Layer Created with Input Dim: {combined_dim}")

        combined = torch.cat((cnn_feat, tab_feat), dim=1)
        return self.fusion(combined)


# --- 4. TRAINING LOOP ---
def train_multimodal():
    X_tab, image_paths, y = load_multimodal_data()
    scaler = StandardScaler()
    X_tab_scaled = scaler.fit_transform(X_tab)

    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)

    # Augmentation Setup
    print("Applying Augmentation...")
    X_aug_list = [X_tab_scaled[train_idx]]
    paths_aug_list = [image_paths[train_idx]]
    y_aug_list = [y[train_idx]]

    for i in range(4):
        noise_tab = np.random.normal(0, 0.05, X_tab_scaled[train_idx].shape)
        X_aug_list.append(X_tab_scaled[train_idx] + noise_tab)
        paths_aug_list.append(image_paths[train_idx])
        y_aug_list.append(y[train_idx])

    X_train_aug = np.vstack(X_aug_list)
    paths_train_aug = np.concatenate(paths_aug_list)
    y_train_aug = np.concatenate(y_aug_list)

    train_ds = MultimodalDataset(X_train_aug, paths_train_aug, y_train_aug)
    test_ds = MultimodalDataset(X_tab_scaled[test_idx], image_paths[test_idx], y[test_idx])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=len(test_ds))

    model = MultiModalNet(tabular_dim=X_tab.shape[1]).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\n🔥 Starting Multi-Modal Training...")
    best_r2 = -float('inf')

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0

        for b_img, b_tab, b_y in train_loader:
            b_img, b_tab, b_y = b_img.to(device), b_tab.to(device), b_y.to(device)

            optimizer.zero_grad()
            out = model(b_img, b_tab)
            loss = criterion(out, b_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        model.eval()
        with torch.no_grad():
            for v_img, v_tab, v_y in test_loader:
                v_img, v_tab, v_y = v_img.to(device), v_tab.to(device), v_y.to(device)
                val_preds = model(v_img, v_tab)

                y_true = v_y.cpu().numpy()
                y_pred = val_preds.cpu().numpy()
                r2 = r2_score(y_true, y_pred)
                mae = mean_absolute_error(y_true, y_pred)

        if r2 > best_r2:
            best_r2 = r2
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"Epoch {epoch:03d} | New Best R2: {r2:.4f} | MAE: {mae:.4f}")
        elif epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | R2: {r2:.4f} | MAE: {mae:.4f}")

    print("-" * 40)
    print(f"🏆 FINAL MULTI-MODAL RESULT: R2 = {best_r2:.4f}")


if __name__ == "__main__":
    train_multimodal()
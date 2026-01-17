import os, cv2
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from config import *
from model import UNetColorDenoiser


class ColorDataset(Dataset):
    def __init__(self, noisy_dir, rgb_dir):
        self.files = sorted(os.listdir(noisy_dir))
        self.noisy_dir = noisy_dir
        self.rgb_dir = rgb_dir
        self.tf = transforms.ToTensor()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        name = self.files[i]

        gray = self.tf(
            Image.open(f"{self.noisy_dir}/{name}").convert("L")
        )

        rgb = np.array(
            Image.open(f"{self.rgb_dir}/{name}")
        )

        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)

        L = torch.tensor(lab[:, :, 0] / 255.).unsqueeze(0).float()
        ab = torch.tensor((lab[:, :, 1:] - 128) / 128.) \
                .permute(2, 0, 1).contiguous().float()

        return gray, L, ab


def train_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNetColorDenoiser().to(device)

    train_ds = ColorDataset(NOISY_TRAIN_DIR, RGB_TRAIN_DIR)
    val_ds   = ColorDataset(NOISY_TEST_DIR,  RGB_TEST_DIR)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    l1 = nn.L1Loss()

    train_losses, val_losses = [], []

    # -------- EARLY STOPPING SETTINGS --------
    best_val_loss = float("inf")
    patience = 5
    wait = 0

    for epoch in range(EPOCHS):
        # -------- TRAIN --------
        model.train()
        train_loss = 0.0

        for noisy, L, ab in train_dl:
            noisy, L, ab = noisy.to(device), L.to(device), ab.to(device)

            Lp, abp = model(noisy)
            loss = l1(Lp, L) + 5.0 * l1(abp, ab)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_dl)
        train_losses.append(train_loss)

        # -------- VALIDATION --------
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for noisy, L, ab in val_dl:
                noisy, L, ab = noisy.to(device), L.to(device), ab.to(device)

                Lp, abp = model(noisy)
                loss = l1(Lp, L) + 5.0 * l1(abp, ab)

                val_loss += loss.item()

        val_loss /= len(val_dl)
        val_losses.append(val_loss)

        print(
            f"Epoch {epoch+1:03d} | "
            f"Train={train_loss:.4f} | "
            f"Val={val_loss:.4f}"
        )

        # -------- EARLY STOPPING CHECK --------
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            wait = 0
            torch.save(model.state_dict(), "best_model.pth")
        else:
            wait += 1
            if wait >= patience:
                print("⏹ Early stopping triggered")
                break

    # -------- LOAD BEST MODEL --------
    model.load_state_dict(torch.load("best_model.pth"))

    # -------- SAVE LOSS GRAPH --------
    os.makedirs("data/visualization", exist_ok=True)
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Train vs Validation Loss")
    plt.savefig("data/visualization/train_val_loss.png")
    plt.close()

    return model

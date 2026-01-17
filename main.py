import os, shutil, cv2
import torch
import numpy as np
from torchvision import transforms
from PIL import Image

from config import *
from data_utils import *
from train import train_model


def normalize_ab(ab, limit=110):
    ab = np.clip(ab, -limit, limit)
    return (ab + 128).astype(np.uint8)


def color_transfer(denoised_L, original_rgb):
    lab = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2LAB)
    lab[:,:,0] = denoised_L
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def main():
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)
    os.makedirs(DATA_DIR)

    download_images(limit=200)
    split_rgb()
    rgb_to_gray(RGB_TRAIN_DIR, GRAY_TRAIN_DIR)
    rgb_to_gray(RGB_TEST_DIR, GRAY_TEST_DIR)
    add_noise(GRAY_TRAIN_DIR, NOISY_TRAIN_DIR)
    add_noise(GRAY_TEST_DIR, NOISY_TEST_DIR)

    model = train_model()
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    for d in [DENOISED_GRAY_DIR, COLORED_PRED_DIR, COLORED_REF_DIR, COMPARISON_DIR]:
        os.makedirs(d, exist_ok=True)

    tf = transforms.ToTensor()

    with torch.no_grad():
        for img in sorted(os.listdir(NOISY_TEST_DIR)):
            orig = Image.open(f"{RGB_TEST_DIR}/{img}").resize((IMAGE_SIZE, IMAGE_SIZE))
            gray = Image.open(f"{GRAY_TEST_DIR}/{img}")
            noisy = Image.open(f"{NOISY_TEST_DIR}/{img}")

            noisy_t = tf(noisy.convert("L")).unsqueeze(0).to(device)

            Lp, abp = model(noisy_t)

            L = (Lp.squeeze().cpu().numpy() * 255).astype(np.uint8)
            ab = normalize_ab(abp.squeeze().cpu().permute(1,2,0).numpy() * 128)

            lab_pred = np.concatenate([L[:,:,None], ab], axis=2)
            rgb_pred = cv2.cvtColor(lab_pred, cv2.COLOR_LAB2RGB)

            rgb_ref = color_transfer(L, np.array(orig))

            Image.fromarray(L).save(f"{DENOISED_GRAY_DIR}/{img}")
            Image.fromarray(rgb_pred).save(f"{COLORED_PRED_DIR}/{img}")
            Image.fromarray(rgb_ref).save(f"{COLORED_REF_DIR}/{img}")

            comp = np.hstack([
                np.array(orig),
                np.array(gray.convert("RGB")),
                np.array(noisy.convert("RGB")),
                np.array(Image.fromarray(L).convert("RGB")),
                rgb_pred,
                rgb_ref
            ])

            Image.fromarray(comp).save(f"{COMPARISON_DIR}/{img}")

    print("✅ BOTH colorizations generated successfully")


if __name__ == "__main__":
    main()

import os, glob, random, shutil
import torch
from torchvision import transforms
from PIL import Image
import kagglehub
import numpy as np

from config import *

def download_images(limit=200):
    os.makedirs(RAW_DIR, exist_ok=True)
    path = kagglehub.dataset_download(
        "utkarshsaxenadn/landscape-recognition-image-dataset-12k-images"
    )

    imgs = []
    for ext in ["*.jpg", "*.png", "*.jpeg"]:
        imgs += glob.glob(os.path.join(path, "**", ext), recursive=True)

    random.shuffle(imgs)

    for i, img in enumerate(imgs[:limit]):
        Image.open(img).resize((IMAGE_SIZE, IMAGE_SIZE)) \
            .save(os.path.join(RAW_DIR, f"img_{i}.jpg"))

    print("✅ Downloaded images")

def split_rgb():
    os.makedirs(RGB_TRAIN_DIR, exist_ok=True)
    os.makedirs(RGB_TEST_DIR, exist_ok=True)

    imgs = glob.glob(f"{RAW_DIR}/*")
    random.shuffle(imgs)

    split = int(0.8 * len(imgs))
    for img in imgs[:split]:
        shutil.copy(img, RGB_TRAIN_DIR)
    for img in imgs[split:]:
        shutil.copy(img, RGB_TEST_DIR)

def rgb_to_gray(src, dst):
    os.makedirs(dst, exist_ok=True)
    tf = transforms.Compose([
        transforms.Grayscale(),
        transforms.ToTensor()
    ])

    for img in glob.glob(f"{src}/*"):
        g = tf(Image.open(img).resize((IMAGE_SIZE, IMAGE_SIZE)))
        transforms.ToPILImage()(g).save(os.path.join(dst, os.path.basename(img)))

def add_noise(src, dst):
    os.makedirs(dst, exist_ok=True)
    for img in glob.glob(f"{src}/*"):
        t = transforms.ToTensor()(Image.open(img))
        noise = torch.randn_like(t) * NOISE_FACTOR
        noisy = torch.clamp(t + noise, 0, 1)
        transforms.ToPILImage()(noisy).save(os.path.join(dst, os.path.basename(img)))

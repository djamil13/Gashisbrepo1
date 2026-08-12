"""
dataset_bloodmnist.py
=====================
BloodMNIST Dataset Loader (from MedMNIST v2).

BloodMNIST contains 17,092 images of 8 types of blood cells (28x28 pixels).
Download size is only ~30MB, making it extremely fast to fetch and run.

We select a subset to create a binary imbalanced classification task:
  - Class 0: Basophils (Minority Class, ~1,200 samples)
  - Class 1: Neutrophils (Majority Class, ~3,300 samples)

This matches our imbalanced gastric histopathology setup perfectly.
No manual download needed — it downloads automatically when initialized.

Reference:
  Yang et al. (2021). "MedMNIST v2: A Large-Scale Lightweight Benchmark for
  2D and 3D Biomedical Image Classification." Scientific Data.
"""

import os
import urllib.request
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T


class BloodMNISTDataset(Dataset):
    """
    BloodMNIST Dataset for binary imbalanced cell classification.
    Downloads the NPZ archive automatically and selects Basophils vs Neutrophils.
    """
    URL = "https://zenodo.org/record/5208230/files/bloodmnist.npz?download=1"

    def __init__(self, data_dir="data", img_size=96, transform=None):
        self.data_dir = data_dir
        self.img_size = img_size
        
        # Ensure data directory exists
        os.makedirs(data_dir, exist_ok=True)
        npz_path = os.path.join(data_dir, "bloodmnist.npz")
        
        # Auto-download if not present
        if not os.path.exists(npz_path):
            print(f"[BloodMNIST] Downloading dataset (~30MB) to {npz_path}...")
            urllib.request.urlretrieve(self.URL, npz_path)
            print("[BloodMNIST] Download complete.")

        # Load NPZ file
        data = np.load(npz_path)
        
        # Combine train, val, and test splits for feature extraction
        x_all = np.concatenate([data['train_images'], data['val_images'], data['test_images']], axis=0)
        y_all = np.concatenate([data['train_labels'], data['val_labels'], data['test_labels']], axis=0).squeeze()

        # BloodMNIST classes: 
        # 3: Basophil (minority), 6: Neutrophil (majority)
        basophil_idx = np.where(y_all == 3)[0]
        neutrophil_idx = np.where(y_all == 6)[0]

        # Filter out only these classes
        self.samples = []
        # Label Basophil as 1 (minority) and Neutrophil as 0 (majority) to match FAGG pipeline
        for idx in basophil_idx:
            self.samples.append((x_all[idx], 1))
        for idx in neutrophil_idx:
            self.samples.append((x_all[idx], 0))

        if transform is None:
            self.transform = T.Compose([
                T.ToPILImage(),
                T.Resize((img_size, img_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
        else:
            self.transform = transform

        n_majority = sum(1 for _, l in self.samples if l == 0)
        n_minority = sum(1 for _, l in self.samples if l == 1)
        print(f"[BloodMNIST] Loaded {len(self.samples)} samples | Neutrophils (0): {n_majority} | Basophils (1): {n_minority}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_arr, label = self.samples[idx]
        img = self.transform(img_arr)
        return img, label


def get_bloodmnist_dataloader(data_dir="data", batch_size=64, img_size=96, use_cache=True):
    from src.dataset import FeatureDataset

    cache_features = "cache/features_bloodmnist.npy"
    cache_labels = "cache/labels_bloodmnist.npy"

    if use_cache and os.path.exists(cache_features):
        dataset = FeatureDataset(cache_features, cache_labels)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
        return loader

    dataset = BloodMNISTDataset(data_dir=data_dir, img_size=img_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
    return loader

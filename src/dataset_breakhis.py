"""
dataset_breakhis.py
===================
BreakHis Breast Histopathology Dataset Loader.

Dataset: BreaKHis v1 (Spanhol et al., 2016)
  - Binary classification: Benign (0) vs Malignant (1)
  - We use 40x magnification subset (~2,000 images) — the smallest split.
  - Natural imbalance: ~625 Benign vs ~1,370 Malignant at 40x.
  - FAGG oversamples the Benign (minority) class.

Download:
  https://www.kaggle.com/datasets/ambarish/breakhis
  OR original: https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/

Expected folder structure:
  <breakhis_root>/
    BreaKHis_v1/
      histology_slides/
        breast/
          benign/
            SOB/<tumor_type>/<patient_id>/40X/*.png
          malignant/
            SOB/<tumor_type>/<patient_id>/40X/*.png

Configure path in configs/experiment.yaml:
  data:
    breakhis_path: "path/to/BreaKHis_v1"

Reference:
  Spanhol FA et al. (2016). "A Dataset for Breast Cancer Histopathological
  Image Classification." IEEE Trans Biomed Eng. 63(7):1455-1462.
"""

import os
import glob
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T


class BreakHisDataset(Dataset):
    """
    BreakHis dataset loader for 40x magnification only.

    Scans the standard BreakHis directory tree and collects all image paths
    from '40X' subdirectories under benign and malignant branches.

    Labels: Benign=0 (minority at 40x), Malignant=1 (majority at 40x).
    """

    def __init__(self, data_dir, img_size=96, transform=None, magnification="40X"):
        """
        Args:
            data_dir      : Root path containing 'BreaKHis_v1/' or directly the
                            'histology_slides/breast/' folder.
            img_size      : Resize target (default 96 to match GasHisSDB).
            transform     : Optional torchvision transform. Default = resize+normalize.
            magnification : Which magnification to load ('40X', '100X', '200X', '400X').
        """
        self.data_dir      = data_dir
        self.img_size      = img_size
        self.magnification = magnification
        self.samples       = []   # list of (path, label) tuples

        # ---- Locate benign / malignant roots ----
        # Handle both direct path and path containing BreaKHis_v1/
        breast_root = self._find_breast_root(data_dir)
        if breast_root is None:
            raise FileNotFoundError(
                f"Could not find 'breast/' directory under '{data_dir}'.\n"
                f"Expected structure: <root>/BreaKHis_v1/histology_slides/breast/{{benign,malignant}}/\n"
                f"Please check your breakhis_path in configs/experiment.yaml."
            )

        benign_root    = os.path.join(breast_root, "benign")
        malignant_root = os.path.join(breast_root, "malignant")

        # ---- Collect image paths ----
        benign_paths    = self._collect_images(benign_root,    magnification)
        malignant_paths = self._collect_images(malignant_root, magnification)

        self.samples = [(p, 0) for p in benign_paths] + \
                       [(p, 1) for p in malignant_paths]

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No images found for magnification '{magnification}' in '{data_dir}'.\n"
                f"Check that your BreakHis folder contains '/{magnification}/' subdirectories."
            )

        # ---- Default transform ----
        if transform is None:
            self.transform = T.Compose([
                T.Resize((img_size, img_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std =[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transform

        n_benign    = sum(1 for _, l in self.samples if l == 0)
        n_malignant = sum(1 for _, l in self.samples if l == 1)
        print(f"[BreakHisDataset] Loaded {len(self.samples)} images "
              f"({magnification}) | Benign: {n_benign} | Malignant: {n_malignant}")

    # ------------------------------------------------------------------
    def _find_breast_root(self, root):
        """Walk directory tree to find the 'breast/' directory."""
        # Try direct paths first
        candidates = [
            os.path.join(root, "BreaKHis_v1", "histology_slides", "breast"),
            os.path.join(root, "histology_slides", "breast"),
            os.path.join(root, "breast"),
            root,
        ]
        for c in candidates:
            if os.path.isdir(c) and (
                os.path.isdir(os.path.join(c, "benign")) or
                os.path.isdir(os.path.join(c, "malignant"))
            ):
                return c
        # Deep search fallback
        for dirpath, dirnames, _ in os.walk(root):
            if os.path.basename(dirpath) == "breast":
                if "benign" in dirnames or "malignant" in dirnames:
                    return dirpath
        return None

    def _collect_images(self, class_root, magnification):
        """Find all images inside magnification subdirectories."""
        paths = []
        if not os.path.isdir(class_root):
            return paths
        # Pattern: .../40X/*.png  (or .jpg, .tif)
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp"):
            pattern = os.path.join(class_root, "**", magnification, ext)
            paths.extend(glob.glob(pattern, recursive=True))
        return sorted(set(paths))

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def get_breakhis_dataloader(data_dir, batch_size=64, img_size=96,
                             magnification="40X", use_cache=True):
    """
    Returns a DataLoader for BreakHis 40x features (if cached) or raw images.
    Mirrors the interface of get_dataloaders() in dataset.py.
    """
    from src.dataset import FeatureDataset

    cache_features = f"cache/features_breakhis.npy"
    cache_labels   = f"cache/labels_breakhis.npy"

    if use_cache and os.path.exists(cache_features):
        dataset = FeatureDataset(cache_features, cache_labels)
        loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
        return loader

    # Raw image loader
    dataset = BreakHisDataset(data_dir=data_dir, img_size=img_size,
                               magnification=magnification)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                         num_workers=0, drop_last=False)
    return loader

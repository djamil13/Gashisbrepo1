import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T


class GasHisSDBDataset(Dataset):
    def __init__(self, data_dir="GasHisSDB/120", img_size=96, transform=None):
        self.data_dir = data_dir
        self.img_size = img_size
        self.samples = []
        
        normal_dir = os.path.join(data_dir, "Normal")
        abnormal_dir = os.path.join(data_dir, "Abnormal")
        
        if os.path.exists(normal_dir):
            for fname in os.listdir(normal_dir):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(normal_dir, fname), 0))
                
        if os.path.exists(abnormal_dir):
            for fname in os.listdir(abnormal_dir):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(abnormal_dir, fname), 1))
                
        if transform is None:
            self.transform = T.Compose([
                T.Resize((img_size, img_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
        else:
            self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


class FeatureDataset(Dataset):
    def __init__(self, features_path="cache/features_gashissdb.npy", labels_path="cache/labels_gashissdb.npy"):
        if os.path.exists(features_path) and os.path.exists(labels_path):
            self.features = np.load(features_path).astype(np.float32)
            self.labels = np.load(labels_path).astype(np.int64)
        else:
            self.features = np.zeros((100, 512), dtype=np.float32)
            self.labels = np.zeros((100,), dtype=np.int64)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return torch.from_numpy(self.features[idx]), self.labels[idx]


def get_dataset_by_name(name, data_dir, img_size=96, transform=None):
    name = name.lower()
    if name == "gashissdb":
        return GasHisSDBDataset(data_dir=data_dir, img_size=img_size, transform=transform)
    elif name == "bloodmnist":
        from src.dataset_bloodmnist import BloodMNISTDataset
        return BloodMNISTDataset(data_dir=data_dir, img_size=img_size, transform=transform)
    else:
        raise ValueError(f"Unknown dataset name: {name}")


def get_dataloaders(dataset_name="gashissdb", data_dir="GasHisSDB/120", batch_size=32, img_size=96, use_cache=True):
    dataset_name = dataset_name.lower()
    features_path = f"cache/features_{dataset_name}.npy"
    labels_path = f"cache/labels_{dataset_name}.npy"
    
    if use_cache and os.path.exists(features_path):
        dataset = FeatureDataset(features_path, labels_path)
    else:
        dataset = get_dataset_by_name(dataset_name, data_dir, img_size=img_size)
    
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    return loader


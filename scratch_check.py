import numpy as np
import torch
import os
import sys

# Load cache
features_path = "cache/features_gashissdb.npy"
labels_path = "cache/labels_gashissdb.npy"

if os.path.exists(features_path) and os.path.exists(labels_path):
    features = np.load(features_path)
    labels = np.load(labels_path)
    print("Features shape:", features.shape)
    print("Labels shape:", labels.shape)
    print("Class 0 count:", np.sum(labels == 0))
    print("Class 1 count:", np.sum(labels == 1))
else:
    print("Cache files not found!")

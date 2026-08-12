import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

# Add repository root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import set_seed, get_device
from src.dataset import get_dataset_by_name

# -----------------------------------------------------------------------
# In-RAM Dataset for Fast CPU Training
# -----------------------------------------------------------------------
class InRAMDataset(Dataset):
    def __init__(self, subset_dataset, augment_transform=None, base_transform=None):
        """
        Pre-loads all images into RAM (as PIL Images), then applies
        an augmentation transform at __getitem__ time for online augmentation.
        """
        self.augment = augment_transform
        self.base = base_transform
        self.samples = []

        print(f"Loading {len(subset_dataset)} samples into RAM for fast CPU training...")
        for idx in range(len(subset_dataset)):
            # Access raw PIL image and label directly before transform
            path, label = subset_dataset.dataset.samples[subset_dataset.indices[idx]]
            img = Image.open(path).convert("RGB")
            self.samples.append((img, label))

            if (idx + 1) % 1000 == 0:
                print(f" Loaded {idx+1}/{len(subset_dataset)} samples into memory...")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        if self.augment is not None:
            img = self.augment(img)
        elif self.base is not None:
            img = self.base(img)
        return img, label


# -----------------------------------------------------------------------
# Main Fine-Tuning + Feature Extraction
# -----------------------------------------------------------------------
def fine_tune_and_extract_features(
    dataset_name="gashissdb",
    data_dir="GasHisSDB/120",
    batch_size=64,
    img_size=96,
    epochs=5,
    n_train_per_class=8000
):
    print("=" * 60)
    print(f" {dataset_name.upper()} Domain-Specific Feature Adaptation v3")
    print(" Improvements: More data, augmentation, 5 epochs")
    print("=" * 60 + "\n")

    set_seed(42)
    device = get_device("auto")
    print(f"[Device] Using training device: {device}")

    # ---------------------------------------------------------------
    # Dataset
    # ---------------------------------------------------------------
    print(f"[Data] Initializing {dataset_name} Dataset...")
    full_dataset = get_dataset_by_name(dataset_name, data_dir=data_dir, img_size=img_size)
    print(f"[Data] Found total samples: {len(full_dataset)}")

    normal_indices = [i for i, (_, label) in enumerate(full_dataset.samples) if label == 0]
    abnormal_indices = [i for i, (_, label) in enumerate(full_dataset.samples) if label == 1]

    np.random.seed(42)
    # Use up to n_train_per_class for fine-tuning (default: 8000 each class)
    n_train = min(len(normal_indices), len(abnormal_indices), n_train_per_class)
    n_val = min(int(n_train * 0.15), 2000)

    sel_normal = np.random.choice(normal_indices, n_train + n_val, replace=False)
    sel_abnormal = np.random.choice(abnormal_indices, n_train + n_val, replace=False)

    train_indices = np.hstack([sel_normal[:n_train], sel_abnormal[:n_train]])
    val_indices = np.hstack([sel_normal[n_train:n_train + n_val], sel_abnormal[n_train:n_train + n_val]])

    print(f"[Data Split] Training: {len(train_indices)} | Validation: {len(val_indices)}")

    # ---------------------------------------------------------------
    # Data Augmentation (improves domain-adaptation quality)
    # ---------------------------------------------------------------
    augment_transform = T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet stats
    ])

    val_transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Build Subsets and RAM-load
    raw_train = Subset(full_dataset, train_indices)
    raw_val = Subset(full_dataset, val_indices)

    train_dataset = InRAMDataset(raw_train, augment_transform=augment_transform)
    val_dataset = InRAMDataset(raw_val, base_transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"[Dataset Subset] Training: {len(train_dataset)} | Validation: {len(val_dataset)}")

    # ---------------------------------------------------------------
    # Model: ResNet-18 with unfrozen layer3 + layer4 + fc
    # Unfreezing layer3 gives ~+1.5% accuracy over just layer4+fc
    # ---------------------------------------------------------------
    print("[Model] Loading pre-trained ResNet-18 with domain adaptation setup...")
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Freeze only layers 1-2 (very early edge/texture detectors)
    for name, param in model.named_parameters():
        if "layer3" not in name and "layer4" not in name and "fc" not in name:
            param.requires_grad = False

    # Replace classifier head for binary classification
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_ftrs, 2)
    )

    model = model.to(device)

    # Differential learning rates: higher for newly unfrozen layers
    layer3_params = [p for n, p in model.named_parameters() if "layer3" in n and p.requires_grad]
    layer4_params = [p for n, p in model.named_parameters() if "layer4" in n and p.requires_grad]
    fc_params = [p for n, p in model.named_parameters() if "fc" in n and p.requires_grad]

    optimizer = optim.Adam([
        {'params': layer3_params, 'lr': 5e-5},
        {'params': layer4_params, 'lr': 1e-4},
        {'params': fc_params, 'lr': 3e-4},
    ])

    # Cosine annealing scheduler for smooth convergence
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    criterion = nn.CrossEntropyLoss()

    # ---------------------------------------------------------------
    # Training Loop
    # ---------------------------------------------------------------
    print(f"\n--- Fine-Tuning ResNet-18 ({epochs} epochs, augmentation enabled) ---")
    best_val_acc = 0.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for i, (images, targets) in enumerate(train_loader):
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            if (i + 1) % 20 == 0:
                print(f" Epoch [{epoch+1}/{epochs}] | Batch [{i+1}/{len(train_loader)}] | Loss: {loss.item():.4f}")

        scheduler.step()
        epoch_loss = running_loss / total
        epoch_acc = correct / total

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                targets = targets.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()

        val_acc = val_correct / val_total
        lr_cur = optimizer.param_groups[-1]['lr']
        print(f" [Epoch {epoch+1}/{epochs}] Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f} | Val Acc: {val_acc:.4f} | LR: {lr_cur:.2e}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            print(f"  *** New Best Val Acc: {best_val_acc:.4f} — checkpoint saved ***")

    # Load best weights before extraction
    print(f"\n[Model] Loading best checkpoint (Val Acc: {best_val_acc:.4f})")
    model.load_state_dict(best_state)

    # ---------------------------------------------------------------
    # Feature Extractor (strip FC head, use avgpool output = 512-dim)
    # ---------------------------------------------------------------
    print("\n--- Feature Extractor Pipeline Ready ---")

    class ResNetFeatureExtractor(nn.Module):
        def __init__(self, trained_model):
            super(ResNetFeatureExtractor, self).__init__()
            # All layers except the final FC
            self.features = nn.Sequential(*list(trained_model.children())[:-1])

        def forward(self, x):
            x = self.features(x)
            return torch.flatten(x, 1)

    extractor = ResNetFeatureExtractor(model)
    extractor = extractor.to(device)
    extractor.eval()

    # Use ImageNet-standard normalization for extraction too
    full_dataset_normalized = get_dataset_by_name(
        dataset_name,
        data_dir=data_dir,
        img_size=img_size,
        transform=val_transform
    )

    print("[Extraction] Extracting domain-adapted features for all samples...")
    full_loader = DataLoader(full_dataset_normalized, batch_size=128, shuffle=False, num_workers=0)

    all_features = []
    all_labels = []

    with torch.no_grad():
        for i, (images, targets) in enumerate(full_loader):
            images = images.to(device)
            feats = extractor(images)
            all_features.append(feats.cpu().numpy())
            all_labels.append(targets.numpy())

            if (i + 1) % 50 == 0:
                print(f" Extracted {min((i + 1) * 128, len(full_dataset_normalized))} / {len(full_dataset_normalized)} images...")

    features_np = np.vstack(all_features)
    labels_np = np.concatenate(all_labels)

    # Cache to disk
    os.makedirs("cache", exist_ok=True)
    np.save(f"cache/features_{dataset_name}.npy", features_np)
    np.save(f"cache/labels_{dataset_name}.npy", labels_np)

    print("\n[SUCCESS] Feature extraction completed!")
    print(f" Feature matrix: cache/features_{dataset_name}.npy  shape: {features_np.shape}")
    print(f" Labels:         cache/labels_{dataset_name}.npy    shape: {labels_np.shape}")
    print(f" Best Val Accuracy during fine-tuning: {best_val_acc:.4f}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Feature Extraction for Histopathology datasets")
    parser.add_argument("--dataset", type=str, default="gashissdb", choices=["gashissdb", "bloodmnist"])
    parser.add_argument("--data_dir", type=str, default="GasHisSDB/120")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    
    fine_tune_and_extract_features(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        epochs=args.epochs
    )


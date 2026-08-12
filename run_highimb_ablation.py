import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import set_seed
from src.methods.attention_guided_gen import MinorityFeatureAttentionGenerator
from src.evaluation.ablation import FAGGNoAttention, _quick_train
from src.evaluation.quality_metrics import maximum_mean_discrepancy

def build_mlp():
    return MLPClassifier(
        hidden_layer_sizes=(512, 256, 128),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=512,
        learning_rate="adaptive",
        learning_rate_init=1e-3,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=42,
        verbose=False
    )

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load cache
    features_path = "cache/features_gashissdb.npy"
    labels_path = "cache/labels_gashissdb.npy"
    
    if not (os.path.exists(features_path) and os.path.exists(labels_path)):
        print("Error: Cache files not found!")
        return

    features = np.load(features_path)
    labels = np.load(labels_path)

    # Subsample to 24,000 Normal (Class 0) and 2,400 Abnormal (Class 1)
    idx_0 = np.where(labels == 0)[0]
    idx_1 = np.where(labels == 1)[0]

    np.random.seed(42)
    selected_idx_0 = np.random.choice(idx_0, 24000, replace=False)
    selected_idx_1 = np.random.choice(idx_1, 24000 // 10, replace=False)

    sub_idx = np.concatenate([selected_idx_0, selected_idx_1])
    np.random.shuffle(sub_idx)

    sub_features = features[sub_idx]
    sub_labels = labels[sub_idx]

    print(f"Subsampled Features Shape: {sub_features.shape}")
    print(f"Normal samples: {np.sum(sub_labels == 0)}, Abnormal samples: {np.sum(sub_labels == 1)}")

    input_dim = sub_features.shape[1]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = {
        "FAGG Full": {"f1": [], "auc": [], "mmd": []},
        "FAGG w/o Attention": {"f1": [], "auc": [], "mmd": []}
    }

    for fold, (train_idx, test_idx) in enumerate(skf.split(sub_features, sub_labels)):
        print(f"\nFold {fold+1}/5:")
        x_tr, y_tr = sub_features[train_idx], sub_labels[train_idx]
        x_te, y_te = sub_features[test_idx], sub_labels[test_idx]

        scaler = StandardScaler().fit(x_tr)
        x_min_tr = x_tr[y_tr == 1]
        n_gen = max(int(np.sum(y_tr == 0)) - int(np.sum(y_tr == 1)), 1)

        # 1. FAGG Full
        fagg_full = MinorityFeatureAttentionGenerator(input_dim=input_dim, latent_dim=256, noise_dim=64)
        _quick_train(fagg_full, x_min_tr, device, epochs=50, use_diversity=True, use_noise=True)
        syn_full = fagg_full.generate(n_gen, x_min_tr, device)

        # 2. FAGG w/o Attention
        fagg_no_attn = FAGGNoAttention(input_dim=input_dim, latent_dim=256, noise_dim=64)
        _quick_train(fagg_no_attn, x_min_tr, device, epochs=50, use_diversity=True, use_noise=True)
        syn_no_attn = fagg_no_attn.generate(n_gen, x_min_tr, device)

        for name, syn in [("FAGG Full", syn_full), ("FAGG w/o Attention", syn_no_attn)]:
            x_aug = np.vstack([x_tr, syn])
            y_aug = np.hstack([y_tr, np.ones(n_gen, dtype=int)])

            clf = build_mlp()
            clf.fit(scaler.transform(x_aug), y_aug)
            preds = clf.predict(scaler.transform(x_te))
            probs = clf.predict_proba(scaler.transform(x_te))[:, 1]

            f1 = f1_score(y_te, preds, zero_division=0)
            try:
                auc = roc_auc_score(y_te, probs)
            except Exception:
                auc = 0.5

            # Compute MMD on training set minority features
            mmd = maximum_mean_discrepancy(x_min_tr, syn, max_samples=1680)

            results[name]["f1"].append(f1)
            results[name]["auc"].append(auc)
            results[name]["mmd"].append(mmd)

            print(f"  {name} -> F1: {f1:.4f} | AUC: {auc:.4f} | MMD: {mmd:.4f}")

    print("\n--- Final Results (Mean +/- Std) ---")
    for name in results:
        f1_mean, f1_std = np.mean(results[name]["f1"]), np.std(results[name]["f1"])
        auc_mean, auc_std = np.mean(results[name]["auc"]), np.std(results[name]["auc"])
        mmd_mean, mmd_std = np.mean(results[name]["mmd"]), np.std(results[name]["mmd"])
        print(f"{name}:")
        print(f"  F1:  {f1_mean:.4f} +/- {f1_std:.4f}")
        print(f"  AUC: {auc_mean:.4f} +/- {auc_std:.4f}")
        print(f"  MMD: {mmd_mean:.4f} +/- {mmd_std:.4f}")

if __name__ == "__main__":
    main()

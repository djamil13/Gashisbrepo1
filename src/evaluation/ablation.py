"""
ablation.py
===========
Ablation study for the Feature Attention-Guided Generator (FAGG).

We ablate three components of FAGG to demonstrate each contributes
independently to downstream classification performance:

  Variant 1 — FAGG Full        : attention gate + noise injection + diversity loss
  Variant 2 — w/o Attention    : remove attention gate (x fed directly to encoder)
  Variant 3 — w/o Diversity    : set lambda_diversity = 0
  Variant 4 — w/o Noise        : disable Gaussian noise injection (zeros)

The ablation uses 3-fold stratified CV (faster than 5-fold) on a fixed random
split to isolate the effect of each component from random variation.

Results saved to: results/{dataset}/table6_ablation.csv
"""

import sys
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.methods.attention_guided_gen import MinorityFeatureAttentionGenerator


# -----------------------------------------------------------------------
# FAGG Variant Definitions
# -----------------------------------------------------------------------
class FAGGNoAttention(nn.Module):
    """FAGG without the attention gate — x fed directly to encoder."""

    def __init__(self, input_dim=512, latent_dim=256, noise_dim=64):
        super().__init__()
        self.noise_dim = noise_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Linear(512, latent_dim), nn.LayerNorm(latent_dim), nn.GELU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + noise_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Linear(512, 512), nn.GELU(),
            nn.Linear(512, input_dim)
        )

    def forward(self, x, add_noise=True):
        z = self.encoder(x)   # No attention weighting
        noise = torch.randn(z.size(0), self.noise_dim, device=x.device) if add_noise \
                else torch.zeros(z.size(0), self.noise_dim, device=x.device)
        return self.decoder(torch.cat([z, noise], dim=1)), torch.ones_like(x)

    @torch.no_grad()
    def generate(self, n_samples, minority_x, device):
        if not isinstance(minority_x, torch.Tensor):
            minority_x = torch.from_numpy(minority_x).float()
        minority_x = minority_x.to(device)
        self.eval()
        results, generated = [], 0
        while generated < n_samples:
            n_this = min(256, n_samples - generated)
            idx  = torch.randint(0, len(minority_x), (n_this,), device=device)
            syn, _ = self(minority_x[idx], add_noise=True)
            results.append(syn.cpu())
            generated += n_this
        return torch.cat(results)[:n_samples].numpy()


# -----------------------------------------------------------------------
# Quick Training Helper (3-fold ablation, fewer epochs)
# -----------------------------------------------------------------------
def _quick_train(model, x_minority, device, epochs=30, lr=1e-3,
                  use_diversity=True, use_noise=True):
    """Train a FAGG variant quickly on minority features for ablation."""
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    mse = nn.MSELoss()
    x_t = torch.from_numpy(x_minority).float().to(device)

    model.train()
    for ep in range(epochs):
        # Shuffle
        perm = torch.randperm(len(x_t))
        for start in range(0, len(x_t), 128):
            batch = x_t[perm[start:start + 128]]
            if len(batch) < 2:
                continue
            optimizer.zero_grad()
            synth, attn_w = model(batch, add_noise=use_noise)

            recon = mse(synth, batch)
            sparsity = 0.005 * attn_w.mean()

            if use_diversity and len(batch) > 1:
                pairwise = torch.cdist(synth, synth, p=2)
                mask = 1.0 - torch.eye(len(batch), device=device)
                div = -0.01 * (pairwise * mask).mean()
            else:
                div = torch.tensor(0.0, device=device)

            loss = recon + sparsity + div
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    return model


# -----------------------------------------------------------------------
# Main Ablation Runner
# -----------------------------------------------------------------------
def run_ablation(features: np.ndarray, labels: np.ndarray,
                 device: torch.device, dataset_name: str = "Dataset",
                 out_dir: str = "results", n_folds: int = 3,
                 ablation_epochs: int = 30) -> pd.DataFrame:
    """
    Run a 3-fold ablation study comparing FAGG variants.

    Args:
        features     : Full feature matrix [N, D]
        labels       : Class labels [N]
        device       : Torch device
        dataset_name : Label for logging
        out_dir      : Directory to save results CSV
        n_folds      : Number of CV folds (3 is sufficient for ablation)
        ablation_epochs : Training epochs for each variant (keep small ~30)

    Returns:
        DataFrame with mean F1 and AUC per variant.
    """
    print(f"\n{'=' * 56}")
    print(f" FAGG Ablation Study | Dataset: {dataset_name} | {n_folds}-Fold CV")
    print(f"{'=' * 56}")

    input_dim = features.shape[1]
    skf       = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    variants = {
        "FAGG Full"          : {"use_attn": True,  "use_div": True,  "use_noise": True },
        "FAGG w/o Attention" : {"use_attn": False, "use_div": True,  "use_noise": True },
        "FAGG w/o Diversity" : {"use_attn": True,  "use_div": False, "use_noise": True },
        "FAGG w/o Noise"     : {"use_attn": True,  "use_div": True,  "use_noise": False},
    }

    rows = []

    def build_mlp():
        return MLPClassifier(
            hidden_layer_sizes=(512, 256, 128), activation="relu", solver="adam",
            alpha=1e-4, batch_size=256, learning_rate="adaptive",
            learning_rate_init=1e-3, max_iter=200, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=10, random_state=42, verbose=False
        )

    for var_name, cfg in variants.items():
        print(f"\n  Variant: {var_name}")
        fold_f1, fold_auc = [], []

        for fold, (tr_idx, te_idx) in enumerate(skf.split(features, labels)):
            x_tr, y_tr = features[tr_idx], labels[tr_idx]
            x_te, y_te = features[te_idx], labels[te_idx]

            # Per-fold scaler (no leakage)
            scaler = StandardScaler().fit(x_tr)

            x_min_tr = x_tr[y_tr == 1]
            n_gen    = max(int(np.sum(y_tr == 0)) - int(np.sum(y_tr == 1)), 1)

            # Build and train variant
            if cfg["use_attn"]:
                model = MinorityFeatureAttentionGenerator(
                    input_dim=input_dim, latent_dim=256, noise_dim=64)
                _quick_train(model, x_min_tr, device,
                              epochs=ablation_epochs, use_diversity=cfg["use_div"],
                              use_noise=cfg["use_noise"])
            else:
                model = FAGGNoAttention(input_dim=input_dim, latent_dim=256, noise_dim=64)
                _quick_train(model, x_min_tr, device,
                              epochs=ablation_epochs, use_diversity=cfg["use_div"],
                              use_noise=cfg["use_noise"])

            syn = model.generate(n_gen, x_min_tr, device)

            x_aug = np.vstack([x_tr, syn])
            y_aug = np.hstack([y_tr, np.ones(n_gen, dtype=int)])

            clf = build_mlp()
            clf.fit(scaler.transform(x_aug), y_aug)
            preds = clf.predict(scaler.transform(x_te))
            probs = clf.predict_proba(scaler.transform(x_te))[:, 1]

            f1  = f1_score(y_te, preds, zero_division=0)
            try:
                auc = roc_auc_score(y_te, probs)
            except Exception:
                auc = 0.5

            fold_f1.append(f1)
            fold_auc.append(auc)
            print(f"    Fold {fold + 1}: F1={f1:.4f} | AUC={auc:.4f}")

        mean_f1  = float(np.mean(fold_f1))
        std_f1   = float(np.std(fold_f1))
        mean_auc = float(np.mean(fold_auc))
        std_auc  = float(np.std(fold_auc))
        rows.append({
            "Variant"  : var_name,
            "Dataset"  : dataset_name,
            "F1_Mean"  : round(mean_f1,  4),
            "F1_Std"   : round(std_f1,   4),
            "AUC_Mean" : round(mean_auc, 4),
            "AUC_Std"  : round(std_auc,  4),
        })
        print(f"    --> Mean F1: {mean_f1:.4f} +/- {std_f1:.4f} | "
              f"AUC: {mean_auc:.4f} +/- {std_auc:.4f}")

    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "table6_ablation.csv")
    df.to_csv(out_path, index=False)
    print(f"\n  Ablation saved to: {out_path}")
    return df

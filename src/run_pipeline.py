"""
run_pipeline.py
===============
Gastric Histopathology Generative Oversampling Benchmark
Dataset: GasHisSDB (binary: Normal=0, Abnormal=1)

Pipeline overview
-----------------
1.  Feature extraction  : Domain-adapted ResNet-18 features (512-dim, pre-cached).
2.  Generative training : Four oversampling strategies trained on the full dataset
                          (or minority only where appropriate):
                            (a) SMOTE              — interpolation baseline
                            (b) cVAE               — class-conditional VAE
                            (c) cGAN               — class-conditional GAN
                            (d) DDPM               — minority-trained diffusion model
                            (e) FAGG (Ours)        — Feature Attention-Guided Generator
3.  5-Fold Stratified CV: MLP and Random Forest classifiers evaluated on each
                          oversampled training set; test fold kept clean.
4.  Scalers             : StandardScaler fitted per-fold on training data only
                          (no leakage from test folds).
5.  Statistics          : Wilcoxon signed-rank test (correct for 5-fold CV)
                          comparing FAGG vs. each baseline over per-fold F1 scores.
"""

import os
import sys
import argparse
import yaml
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE

# Add repository root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import set_seed, get_device
from src.dataset import get_dataloaders
from src.models.vae import ConditionalVAE, train_cvae_chunked
from src.models.gan import ConditionalGenerator, ConditionalDiscriminator, train_cgan_chunked
from src.models.diffusion import DenoisingNet, DDPM, train_diffusion_chunked
from src.methods.attention_guided_gen import MinorityFeatureAttentionGenerator, train_minority_attention_chunked
from src.evaluation.quality_metrics import evaluate_generation_quality
from src.evaluation.ablation import run_ablation


# -----------------------------------------------------------------------
# Classifier Factories
# Primary:   MLP (512→256→128) — strong baseline for high-dim features
# Secondary: Random Forest     — classifier-agnostic robustness check
# Both are evaluated to demonstrate that improvements are not classifier-specific.
# -----------------------------------------------------------------------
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


def build_rf():
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )


# -----------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------
def evaluate_classifier(clf_factory, x_train, y_train, x_test, y_test, scaler):
    """Fit a classifier on scaled training features and return metrics + predictions."""
    x_tr_scaled = scaler.transform(x_train)
    x_te_scaled = scaler.transform(x_test)

    clf = clf_factory()
    clf.fit(x_tr_scaled, y_train)
    preds = clf.predict(x_te_scaled)

    # Probability estimates for AUC
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(x_te_scaled)[:, 1]
    else:
        probs = clf.decision_function(x_te_scaled)

    try:
        auc = roc_auc_score(y_test, probs)
    except Exception:
        auc = 0.5

    return {
        "Accuracy" : accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds, zero_division=0),
        "Recall"   : recall_score(y_test, preds, zero_division=0),
        "F1-Score" : f1_score(y_test, preds, zero_division=0),
        "AUC-ROC"  : auc
    }, preds


# -----------------------------------------------------------------------
# Statistical Significance: Wilcoxon Signed-Rank Test
# Correct procedure for 5-fold CV comparisons.
# Reference: Demšar (2006), "Statistical Comparisons of Classifiers over
#            Multiple Data Sets." JMLR 7.
# -----------------------------------------------------------------------
def wilcoxon_test(scores_a, scores_b):
    """
    Wilcoxon signed-rank test between two sequences of per-fold scores.
    H0: median difference == 0.
    Returns (statistic, p_value).
    """
    diff = np.array(scores_a) - np.array(scores_b)
    if np.all(diff == 0):
        return 0.0, 1.0
    try:
        stat, p = wilcoxon(scores_a, scores_b, alternative="two-sided", zero_method="wilcox")
    except Exception:
        stat, p = 0.0, 1.0
    return float(stat), float(p)


# -----------------------------------------------------------------------
# Synthetic Sample Generation Helpers
# -----------------------------------------------------------------------
def generate_synthetic(method, n_samples, target_class, device, **kwargs):
    """
    Wrapper for generating exactly n_samples synthetic minority features.
    Handles repeated calls for any method that produces variable-size output.
    No tiling / duplication of identical samples.
    """
    if method == "cvae":
        model = kwargs["model"]
        model.eval()
        with torch.no_grad():
            return model.generate(n_samples, target_class, device).cpu().numpy()

    elif method == "cgan":
        gen = kwargs["generator"]
        latent_dim = kwargs["latent_dim"]
        gen.eval()
        with torch.no_grad():
            z = torch.randn(n_samples, latent_dim, device=device)
            c = torch.full((n_samples,), target_class, dtype=torch.long, device=device)
            return gen(z, c).cpu().numpy()

    elif method == "ddpm":
        ddpm  = kwargs["ddpm"]
        denoising_net = kwargs["denoising_net"]
        input_dim = kwargs["input_dim"]
        ddpm.model = denoising_net
        ddpm.model.eval()
        return ddpm.generate(n_samples, input_dim, device).cpu().numpy()

    elif method == "fagg":
        gen       = kwargs["gen_model"]
        minority_x = kwargs["minority_x"]
        return gen.generate(n_samples, minority_x, device)

    else:
        raise ValueError(f"Unknown generation method: {method}")


# -----------------------------------------------------------------------
# Main Pipeline
# -----------------------------------------------------------------------
def run_pipeline(config_path="configs/experiment.yaml", dataset_name="gashissdb"):
    dataset_name = dataset_name.lower()
    print("=" * 60)
    print(f" Histopathology Generative Oversampling Benchmark v3 - Dataset: {dataset_name.upper()}")
    print(" Methods: SMOTE | cVAE | cGAN | DDPM | FAGG (Ours)")
    print(" Classifiers: MLP | Random Forest")
    print(" Evaluation: 5-Fold Stratified CV | Wilcoxon Significance Test")
    print(f" Config: {config_path}")
    print("=" * 60 + "\n")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    seed = cfg.get("seed", 42)
    set_seed(seed)

    device_setting = cfg.get("training", {}).get("device", "auto")
    device = get_device(device_setting)
    print(f"[Device] {device}\n")

    batch_size        = cfg.get("training", {}).get("batch_size", 512)
    chunk_epochs_glob = cfg.get("training", {}).get("chunk_epochs", 10)
    
    if dataset_name == "gashissdb":
        data_dir = cfg.get("data", {}).get("real_data_path", "GasHisSDB/120")
    else:
        data_dir = cfg.get("data", {}).get("bloodmnist_path", "data")
        
    img_size          = cfg.get("data", {}).get("img_size", 96)

    # -------- Load cached features --------
    print(f"[Data] Loading cached features for {dataset_name}...")
    dataloader = get_dataloaders(dataset_name=dataset_name, data_dir=data_dir, batch_size=batch_size,
                                  img_size=img_size, use_cache=True)
    dataset  = dataloader.dataset
    features = dataset.features if hasattr(dataset, "features") else None
    labels   = dataset.labels   if hasattr(dataset, "labels")   else None

    if features is None or len(features) == 0:
        print(f"[Error] No cached features for {dataset_name}. Run: python src/feature_extraction.py --dataset {dataset_name}")
        return

    input_dim     = features.shape[1]
    n_minority    = int(np.sum(labels == 1))
    n_majority    = int(np.sum(labels == 0))
    oversample_n  = n_majority - n_minority   # Exact number needed to balance

    print(f"[Dataset] Samples: {features.shape[0]} | Feature Dim: {input_dim}")
    print(f"[Classes] Majority (0): {n_majority} | Minority (1): {n_minority}")
    print(f"[Imbalance] Oversampling target: {oversample_n} synthetic minority samples per fold\n")

    methods_cfg = cfg.get("methods", {})

    # ==================================================================
    # GENERATIVE MODEL TRAINING
    # ==================================================================

    # ---- 1. Conditional VAE ----
    vae_cfg    = methods_cfg.get("vae", {})
    vae_epochs = vae_cfg.get("epochs", 50)
    vae_chunk  = vae_cfg.get("chunk_epochs", chunk_epochs_glob)
    vae_latent = vae_cfg.get("latent_dim", 128)
    vae_lr     = float(vae_cfg.get("lr", 1e-3))

    print(f"--- [1/4] cVAE Training ({vae_epochs} epochs) ---")
    cvae_model = ConditionalVAE(input_dim=input_dim, latent_dim=vae_latent, n_classes=2)
    cvae_model, _ = train_cvae_chunked(
        model=cvae_model, dataloader=dataloader,
        total_epochs=vae_epochs, chunk_epochs=vae_chunk,
        lr=vae_lr, device=device, resume=True
    )

    # ---- 2. Conditional GAN ----
    gan_cfg    = methods_cfg.get("gan", {})
    gan_epochs = gan_cfg.get("epochs", 50)
    gan_chunk  = gan_cfg.get("chunk_epochs", chunk_epochs_glob)
    gan_latent = gan_cfg.get("latent_dim", 100)
    gan_lr     = float(gan_cfg.get("lr", 2e-4))

    print(f"\n--- [2/4] cGAN Training ({gan_epochs} epochs) ---")
    c_generator   = ConditionalGenerator(latent_dim=gan_latent, output_dim=input_dim, n_classes=2)
    c_discriminator = ConditionalDiscriminator(input_dim=input_dim, n_classes=2)
    c_generator, c_discriminator, _, _ = train_cgan_chunked(
        generator=c_generator, discriminator=c_discriminator,
        dataloader=dataloader, latent_dim=gan_latent,
        total_epochs=gan_epochs, chunk_epochs=gan_chunk,
        lr=gan_lr, device=device, resume=True
    )

    # ---- 3. DDPM (minority-only) ----
    diff_cfg    = methods_cfg.get("diffusion", {})
    diff_epochs = diff_cfg.get("epochs", 50)
    diff_chunk  = diff_cfg.get("chunk_epochs", chunk_epochs_glob)
    timesteps   = diff_cfg.get("timesteps", 200)
    diff_lr     = float(diff_cfg.get("lr", 1e-4))

    print(f"\n--- [3/4] DDPM Training ({diff_epochs} epochs, minority only) ---")
    denoising_net = DenoisingNet(feature_dim=input_dim, hidden_dim=512, timesteps=timesteps)
    ddpm          = DDPM(model=denoising_net, timesteps=timesteps)
    denoising_net, _ = train_diffusion_chunked(
        denoising_net=denoising_net, ddpm=ddpm,
        dataloader=dataloader, total_epochs=diff_epochs,
        chunk_epochs=diff_chunk, lr=diff_lr,
        device=device, resume=True, minority_class=1
    )

    # ---- 4. Feature Attention-Guided Generator (FAGG — Ours) ----
    print(f"\n--- [4/4] FAGG Training (50 epochs, minority only) ---")
    fagg_model = MinorityFeatureAttentionGenerator(
        input_dim=input_dim, latent_dim=256, noise_dim=64
    )
    fagg_model, _ = train_minority_attention_chunked(
        gen_model=fagg_model, dataloader=dataloader,
        total_epochs=50, chunk_epochs=10,
        lr=1e-3, device=device, resume=True, minority_class=1
    )

    # ==================================================================
    # DOWNSTREAM BENCHMARKING — 5-Fold Stratified CV
    # Scaler fitted on training fold only (no test-fold leakage).
    # ==================================================================
    print(f"\n{'=' * 60}")
    print(f" Downstream Benchmarking - 5-Fold Stratified CV")
    print(f" Classifiers: MLP(512->256->128) | RandomForest(300 trees)")
    print(f"{'=' * 60}")

    skf     = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    results = []      # All per-fold metric rows

    # Per-fold F1 tracking for Wilcoxon test (MLP results)
    fold_f1 = {
        "SMOTE"   : [],
        "cVAE"    : [],
        "cGAN"    : [],
        "DDPM"    : [],
        "FAGG"    : [],
        "Baseline": []
    }

    # Tracking generated samples to evaluate quality (MMD)
    collected_synthetics = {
        "cVAE": [],
        "cGAN": [],
        "DDPM": [],
        "FAGG": []
    }

    for fold, (train_idx, test_idx) in enumerate(skf.split(features, labels)):
        print(f"\n  [Fold {fold + 1}/5]  Train: {len(train_idx)}  |  Test: {len(test_idx)}")

        x_tr, y_tr = features[train_idx], labels[train_idx]
        x_te, y_te = features[test_idx],  labels[test_idx]

        # Per-fold scaler — fitted on training fold only
        fold_scaler = StandardScaler().fit(x_tr)

        # Minority features in this training fold (used by FAGG and for reference)
        min_mask  = (y_tr == 1)
        x_min_tr  = x_tr[min_mask]
        # Exact count to fully balance the fold
        n_to_gen  = int(np.sum(y_tr == 0)) - int(np.sum(y_tr == 1))
        n_to_gen  = max(n_to_gen, 1)

        # Generate synthetic samples for this fold
        syn_vae  = generate_synthetic("cvae", n_to_gen, target_class=1, device=device, model=cvae_model)
        syn_gan  = generate_synthetic("cgan", n_to_gen, target_class=1, device=device, generator=c_generator, latent_dim=gan_latent)
        syn_ddpm = generate_synthetic("ddpm", n_to_gen, target_class=1, device=device, ddpm=ddpm, denoising_net=denoising_net, input_dim=input_dim)
        syn_fagg = generate_synthetic("fagg", n_to_gen, target_class=1, device=device, gen_model=fagg_model, minority_x=x_min_tr)

        # Collect for MMD quality evaluation
        collected_synthetics["cVAE"].append(syn_vae)
        collected_synthetics["cGAN"].append(syn_gan)
        collected_synthetics["DDPM"].append(syn_ddpm)
        collected_synthetics["FAGG"].append(syn_fagg)

        classifiers = [("MLP", build_mlp), ("RF", build_rf)]

        for clf_name, clf_factory in classifiers:

            # ---- A. Baseline (no oversampling) ----
            base_m, _ = evaluate_classifier(clf_factory, x_tr, y_tr, x_te, y_te, fold_scaler)
            base_m.update({"Fold": fold + 1, "Method": "Baseline", "Classifier": clf_name})
            results.append(base_m)

            # ---- B. SMOTE ----
            try:
                smote     = SMOTE(k_neighbors=5, random_state=seed)
                x_sm, y_sm = smote.fit_resample(x_tr, y_tr)
                smote_m, _ = evaluate_classifier(clf_factory, x_sm, y_sm, x_te, y_te, fold_scaler)
            except Exception as e:
                print(f"    [SMOTE Error] {e}. Using baseline.")
                smote_m = dict(base_m)
            smote_m.update({"Fold": fold + 1, "Method": "SMOTE", "Classifier": clf_name})
            results.append(smote_m)

            # ---- C. cVAE ----
            x_vae    = np.vstack([x_tr, syn_vae])
            y_vae    = np.hstack([y_tr, np.ones(n_to_gen, dtype=int)])
            vae_m, _ = evaluate_classifier(clf_factory, x_vae, y_vae, x_te, y_te, fold_scaler)
            vae_m.update({"Fold": fold + 1, "Method": "cVAE", "Classifier": clf_name})
            results.append(vae_m)

            # ---- D. cGAN ----
            x_gan    = np.vstack([x_tr, syn_gan])
            y_gan    = np.hstack([y_tr, np.ones(n_to_gen, dtype=int)])
            gan_m, _ = evaluate_classifier(clf_factory, x_gan, y_gan, x_te, y_te, fold_scaler)
            gan_m.update({"Fold": fold + 1, "Method": "cGAN", "Classifier": clf_name})
            results.append(gan_m)

            # ---- E. DDPM ----
            x_ddpm    = np.vstack([x_tr, syn_ddpm])
            y_ddpm    = np.hstack([y_tr, np.ones(n_to_gen, dtype=int)])
            ddpm_m, _ = evaluate_classifier(clf_factory, x_ddpm, y_ddpm, x_te, y_te, fold_scaler)
            ddpm_m.update({"Fold": fold + 1, "Method": "DDPM", "Classifier": clf_name})
            results.append(ddpm_m)

            # ---- F. FAGG (Ours) ----
            x_fagg    = np.vstack([x_tr, syn_fagg])
            y_fagg    = np.hstack([y_tr, np.ones(n_to_gen, dtype=int)])
            fagg_m, _ = evaluate_classifier(clf_factory, x_fagg, y_fagg, x_te, y_te, fold_scaler)
            fagg_m.update({"Fold": fold + 1, "Method": "FAGG (Ours)", "Classifier": clf_name})
            results.append(fagg_m)

            # Track per-fold F1 for Wilcoxon (MLP only)
            if clf_name == "MLP":
                fold_f1["Baseline"].append(base_m["F1-Score"])
                fold_f1["SMOTE"].append(smote_m["F1-Score"])
                fold_f1["cVAE"].append(vae_m["F1-Score"])
                fold_f1["cGAN"].append(gan_m["F1-Score"])
                fold_f1["DDPM"].append(ddpm_m["F1-Score"])
                fold_f1["FAGG"].append(fagg_m["F1-Score"])

                print(f"    [{clf_name}] FAGG-> Acc: {fagg_m['Accuracy']:.4f} | "
                      f"F1: {fagg_m['F1-Score']:.4f} | AUC: {fagg_m['AUC-ROC']:.4f}")

    # ==================================================================
    # RESULTS — Mean ± Std over 5 Folds
    # ==================================================================
    df_res = pd.DataFrame(results)
    
    # Create dataset-specific subfolder in results/
    res_dir = os.path.join("results", dataset_name)
    os.makedirs(res_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f" Results Summary - Mean +/- Std (5-Fold) - MLP Classifier ({dataset_name.upper()})")
    print(f"{'=' * 60}")

    mlp_res = df_res[df_res["Classifier"] == "MLP"]
    summary = (mlp_res.groupby("Method")[["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]]
                .agg(["mean", "std"]).reset_index())

    for _, row in summary.iterrows():
        m = row["Method"]
        print(f"\n  {m}")
        for metric in ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]:
            print(f"    {metric:10s}: {row[metric]['mean']:.4f} +/- {row[metric]['std']:.4f}")

    # Save full and flat results inside dataset subdirectory
    df_res.to_csv(os.path.join(res_dir, "table3_per_fold_results.csv"), index=False)

    flat_mlp = mlp_res.groupby("Method")[["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]].mean().reset_index()
    flat_mlp.to_csv(os.path.join(res_dir, "table3_attention_ablation.csv"), index=False)
    print(f"\n  Saved -> {res_dir}/table3_per_fold_results.csv")
    print(f"  Saved -> {res_dir}/table3_attention_ablation.csv")

    # Also save RF results
    rf_res  = df_res[df_res["Classifier"] == "RF"]
    flat_rf = rf_res.groupby("Method")[["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]].mean().reset_index()
    flat_rf.to_csv(os.path.join(res_dir, "table3_rf_results.csv"), index=False)
    print(f"  Saved -> {res_dir}/table3_rf_results.csv")

    # ==================================================================
    # STATISTICAL SIGNIFICANCE — Wilcoxon Signed-Rank Test
    # ==================================================================
    print(f"\n{'=' * 60}")
    print(" Statistical Significance - Wilcoxon Signed-Rank Test (MLP F1)")
    print(" H0: no difference in median F1 between FAGG and comparison method")
    print(f"{'=' * 60}")

    sig_rows = []
    fagg_f1  = fold_f1["FAGG"]
    for method_name in ["Baseline", "SMOTE", "cVAE", "cGAN", "DDPM"]:
        stat, p = wilcoxon_test(fagg_f1, fold_f1[method_name])
        sig      = "Significant (p<0.05)" if p < 0.05 else "Not significant"
        print(f"  FAGG vs {method_name:8s} | W={stat:.2f}  p={p:.4f}  [{sig}]")
        sig_rows.append({
            "Comparison"         : f"FAGG vs {method_name}",
            "Wilcoxon_W"         : round(stat, 4),
            "P-Value"            : round(p, 6),
            "Significant (p<0.05)": p < 0.05
        })

    pd.DataFrame(sig_rows).to_csv(os.path.join(res_dir, "table4_wilcoxon_significance.csv"), index=False)
    print(f"\n  Saved -> {res_dir}/table4_wilcoxon_significance.csv")

    # ==================================================================
    # QUALITY METRICS — Maximum Mean Discrepancy (MMD)
    # ==================================================================
    real_minority = features[labels == 1]
    synthetic_eval = {m: np.vstack(collected_synthetics[m]) for m in collected_synthetics}
    mmd_scores = evaluate_generation_quality(real_minority, synthetic_eval, dataset_name=dataset_name)
    
    # Save MMD scores
    mmd_df = pd.DataFrame([{"Method": m, "MMD": mmd_scores[m]} for m in mmd_scores])
    mmd_df.to_csv(os.path.join(res_dir, "table5_mmd_quality.csv"), index=False)
    print(f"  Saved MMD Table -> {res_dir}/table5_mmd_quality.csv")

    # ==================================================================
    # ABLATION STUDY
    # ==================================================================
    run_ablation(features, labels, device, dataset_name=dataset_name, out_dir=res_dir)

    print(f"\n{'=' * 60}")
    print(f" Pipeline complete for {dataset_name.upper()}. All results saved to {res_dir}/")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gastric/Breast Generative Benchmark v3")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--dataset", type=str, default="gashissdb", choices=["gashissdb", "bloodmnist"])
    args = parser.parse_args()
    run_pipeline(config_path=args.config, dataset_name=args.dataset)

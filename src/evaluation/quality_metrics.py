"""
quality_metrics.py
==================
Sample quality evaluation for generative oversampling methods.

We use Maximum Mean Discrepancy (MMD) in the ResNet-18 feature space as the
quality metric. MMD measures the distance between two distributions by comparing
their kernel embeddings — lower MMD means synthetic samples are statistically
closer to real minority-class samples.

Why MMD over FID?
  FID requires an Inception-v3 network and pixel-level images. Since our pipeline
  operates on pre-extracted 512-dim ResNet-18 features, MMD is both more
  appropriate and computationally lighter (no extra network required).

Reference:
  Gretton et al. (2012). "A Kernel Two-Sample Test." JMLR 13.
  Borji (2022). "Pros and Cons of GAN Evaluation Measures." CVIU.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler


# -----------------------------------------------------------------------
# RBF Kernel MMD (Unbiased Estimator)
# -----------------------------------------------------------------------
def _rbf_kernel(X, Y, gamma=None):
    """
    Compute the RBF (Gaussian) kernel matrix between X and Y.
    gamma = 1 / (2 * sigma^2). Defaults to 1 / n_features (median heuristic).
    """
    if gamma is None:
        gamma = 1.0 / X.shape[1]
    # ||x-y||^2 = ||x||^2 + ||y||^2 - 2 x^T y
    XX = np.sum(X ** 2, axis=1, keepdims=True)
    YY = np.sum(Y ** 2, axis=1, keepdims=True)
    dist = XX + YY.T - 2.0 * X @ Y.T
    return np.exp(-gamma * dist)


def maximum_mean_discrepancy(real: np.ndarray, synthetic: np.ndarray,
                              gamma: float = None, max_samples: int = 1000) -> float:
    """
    Compute the unbiased Maximum Mean Discrepancy (MMD) between real and
    synthetic feature distributions using an RBF kernel.

    Lower MMD → synthetic samples are statistically closer to real samples.

    Args:
        real       : Real minority-class features  [N, D]
        synthetic  : Synthetic features            [M, D]
        gamma      : RBF bandwidth (None = median heuristic 1/D)
        max_samples: Subsample cap for speed (default 1000)

    Returns:
        mmd_score  : Scalar MMD value (non-negative).
    """
    # Subsample for speed
    if len(real) > max_samples:
        idx  = np.random.choice(len(real), max_samples, replace=False)
        real = real[idx]
    if len(synthetic) > max_samples:
        idx       = np.random.choice(len(synthetic), max_samples, replace=False)
        synthetic = synthetic[idx]

    # Standardise jointly (same scaler for fair comparison)
    scaler    = StandardScaler()
    combined  = np.vstack([real, synthetic])
    combined  = scaler.fit_transform(combined)
    real      = combined[:len(real)]
    synthetic = combined[len(real):]

    K_rr = _rbf_kernel(real,      real,      gamma)
    K_ss = _rbf_kernel(synthetic, synthetic, gamma)
    K_rs = _rbf_kernel(real,      synthetic, gamma)

    n = len(real)
    m = len(synthetic)

    # Unbiased MMD^2 estimator
    # Exclude diagonal terms for K_rr and K_ss
    np.fill_diagonal(K_rr, 0.0)
    np.fill_diagonal(K_ss, 0.0)

    mmd2 = (K_rr.sum() / (n * (n - 1))
            + K_ss.sum() / (m * (m - 1))
            - 2.0 * K_rs.mean())

    return float(max(mmd2, 0.0))   # Clamp to non-negative (unbiased estimator can be slightly negative)


# -----------------------------------------------------------------------
# Evaluate All Methods
# -----------------------------------------------------------------------
def evaluate_generation_quality(real_minority_features: np.ndarray,
                                  synthetic_dict: dict,
                                  dataset_name: str = "Dataset") -> dict:
    """
    Compute MMD between real minority features and synthetic samples
    from each generative method.

    Args:
        real_minority_features : Real Abnormal/Benign features  [N, D]
        synthetic_dict         : {method_name: synthetic_features [M, D]}
        dataset_name           : Label for logging

    Returns:
        Dict {method_name: mmd_score}
    """
    print(f"\n[MMD Quality Evaluation] Dataset: {dataset_name}")
    print(f"  Real minority samples : {len(real_minority_features)}")
    results = {}
    for method_name, syn in synthetic_dict.items():
        score = maximum_mean_discrepancy(real_minority_features, syn)
        results[method_name] = score
        quality = "Excellent" if score < 0.01 else "Good" if score < 0.05 else "Fair" if score < 0.15 else "Poor"
        print(f"  {method_name:30s}: MMD = {score:.6f}  [{quality}]")
    return results


# -----------------------------------------------------------------------
# Multi-dataset MMD Table Builder
# -----------------------------------------------------------------------
def build_mmd_table(results_per_dataset: dict) -> "pd.DataFrame":
    """
    Merge MMD results from multiple datasets into a single DataFrame.

    Args:
        results_per_dataset: {dataset_name: {method_name: mmd_score}}

    Returns:
        DataFrame with columns [Method, dataset1_MMD, dataset2_MMD, ...]
    """
    import pandas as pd
    rows = {}
    for dataset_name, method_scores in results_per_dataset.items():
        for method, score in method_scores.items():
            if method not in rows:
                rows[method] = {"Method": method}
            rows[method][f"{dataset_name}_MMD"] = round(score, 6)
    return pd.DataFrame(list(rows.values()))

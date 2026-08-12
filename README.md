# Feature Attention-Guided Generative Oversampling for Gastric Histopathology Classification

This repository implements and benchmarks five minority-class oversampling strategies for binary classification of gastric histopathology patches (GasHisSDB dataset), with a novel **Feature Attention-Guided Generator (FAGG)** as the primary contribution.

## Novel Contribution

**FAGG (Feature Attention-Guided Generator)** addresses two fundamental limitations of standard generative oversampling:

1. **Feature relevance**: A learned SE-Net-style attention gate (Hu et al., 2018) selectively amplifies discriminative ResNet-18 feature dimensions, ensuring generated samples retain pathologically meaningful structure.
2. **Sample diversity**: Gaussian noise injection in the latent space and an explicit pairwise diversity loss prevent mode collapse, producing diverse and realistic synthetic minority-class samples.

Unlike prior methods, FAGG is trained **exclusively on minority-class (Abnormal) samples**, confining the generative manifold to the pathological feature distribution.

## Compared Methods

| Method | Type | Class-Conditional |
|---|---|---|
| Baseline | None (unbalanced) | — |
| SMOTE | Interpolation | ✗ |
| cVAE | Deep generative | ✓ |
| cGAN | Adversarial | ✓ |
| DDPM | Diffusion | ✓ (minority-only) |
| **FAGG (Ours)** | Attention-guided | ✓ (minority-only) |

## Hardware Support

The codebase uses `device: auto` to automatically select available hardware.
- **Windows (AMD GPU)**: Install `torch-directml` via `pip install torch-directml`.
- **NVIDIA GPU**: Use the standard CUDA PyTorch build.
- **CPU Fallback**: Automatic if no GPU is detected.

## Directory Structure

```
configs/          Pipeline configuration files
data/             Dataset setup scripts
src/
  dataset.py      GasHisSDB dataset loader + FeatureDataset
  feature_extraction.py  Domain-adapted ResNet-18 feature extraction
  models/
    vae.py        Conditional VAE (cVAE)
    gan.py        Conditional GAN (cGAN)
    diffusion.py  DDPM (minority-trained) with p_sample inference
  methods/
    attention_guided_gen.py  FAGG — novel contribution
  run_pipeline.py Full benchmark pipeline (5-fold CV, Wilcoxon test)
results/          Auto-generated tables and figures
tests/            Smoke tests and leakage assertions
```

## Usage

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Data Setup
Update `data.real_data_path` in `configs/experiment.yaml` to point to your local GasHisSDB clone:
```yaml
data:
  real_data_path: "path/to/GasHisSDB/120"
```

### Step 3: Feature Extraction (Run Once)
Fine-tunes ResNet-18 on GasHisSDB and caches 512-dim domain-adapted features.
```bash
python src/feature_extraction.py
```

### Step 4: Smoke Test
Validates the pipeline end-to-end on synthetic data without requiring the full dataset.
```bash
pytest tests/test_pipeline_smoke.py
```

### Step 5: Full Benchmark Run
Trains all generative models and evaluates with 5-fold stratified CV.
```bash
python src/run_pipeline.py --config configs/experiment.yaml
```

## Evaluation Protocol

- **Cross-validation**: 5-fold stratified (sklearn `StratifiedKFold`, `random_state=42`)
- **Classifiers**: MLP (512→256→128, ReLU, Adam) and Random Forest (300 trees, balanced weights)
- **Per-fold scaler**: `StandardScaler` fitted on training fold only — no test-fold leakage
- **Oversampling**: Exact class balance per fold (majority − minority synthetic samples)
- **Metrics**: Accuracy, Precision, Recall, F1-Score, AUC-ROC (mean ± std over 5 folds)
- **Significance**: Wilcoxon signed-rank test on per-fold F1 (Demšar, 2006)

## Output Files

| File | Contents |
|---|---|
| `results/table3_attention_ablation.csv` | Mean metrics per method (MLP) |
| `results/table3_per_fold_results.csv` | Per-fold metrics, all methods & classifiers |
| `results/table3_rf_results.csv` | Mean metrics per method (Random Forest) |
| `results/table4_wilcoxon_significance.csv` | FAGG vs each baseline Wilcoxon p-values |

## References

- Ho et al. (2020). *Denoising Diffusion Probabilistic Models.* NeurIPS.
- Hu et al. (2018). *Squeeze-and-Excitation Networks.* CVPR.
- Mirza & Osindero (2014). *Conditional Generative Adversarial Nets.* arXiv.
- Sohn et al. (2015). *Learning Structured Output Representation using Deep Conditional Generative Models.* NeurIPS.
- Demšar (2006). *Statistical Comparisons of Classifiers over Multiple Data Sets.* JMLR.
- Chawla et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR.

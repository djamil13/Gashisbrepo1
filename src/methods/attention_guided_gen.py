import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from src.utils import save_chunk_checkpoint, load_latest_chunk_checkpoint


class MinorityFeatureAttentionGenerator(nn.Module):
    """
    Feature Attention-Guided Generator (FAGG) for minority-class oversampling.

    This model constitutes the novel contribution of this work. It addresses two
    fundamental limitations of standard generative oversampling:
      (1) Mode coverage: Standard autoencoders tend to average feature distributions,
          producing blurry, undiscriminating synthetic samples.
      (2) Feature relevance: Not all extracted ResNet-18 feature dimensions carry
          equal discriminative weight for pathological classification.

    Architecture:
    ┌─────────────┐     ┌──────────────────┐     ┌──────────────────┐
    │  Input x    │────▶│  Attention Gate   │     │  Generator Net   │
    │ (minority)  │     │  (sigmoid, 2L)    │     │  (MLP+LayerNorm) │
    └─────────────┘     └────────┬─────────┘     └────────┬─────────┘
                                 │ attention weights α       │
                                 ▼                          │
                         x' = x ⊙ α  ─────── encoder ────▶ z + ε_noise ─▶ synthetic
                                                            ↑
                                                     Gaussian noise ε
                                                     (diversity injection)

    Attention gate:   Learns a soft per-dimension importance mask α ∈ (0,1)^d.
                      Amplifies clinically discriminative feature dimensions
                      (analogous to channel attention in SE-Net; Hu et al., 2018).
    Noise injection:  Gaussian noise added in latent space ensures diverse
                      synthetic samples and prevents mode collapse.
    Diversity loss:   Explicitly maximises pairwise distance among synthetic
                      samples within each mini-batch.

    Training policy:  ONLY minority-class (Abnormal) samples are used for
                      training. This confines the learned manifold to the
                      pathological feature space.
    """

    def __init__(self, input_dim=512, latent_dim=256, noise_dim=64):
        super(MinorityFeatureAttentionGenerator, self).__init__()
        self.noise_dim = noise_dim

        # ---- Channel Attention Gate ----
        # SE-Net style: squeeze-and-excitation over feature dimensions
        self.attn_gate = nn.Sequential(
            nn.Linear(input_dim, input_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(input_dim // 4, input_dim),
            nn.Sigmoid()          # Soft mask α ∈ (0,1)^d
        )

        # ---- Encoder: project attention-weighted features to latent space ----
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU()
        )

        # ---- Decoder: generate synthetic features from latent + noise ----
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + noise_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, input_dim)
        )

    def forward(self, x, add_noise=True):
        """
        Args:
            x         : Minority-class feature vectors  [B, input_dim]
            add_noise : If True, inject Gaussian noise for diverse synthesis.
        Returns:
            synthetic : Synthesised feature vectors     [B, input_dim]
            attn_w    : Attention weights               [B, input_dim]
        """
        # 1. Compute attention mask
        attn_w  = self.attn_gate(x)
        guided  = x * attn_w        # Amplify discriminative features

        # 2. Encode to latent space
        z = self.encoder(guided)

        # 3. Inject stochastic noise for diversity
        if add_noise:
            noise = torch.randn(z.size(0), self.noise_dim, device=x.device)
        else:
            noise = torch.zeros(z.size(0), self.noise_dim, device=x.device)
        z_noisy = torch.cat([z, noise], dim=1)

        # 4. Decode
        synthetic = self.decoder(z_noisy)
        return synthetic, attn_w

    @torch.no_grad()
    def generate(self, n_samples, minority_x, device):
        """
        Generate n_samples synthetic minority features.
        Samples are drawn by randomly selecting seed vectors from minority_x
        and passing them through the generator with noise injection.

        Args:
            n_samples  : Number of synthetic samples to generate.
            minority_x : Reference minority features (numpy array or tensor).
            device     : Torch device.
        Returns:
            Numpy array of shape [n_samples, feature_dim].
        """
        if not isinstance(minority_x, torch.Tensor):
            minority_x = torch.from_numpy(minority_x).float()
        minority_x = minority_x.to(device)

        self.eval()
        results = []
        batch_size = 256
        generated  = 0
        while generated < n_samples:
            n_this = min(batch_size, n_samples - generated)
            # Sample seed vectors randomly (with replacement) from minority pool
            idx  = torch.randint(0, len(minority_x), (n_this,), device=device)
            seed = minority_x[idx]
            syn, _ = self(seed, add_noise=True)
            results.append(syn.cpu())
            generated += n_this

        return torch.cat(results, dim=0)[:n_samples].numpy()


def train_minority_attention_chunked(gen_model, dataloader, total_epochs=50, chunk_epochs=10,
                                      lr=1e-3, device=torch.device('cpu'), resume=True,
                                      minority_class=1):
    """
    Train the Feature Attention-Guided Generator (FAGG) on minority class only.

    Loss = reconstruction_loss + λ_sparsity * attention_sparsity + λ_div * diversity_loss

    reconstruction_loss : MSE between synthetic and real minority features.
                          Ensures the generator stays within the minority manifold.
    attention_sparsity  : L1 regularization on attention weights encourages
                          selective (sparse) feature activation.
    diversity_loss      : Maximises mean pairwise L2 distance among synthetic
                          samples within each batch, preventing mode collapse.
    """
    gen_model = gen_model.to(device)
    optimizer = optim.AdamW(gen_model.parameters(), lr=lr, weight_decay=1e-4)
    # Cosine annealing: smooth LR decay across full training
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-5)
    mse_loss  = nn.MSELoss()

    start_epoch  = 0
    loss_history = []

    if resume:
        ckpt = load_latest_chunk_checkpoint("attention_guided")
        if ckpt is not None:
            try:
                gen_model.load_state_dict(ckpt["model_state"])
                optimizer.load_state_dict(ckpt["optimizer_state"])
                start_epoch  = ckpt["current_epoch"]
                loss_history = ckpt.get("loss_history", [])
                print(f" [FAGG RESUMED] Epoch {start_epoch + 1}/{total_epochs}")
            except Exception as e:
                print(f" [WARNING] Incompatible FAGG checkpoint ({e}). Starting fresh.")
                start_epoch = 0

    if start_epoch >= total_epochs:
        print(f" [FAGG COMPLETED] Already trained for {total_epochs} epochs.")
        return gen_model, loss_history

    print(f"\n{'=' * 56}")
    print(f" Starting FAGG Training (minority class={minority_class} only)")
    print(f" Epochs: {start_epoch} → {total_epochs} | Chunk: {chunk_epochs}")
    print(f"{'=' * 56}")

    # Loss weights
    lambda_sparsity = 0.005
    lambda_diversity = 0.01

    current_epoch = start_epoch
    chunk_num     = (current_epoch // chunk_epochs) + 1

    while current_epoch < total_epochs:
        chunk_target = min(current_epoch + chunk_epochs, total_epochs)
        print(f"\n>>> FAGG Chunk {chunk_num}: Epochs {current_epoch + 1} → {chunk_target}...")

        epoch_losses = []
        gen_model.train()

        for ep in range(current_epoch, chunk_target):
            total_loss, count = 0.0, 0

            for batch in dataloader:
                x = batch[0] if isinstance(batch, (tuple, list)) else batch
                c = batch[1] if isinstance(batch, (tuple, list)) else None
                x = x.to(device).float()
                if x.dim() > 2:
                    x = x.view(x.size(0), -1)

                # ---- Filter minority class only ----
                if c is not None:
                    c    = c.to(device)
                    mask = (c == minority_class)
                    if mask.sum() < 2:   # Need ≥2 for diversity loss
                        continue
                    x = x[mask]

                if x.size(0) < 2:
                    continue

                optimizer.zero_grad()
                synth_x, attn_w = gen_model(x, add_noise=True)

                # 1. Reconstruction loss: synthetic must resemble real minority features
                recon_loss = mse_loss(synth_x, x)

                # 2. Attention sparsity: L1 encourages selective attention gates
                sparsity_loss = lambda_sparsity * attn_w.mean()

                # 3. Diversity loss: push synthetic samples apart in feature space
                pairwise = torch.cdist(synth_x, synth_x, p=2)   # [B, B]
                mask_off = 1.0 - torch.eye(x.size(0), device=device)
                div_loss = -lambda_diversity * (pairwise * mask_off).mean()

                loss = recon_loss + sparsity_loss + div_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(gen_model.parameters(), max_norm=5.0)
                optimizer.step()

                total_loss += loss.item()
                count      += x.size(0)

            if count == 0:
                continue
            avg_loss = total_loss / count
            epoch_losses.append(avg_loss)
            loss_history.append(avg_loss)

        scheduler.step()

        if not epoch_losses:
            current_epoch = chunk_target
            chunk_num    += 1
            continue

        current_epoch = chunk_target
        chunk_avg     = sum(epoch_losses) / len(epoch_losses)

        save_chunk_checkpoint(
            model_name      = "attention_guided",
            current_epoch   = current_epoch,
            total_epochs    = total_epochs,
            model_state     = gen_model.state_dict(),
            optimizer_state = optimizer.state_dict(),
            loss_history    = loss_history,
            metadata        = {"avg_chunk_loss": chunk_avg}
        )
        print(f" [CHUNK {chunk_num} OK] Avg Loss: {chunk_avg:.4f}")
        chunk_num += 1

    print(f" [FAGG DONE] Training complete.\n")
    return gen_model, loss_history

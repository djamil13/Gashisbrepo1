import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from src.utils import save_chunk_checkpoint, load_latest_chunk_checkpoint


class ConditionalVAE(nn.Module):
    """
    Conditional Variational Autoencoder (cVAE) for class-conditional feature generation.

    The class label is embedded and concatenated to both the encoder input and
    the decoder input, enabling the model to learn a class-specific latent space.
    At inference time, sampling with c=1 (Abnormal) generates minority-class
    synthetic features that are statistically coherent with the true pathological
    distribution.

    Reference: Sohn et al. (2015) "Learning Structured Output Representation
               using Deep Conditional Generative Models." NeurIPS.
    """

    def __init__(self, input_dim=512, latent_dim=128, n_classes=2, embed_dim=32):
        super(ConditionalVAE, self).__init__()
        self.input_dim  = input_dim
        self.latent_dim = latent_dim
        self.n_classes  = n_classes

        # Class label embedding (shared by encoder and decoder)
        self.class_embed = nn.Embedding(n_classes, embed_dim)

        # ---- Encoder ----
        enc_in = input_dim + embed_dim
        self.fc_enc1   = nn.Linear(enc_in, 512)
        self.bn_enc1   = nn.BatchNorm1d(512)
        self.fc_enc2   = nn.Linear(512, 256)
        self.bn_enc2   = nn.BatchNorm1d(256)
        self.fc_mu     = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        # ---- Decoder ----
        dec_in = latent_dim + embed_dim
        self.fc_dec1 = nn.Linear(dec_in, 256)
        self.bn_dec1 = nn.BatchNorm1d(256)
        self.fc_dec2 = nn.Linear(256, 512)
        self.bn_dec2 = nn.BatchNorm1d(512)
        self.fc_dec3 = nn.Linear(512, input_dim)

    def encode(self, x, c):
        c_emb = self.class_embed(c)
        h = torch.cat([x, c_emb], dim=1)
        h = F.relu(self.bn_enc1(self.fc_enc1(h)))
        h = F.relu(self.bn_enc2(self.fc_enc2(h)))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar).clamp(max=10.0)   # clamp for stability
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, c):
        c_emb = self.class_embed(c)
        h = torch.cat([z, c_emb], dim=1)
        h = F.relu(self.bn_dec1(self.fc_dec1(h)))
        h = F.relu(self.bn_dec2(self.fc_dec2(h)))
        return self.fc_dec3(h)

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, c)
        return recon, mu, logvar

    @torch.no_grad()
    def generate(self, n_samples, target_class, device):
        """
        Sample n_samples synthetic features conditioned on target_class.
        Call with target_class=1 to synthesise Abnormal (minority) samples.
        """
        z = torch.randn(n_samples, self.latent_dim, device=device)
        c = torch.full((n_samples,), target_class, dtype=torch.long, device=device)
        return self.decode(z, c)


def cvae_loss(recon_x, x, mu, logvar, beta=1.0):
    """
    Beta-VAE ELBO:  recon_loss + beta * KL_divergence
    beta=1.0 → standard VAE objective.
    Reconstruction uses mean squared error (MSE) to match feature-space magnitude.
    """
    recon = F.mse_loss(recon_x, x, reduction='sum')
    kl    = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + beta * kl


def train_cvae_chunked(model, dataloader, total_epochs=50, chunk_epochs=10,
                        lr=1e-3, device=torch.device('cpu'), resume=True):
    """Chunked training loop with checkpoint resume for the cVAE."""
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

    start_epoch  = 0
    loss_history = []

    if resume:
        ckpt = load_latest_chunk_checkpoint("cvae")
        if ckpt is not None:
            try:
                model.load_state_dict(ckpt["model_state"])
                optimizer.load_state_dict(ckpt["optimizer_state"])
                start_epoch  = ckpt["current_epoch"]
                loss_history = ckpt.get("loss_history", [])
                print(f" [cVAE RESUMED] Epoch {start_epoch + 1}/{total_epochs}")
            except Exception as e:
                print(f" [WARNING] Incompatible cVAE checkpoint ({e}). Starting fresh.")
                start_epoch = 0

    if start_epoch >= total_epochs:
        print(f" [cVAE COMPLETED] Already trained for {total_epochs} epochs.")
        return model, loss_history

    print(f"\n{'=' * 56}")
    print(f" Starting cVAE Chunked Training ({start_epoch} → {total_epochs} epochs | Chunk: {chunk_epochs})")
    print(f"{'=' * 56}")

    current_epoch = start_epoch
    chunk_num     = (current_epoch // chunk_epochs) + 1

    while current_epoch < total_epochs:
        chunk_target = min(current_epoch + chunk_epochs, total_epochs)
        print(f"\n>>> cVAE Chunk {chunk_num}: Epochs {current_epoch + 1} → {chunk_target}...")

        epoch_losses = []
        model.train()

        for ep in range(current_epoch, chunk_target):
            total_loss, count = 0.0, 0
            for batch in dataloader:
                x = batch[0] if isinstance(batch, (tuple, list)) else batch
                c = batch[1] if isinstance(batch, (tuple, list)) else torch.zeros(x.size(0), dtype=torch.long)
                x = x.to(device).float()
                c = c.to(device).long()
                if x.dim() > 2:
                    x = x.view(x.size(0), -1)

                optimizer.zero_grad()
                recon_x, mu, logvar = model(x, c)
                loss = cvae_loss(recon_x, x, mu, logvar)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

                total_loss += loss.item()
                count      += x.size(0)

            avg_loss = total_loss / max(count, 1)
            epoch_losses.append(avg_loss)
            loss_history.append(avg_loss)
            scheduler.step()

        current_epoch = chunk_target
        chunk_avg     = sum(epoch_losses) / len(epoch_losses)

        save_chunk_checkpoint(
            model_name     = "cvae",
            current_epoch  = current_epoch,
            total_epochs   = total_epochs,
            model_state    = model.state_dict(),
            optimizer_state= optimizer.state_dict(),
            loss_history   = loss_history,
            metadata       = {"avg_chunk_loss": chunk_avg}
        )
        print(f" [CHUNK {chunk_num} OK] Avg Loss: {chunk_avg:.4f}")
        chunk_num += 1

    print(f" [cVAE DONE] Training complete.\n")
    return model, loss_history

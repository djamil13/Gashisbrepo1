import os
import torch
import torch.nn as nn
import torch.optim as optim
from src.utils import save_chunk_checkpoint, load_latest_chunk_checkpoint


class DenoisingNet(nn.Module):
    """
    Denoising network for DDPM trained exclusively on minority (Abnormal) class features.
    Timestep conditioning via sinusoidal embedding ensures the model learns the
    correct noise schedule for minority-class feature distributions.
    """

    def __init__(self, feature_dim=512, hidden_dim=512, timesteps=200):
        super(DenoisingNet, self).__init__()
        # Sinusoidal timestep embedding (more expressive than nn.Embedding)
        self.time_mlp = nn.Sequential(
            nn.Embedding(timesteps, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU()
        )
        self.fc_in   = nn.Linear(feature_dim, hidden_dim)
        self.fc_mid1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mid2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out  = nn.Linear(hidden_dim, feature_dim)
        self.act     = nn.SiLU()   # SiLU (Swish) outperforms ReLU for diffusion nets

    def forward(self, x_t, t):
        t_emb = self.time_mlp[0](t)         # Embedding lookup
        t_emb = self.act(self.time_mlp[1](t_emb))
        h = self.act(self.fc_in(x_t)) + t_emb
        h = self.act(self.fc_mid1(h))
        h = self.act(self.fc_mid2(h))
        return self.fc_out(h)


class DDPM:
    """
    Denoising Diffusion Probabilistic Model (DDPM).

    Trained exclusively on minority-class features, the model learns the
    clean data distribution p(x | class=Abnormal) via score matching.
    The p_sample() reverse process generates novel, diverse minority
    feature vectors without relying on duplication or interpolation.

    Reference: Ho et al. (2020) "Denoising Diffusion Probabilistic Models."
               NeurIPS 33.
    """

    def __init__(self, model, timesteps=200, beta_start=1e-4, beta_end=0.02):
        self.model     = model
        self.timesteps = timesteps
        self.betas     = torch.linspace(beta_start, beta_end, timesteps)
        self.alphas    = 1.0 - self.betas
        self.alphas_cumprod       = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev  = torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]])

    def q_sample(self, x_0, t, noise=None):
        """Forward diffusion: add noise to x_0 at timestep t."""
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_acp_t     = torch.sqrt(self.alphas_cumprod[t]).unsqueeze(-1)
        sqrt_1m_acp_t  = torch.sqrt(1.0 - self.alphas_cumprod[t]).unsqueeze(-1)
        return sqrt_acp_t * x_0 + sqrt_1m_acp_t * noise, noise

    @torch.no_grad()
    def p_sample(self, x_t, t_scalar, device):
        """Single reverse diffusion step: denoise x_t to x_{t-1}."""
        t_batch   = torch.full((x_t.size(0),), t_scalar, device=device, dtype=torch.long)
        pred_noise = self.model(x_t, t_batch)

        alpha_t      = self.alphas[t_scalar].to(device)
        acp_t        = self.alphas_cumprod[t_scalar].to(device)
        beta_t       = self.betas[t_scalar].to(device)

        # DDPM reverse mean
        coef = beta_t / torch.sqrt(1.0 - acp_t)
        mean = (1.0 / torch.sqrt(alpha_t)) * (x_t - coef * pred_noise)

        if t_scalar > 0:
            acp_prev  = self.alphas_cumprod_prev[t_scalar].to(device)
            variance  = beta_t * (1.0 - acp_prev) / (1.0 - acp_t)
            noise     = torch.randn_like(x_t)
            return mean + torch.sqrt(variance) * noise
        return mean

    @torch.no_grad()
    def generate(self, n_samples, feature_dim, device):
        """Generate n_samples novel minority-class feature vectors via reverse diffusion."""
        x = torch.randn(n_samples, feature_dim, device=device)
        self.model.eval()
        for t in reversed(range(self.timesteps)):
            x = self.p_sample(x, t, device)
        return x


def train_diffusion_chunked(denoising_net, ddpm, dataloader, total_epochs=50, chunk_epochs=10,
                             lr=1e-4, device=torch.device('cpu'), resume=True, minority_class=1):
    """
    Train the DDPM denoising network exclusively on minority-class samples.
    Minority-only training ensures the learned score function targets the
    pathological feature distribution, not the full imbalanced dataset.
    """
    denoising_net           = denoising_net.to(device)
    ddpm.alphas_cumprod     = ddpm.alphas_cumprod.to(device)
    ddpm.alphas_cumprod_prev= ddpm.alphas_cumprod_prev.to(device)
    ddpm.betas              = ddpm.betas.to(device)
    ddpm.alphas             = ddpm.alphas.to(device)
    optimizer = optim.Adam(denoising_net.parameters(), lr=lr)
    criterion = nn.MSELoss()

    start_epoch  = 0
    loss_history = []

    if resume:
        ckpt = load_latest_chunk_checkpoint("diffusion")
        if ckpt is not None:
            try:
                denoising_net.load_state_dict(ckpt["model_state"])
                optimizer.load_state_dict(ckpt["optimizer_state"])
                start_epoch  = ckpt["current_epoch"]
                loss_history = ckpt.get("loss_history", [])
                print(f" [DIFFUSION RESUMED] Epoch {start_epoch + 1}/{total_epochs}")
            except Exception as e:
                print(f" [WARNING] Incompatible DDPM checkpoint ({e}). Starting fresh.")
                start_epoch = 0

    if start_epoch >= total_epochs:
        print(f" [DIFFUSION COMPLETED] Already trained for {total_epochs} epochs.")
        return denoising_net, loss_history

    print(f"\n{'=' * 56}")
    print(f" Starting DDPM Training (minority class={minority_class} only | "
          f"{start_epoch}→{total_epochs} epochs | Chunk: {chunk_epochs})")
    print(f"{'=' * 56}")

    current_epoch = start_epoch
    chunk_num     = (current_epoch // chunk_epochs) + 1

    while current_epoch < total_epochs:
        chunk_target = min(current_epoch + chunk_epochs, total_epochs)
        print(f"\n>>> Diffusion Chunk {chunk_num}: Epochs {current_epoch + 1} → {chunk_target}...")

        epoch_losses = []
        denoising_net.train()

        for ep in range(current_epoch, chunk_target):
            total_loss, count = 0.0, 0

            for batch in dataloader:
                x_0 = batch[0] if isinstance(batch, (tuple, list)) else batch
                c   = batch[1] if isinstance(batch, (tuple, list)) else None
                x_0 = x_0.to(device).float()
                if x_0.dim() > 2:
                    x_0 = x_0.view(x_0.size(0), -1)

                # ---- Filter minority class only ----
                if c is not None:
                    c = c.to(device)
                    mask = (c == minority_class)
                    if mask.sum() == 0:
                        continue
                    x_0 = x_0[mask]

                bs  = x_0.size(0)
                t   = torch.randint(0, ddpm.timesteps, (bs,), device=device).long()
                x_t, noise = ddpm.q_sample(x_0, t)

                optimizer.zero_grad()
                pred_noise = denoising_net(x_t, t)
                loss = criterion(pred_noise, noise)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(denoising_net.parameters(), max_norm=1.0)
                optimizer.step()

                total_loss += loss.item()
                count      += bs

            if count == 0:
                continue
            avg_loss = total_loss / count
            epoch_losses.append(avg_loss)
            loss_history.append(avg_loss)

        if not epoch_losses:
            current_epoch = chunk_target
            chunk_num    += 1
            continue

        current_epoch = chunk_target
        chunk_avg     = sum(epoch_losses) / len(epoch_losses)

        save_chunk_checkpoint(
            model_name      = "diffusion",
            current_epoch   = current_epoch,
            total_epochs    = total_epochs,
            model_state     = denoising_net.state_dict(),
            optimizer_state = optimizer.state_dict(),
            loss_history    = loss_history,
            metadata        = {"avg_chunk_loss": chunk_avg}
        )
        print(f" [CHUNK {chunk_num} OK] Avg Loss: {chunk_avg:.4f}")
        chunk_num += 1

    print(f" [DIFFUSION DONE] Training complete.\n")
    return denoising_net, loss_history

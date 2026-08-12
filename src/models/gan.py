import os
import torch
import torch.nn as nn
import torch.optim as optim
from src.utils import save_chunk_checkpoint, load_latest_chunk_checkpoint


class ConditionalGenerator(nn.Module):
    """
    Conditional GAN Generator.

    Concatenates a class label embedding with the latent noise vector before
    generation, conditioning the output distribution on the target class.
    At inference, passing c=1 (Abnormal) exclusively generates realistic
    minority-class feature vectors.

    Architecture: z + class_embed → 4-layer MLP with BatchNorm → feature vector.
    BatchNorm is critical for stable training (Radford et al., 2016).
    """

    def __init__(self, latent_dim=100, output_dim=512, n_classes=2, embed_dim=32):
        super(ConditionalGenerator, self).__init__()
        self.class_embed = nn.Embedding(n_classes, embed_dim)
        in_dim = latent_dim + embed_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, output_dim),
            nn.Tanh()
        )

    def forward(self, z, c):
        c_emb = self.class_embed(c)
        inp   = torch.cat([z, c_emb], dim=1)
        return self.net(inp)

    @torch.no_grad()
    def generate(self, n_samples, target_class, device):
        """Generate n_samples synthetic features for target_class."""
        z = torch.randn(n_samples, self.net[0].in_features - self.class_embed.embedding_dim,
                        device=device)
        c = torch.full((n_samples,), target_class, dtype=torch.long, device=device)
        return self(z, c)


class ConditionalDiscriminator(nn.Module):
    """
    Conditional GAN Discriminator.

    Concatenates a class label embedding with the input feature vector, allowing
    the discriminator to assess not only realism but also class consistency.
    This auxiliary conditioning prevents mode collapse and improves sample fidelity
    (Mirza & Osindero, 2014).
    """

    def __init__(self, input_dim=512, n_classes=2, embed_dim=32):
        super(ConditionalDiscriminator, self).__init__()
        self.class_embed = nn.Embedding(n_classes, embed_dim)
        in_dim = input_dim + embed_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x, c):
        c_emb = self.class_embed(c)
        inp   = torch.cat([x, c_emb], dim=1)
        return self.net(inp)


def train_cgan_chunked(generator, discriminator, dataloader, latent_dim=100,
                        total_epochs=50, chunk_epochs=10, lr=2e-4,
                        device=torch.device('cpu'), resume=True):
    """
    Chunked training for Conditional GAN (cGAN).
    Both real samples and generated samples carry class labels,
    ensuring class-conditioned adversarial training.
    """
    generator     = generator.to(device)
    discriminator = discriminator.to(device)

    # Adam with β1=0.5: standard for GAN stability (Radford et al., 2016)
    opt_g = optim.Adam(generator.parameters(),     lr=lr, betas=(0.5, 0.999))
    opt_d = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    start_epoch    = 0
    loss_history_g = []
    loss_history_d = []

    if resume:
        ckpt = load_latest_chunk_checkpoint("cgan")
        if ckpt is not None:
            try:
                generator.load_state_dict(ckpt["model_state"]["generator"])
                discriminator.load_state_dict(ckpt["model_state"]["discriminator"])
                opt_g.load_state_dict(ckpt["optimizer_state"]["opt_g"])
                opt_d.load_state_dict(ckpt["optimizer_state"]["opt_d"])
                start_epoch    = ckpt["current_epoch"]
                loss_history_g = ckpt.get("metadata", {}).get("loss_g", [])
                loss_history_d = ckpt.get("metadata", {}).get("loss_d", [])
                print(f" [cGAN RESUMED] Epoch {start_epoch + 1}/{total_epochs}")
            except Exception as e:
                print(f" [WARNING] Incompatible cGAN checkpoint ({e}). Starting fresh.")
                start_epoch = 0

    if start_epoch >= total_epochs:
        print(f" [cGAN COMPLETED] Already trained for {total_epochs} epochs.")
        return generator, discriminator, loss_history_g, loss_history_d

    print(f"\n{'=' * 56}")
    print(f" Starting cGAN Training ({start_epoch} → {total_epochs} epochs | Chunk: {chunk_epochs})")
    print(f"{'=' * 56}")

    current_epoch = start_epoch
    chunk_num     = (current_epoch // chunk_epochs) + 1

    while current_epoch < total_epochs:
        chunk_target = min(current_epoch + chunk_epochs, total_epochs)
        print(f"\n>>> cGAN Chunk {chunk_num}: Epochs {current_epoch + 1} → {chunk_target}...")

        chunk_g_losses, chunk_d_losses = [], []
        generator.train()
        discriminator.train()

        for ep in range(current_epoch, chunk_target):
            total_g, total_d, count = 0.0, 0.0, 0

            for batch in dataloader:
                real_x = batch[0] if isinstance(batch, (tuple, list)) else batch
                real_c = batch[1] if isinstance(batch, (tuple, list)) else torch.zeros(real_x.size(0), dtype=torch.long)
                real_x = real_x.to(device).float()
                real_c = real_c.to(device).long()
                if real_x.dim() > 2:
                    real_x = real_x.view(real_x.size(0), -1)

                bs           = real_x.size(0)
                real_labels  = torch.ones(bs, 1, device=device)
                fake_labels  = torch.zeros(bs, 1, device=device)

                # ---- Train Discriminator ----
                opt_d.zero_grad()
                d_real_loss = criterion(discriminator(real_x, real_c), real_labels)
                z           = torch.randn(bs, latent_dim, device=device)
                fake_x      = generator(z, real_c)
                d_fake_loss = criterion(discriminator(fake_x.detach(), real_c), fake_labels)
                d_loss      = d_real_loss + d_fake_loss
                d_loss.backward()
                opt_d.step()

                # ---- Train Generator ----
                opt_g.zero_grad()
                # Use real class labels for generated samples — cGAN objective
                g_loss = criterion(discriminator(fake_x, real_c), real_labels)
                g_loss.backward()
                opt_g.step()

                total_g += g_loss.item()
                total_d += d_loss.item()
                count   += bs

            chunk_g_losses.append(total_g / max(count, 1))
            chunk_d_losses.append(total_d / max(count, 1))
            loss_history_g.append(chunk_g_losses[-1])
            loss_history_d.append(chunk_d_losses[-1])

        current_epoch = chunk_target
        avg_g = sum(chunk_g_losses) / len(chunk_g_losses)
        avg_d = sum(chunk_d_losses) / len(chunk_d_losses)

        save_chunk_checkpoint(
            model_name      = "cgan",
            current_epoch   = current_epoch,
            total_epochs    = total_epochs,
            model_state     = {"generator": generator.state_dict(), "discriminator": discriminator.state_dict()},
            optimizer_state = {"opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict()},
            loss_history    = loss_history_g,
            metadata        = {"loss_g": loss_history_g, "loss_d": loss_history_d,
                               "avg_g": avg_g, "avg_d": avg_d}
        )
        print(f" [CHUNK {chunk_num} OK] G-Loss: {avg_g:.4f} | D-Loss: {avg_d:.4f}")
        chunk_num += 1

    print(f" [cGAN DONE] Training complete.\n")
    return generator, discriminator, loss_history_g, loss_history_d

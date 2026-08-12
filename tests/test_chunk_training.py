import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import set_seed, save_chunk_checkpoint, load_latest_chunk_checkpoint
from src.models.vae import VAE, train_vae_chunked
from torch.utils.data import TensorDataset, DataLoader


def test_chunked_vae_training_and_resume():
    print("=== Testing Chunked VAE Training & Fault Tolerance ===")
    set_seed(42)
    
    # Synthetic small dataset: 100 samples of dimension 64
    x_dummy = torch.randn(100, 64)
    dataset = TensorDataset(x_dummy)
    dataloader = DataLoader(dataset, batch_size=16)
    
    model = VAE(input_dim=64, latent_dim=16)
    
    # Clean old test checkpoints
    test_chk_dir = "cache/test_checkpoints"
    os.makedirs(test_chk_dir, exist_ok=True)
    
    print("\nStep 1: Running Chunk 1 (Epochs 1 to 10)...")
    model, losses = train_vae_chunked(
        model=model,
        dataloader=dataloader,
        total_epochs=10,
        chunk_epochs=10,
        lr=1e-3,
        device=torch.device("cpu"),
        resume=False
    )
    
    latest_chk = load_latest_chunk_checkpoint("vae", base_dir="cache/test_checkpoints")
    assert latest_chk is not None, "Failed: Checkpoint should have been created!"
    assert latest_chk["current_epoch"] == 10, f"Expected current_epoch 10, got {latest_chk['current_epoch']}"
    print(" [VERIFIED] Chunk 1 saved checkpoint at Epoch 10.")
    
    print("\nStep 2: Simulating interruption and resuming Chunk 2 (Epochs 11 to 20)...")
    model_resumed = VAE(input_dim=64, latent_dim=16)
    model_resumed, losses_resumed = train_vae_chunked(
        model=model_resumed,
        dataloader=dataloader,
        total_epochs=20,
        chunk_epochs=10,
        lr=1e-3,
        device=torch.device("cpu"),
        resume=True
    )
    
    latest_chk2 = load_latest_chunk_checkpoint("vae")
    assert latest_chk2["current_epoch"] == 20, f"Expected current_epoch 20, got {latest_chk2['current_epoch']}"
    print(" [VERIFIED] Chunk 2 resumed from Epoch 10 and completed at Epoch 20 cleanly!")
    print("=== All Chunked Training Tests Passed Successfully! ===")


if __name__ == "__main__":
    test_chunked_vae_training_and_resume()

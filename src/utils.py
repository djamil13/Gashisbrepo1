import os
import random
import numpy as np
import torch


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_setting="auto"):
    if device_setting == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    elif device_setting == "directml":
        try:
            import torch_directml
            return torch_directml.device()
        except ImportError:
            print("[Warning] torch_directml not available, falling back to CPU.")
            return torch.device("cpu")
    elif device_setting == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        try:
            import torch_directml
            return torch_directml.device()
        except ImportError:
            pass
    return torch.device("cpu")


def get_checkpoint_dir(base_dir="cache/checkpoints"):
    os.makedirs(base_dir, exist_ok=True)
    return base_dir


def save_chunk_checkpoint(model_name, current_epoch, total_epochs, model_state, optimizer_state, loss_history, metadata=None, base_dir="cache/checkpoints"):
    chk_dir = get_checkpoint_dir(base_dir)
    filename = f"{model_name}_epoch_{current_epoch}_of_{total_epochs}.pt"
    latest_filename = f"{model_name}_latest.pt"
    
    checkpoint_data = {
        "model_name": model_name,
        "current_epoch": current_epoch,
        "total_epochs": total_epochs,
        "model_state": model_state,
        "optimizer_state": optimizer_state,
        "loss_history": loss_history,
        "metadata": metadata or {}
    }
    
    filepath = os.path.join(chk_dir, filename)
    latest_filepath = os.path.join(chk_dir, latest_filename)
    
    torch.save(checkpoint_data, filepath)
    torch.save(checkpoint_data, latest_filepath)
    print(f" [CHECKPOINT] Saved {model_name} at Epoch {current_epoch}/{total_epochs} -> {filepath}")
    return filepath


def load_latest_chunk_checkpoint(model_name, base_dir="cache/checkpoints"):
    chk_dir = get_checkpoint_dir(base_dir)
    latest_filepath = os.path.join(chk_dir, f"{model_name}_latest.pt")
    if os.path.exists(latest_filepath):
        try:
            checkpoint = torch.load(latest_filepath, map_location="cpu")
            print(f" [RESUME] Found existing checkpoint for {model_name} at Epoch {checkpoint.get('current_epoch', 0)}/{checkpoint.get('total_epochs', 0)}")
            return checkpoint
        except Exception as e:
            print(f" [WARNING] Could not load checkpoint {latest_filepath}: {e}")
    return None

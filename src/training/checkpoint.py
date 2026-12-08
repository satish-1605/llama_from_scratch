import random
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import torch
from loguru import logger
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

def capture_rng_state():
    """Capture Python, NumPy, CPU and CUDA RNG states."""
    rng_state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch":torch.random.get_rng_state()
    }

    if torch.cuda.is_available():
        rng_state['cuda'] =torch.cuda.get_rng_state_all()

    return rng_state

def restore_rng_state(rng_state : Dict[str, Any])-> None:
    """Restore previously captured random-number-generator states."""

    if not rng_state:
        logger.warning("No RNG state found in checkpoint")

        return
    random.setstate(rng_state['python'])
    np.random.set_state(rng_state['numpy'])
    torch.random.set_rng_state(rng_state['torch'])

    if torch.cuda.is_available() and "cuda" in rng_state:
        torch.cuda.set_rng_state_all(rng_state['cuda'])

    logger.info("Random number genrator restored")

def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying model if wrapped with DDP."""
    if isinstance(model, DDP):
        return model.module

    return model

def save_checkpoint(
        path :str,
        model : torch.nn.Module,
        optimizer : torch.optim.Optimizer,
        scheduler : Optional[Any],
        global_step : int,
        best_val_loss : float,
        config : Optional[Dict[str, Any]] = None,
        )-> None:

    """
    Save a complete training checkpoint atomically.

    Args:
        path: Destination checkpoint path.
        model: Model whose parameters must be saved.
        optimizer: Optimizer and its internal state.
        scheduler: Optional learning-rate scheduler.
        global_step: Completed optimizer update count.
        best_val_loss: Best validation loss observed so far.
        config: Optional serializable training/model configuration.
    """

    checkpoint_path= Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": unwrap_model(model).state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": (
            scheduler.state_dict() if scheduler is not None else None
        ),
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "rng_state": capture_rng_state(),
        "config": config or {}
    }

    temporary_path = checkpoint_path.with_suffix(
        checkpoint_path.suffix + ".tmp"
    )

    torch.save(checkpoint, temporary_path)
    temporary_path.replace(checkpoint_path)

    logger.success(
        "Checkpoint saved | Path={} | Step={} | Best Val Loss={:.6f}",
        checkpoint_path,
        global_step,
        best_val_loss,
    )

def load_checkpoint(
        path :str,
        model : torch.nn.Module,
        optimizer : Optional[torch.optim.Optimizer] = None,
        scheduler : Optional[Any] = None,
        device : str = "cpu",
        restore_rng : bool = True,      
    )->Dict[str, Any]:

    """
    Load model and optional training states from a checkpoint.

    Args:
        path: Existing checkpoint path.
        model: Model instance to restore.
        optimizer: Optional optimizer instance to restore.
        scheduler: Optional scheduler instance to restore.
        device: Device used for checkpoint deserialization.
        restore_rng: Whether to restore saved RNG states.

    Returns:
        Dictionary containing training progress and saved metadata.
    """

    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location= device,
        weights_only= False,        
    )

    required_keys = {
        "model_state_dict",
        "optimizer_state_dict",
        "global_step",
        "best_val_loss"
    }

    missing_keys = required_keys - set(checkpoint)
    if missing_keys:
        raise KeyError(f"Checkpoint is missing required keys: {missing_keys}")

    unwrap_model(model).load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scheduler is not None:
        scheduler_state = checkpoint.get("scheduler_state_dict")

        if scheduler_state is None:
            raise ValueError(
                "Scheduler was provided, but checkpoint has no "
                "scheduler state."
            )

        scheduler.load_state_dict(scheduler_state)

    if restore_rng:
        restore_rng_state(checkpoint.get("rng_state", {}))

    logger.success(
        "Checkpoint loaded | Path={} | Step={}",
        checkpoint_path,
        checkpoint["global_step"],
    )

    return {
        "global_step": checkpoint["global_step"],
        "best_val_loss": checkpoint["best_val_loss"],
        "config": checkpoint.get("config", {}),
    }


    



    
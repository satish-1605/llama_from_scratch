
import torch
from pathlib import Path
from loguru import logger

checkpoint_path = Path("artifacts/checkpoints/best.pt")

if not checkpoint_path.exists():
    raise FileNotFoundError(checkpoint_path)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

logger.info("Checkpoint path: {}", checkpoint_path)
logger.info("Checkpoint keys: {}", list(checkpoint.keys()))

logger.info("Global step: {}", checkpoint.get("global_step"))
logger.info("Best validation loss: {}", checkpoint.get("best_val_loss"))

logger.info("Saved configuration:")
logger.info("{}", checkpoint.get("config"))

state_dict = checkpoint["model_state_dict"]

logger.info("Total model parameters: {}", len(state_dict))

logger.info("First 20 state dict entries:")
for name, tensor in list(state_dict.items())[:20]:
    logger.info(
        "{} | Shape={} | Dtype={}",
        name,
        tuple(tensor.shape),
        tensor.dtype
    )

logger.success("Checkpoint inspection completed.")

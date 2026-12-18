
import sys
import importlib.metadata

import torch
from loguru import logger


def inspect_environment():
    """Inspect Python, PyTorch, CUDA and relevant package versions."""

    logger.info("Python version: {}", sys.version)
    logger.info("PyTorch version: {}", torch.__version__)
    logger.info("CUDA available: {}", torch.cuda.is_available())
    logger.info("PyTorch CUDA version: {}", torch.version.cuda)

    if torch.cuda.is_available():
        logger.info("GPU count: {}", torch.cuda.device_count())

        for index in range(torch.cuda.device_count()):
            logger.info(
                "GPU {}: {}",
                index,
                torch.cuda.get_device_name(index),
            )
            logger.info(
                "Compute capability: {}",
                torch.cuda.get_device_capability(index),
            )

    packages = [
        "bitsandbytes",
        "transformers",
        "accelerate",
        "peft",
        "triton",
    ]

    for package in packages:
        try:
            version = importlib.metadata.version(package)
            logger.info("{} version: {}", package, version)
        except importlib.metadata.PackageNotFoundError:
            logger.warning("{} is not installed", package)


if __name__ == "__main__":
    inspect_environment()

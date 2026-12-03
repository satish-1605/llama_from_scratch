from dataclasses import dataclass


@dataclass
class DDPConfig:
    """
    Configuration for Distributed Data Parallel training.
    """

    backend: str = "nccl"
    init_method: str = "env://"
    find_unused_parameters: bool = False
    gradient_as_bucket_view: bool = True

import pytest
import torch
import torch.nn as nn

from configs.ddp_config import DDPConfig
from src.training.distributed import (
    DistributedContext,
    wrap_model_with_ddp,
)


def create_context():
    """Create a single-process CPU context."""

    return DistributedContext(
        rank=0,
        local_rank=0,
        world_size=1,
        backend=None,
        device=torch.device("cpu"),
        is_distributed=False,
    )


def test_model_moves_to_assigned_device():
    model = nn.Linear(4, 2)

    wrapped_model = wrap_model_with_ddp(
        model=model,
        context=create_context(),
        config=DDPConfig(backend="gloo"),
    )

    assert wrapped_model is model
    assert next(wrapped_model.parameters()).device.type == "cpu"


def test_single_process_does_not_use_ddp():
    model = nn.Linear(4, 2)

    wrapped_model = wrap_model_with_ddp(
        model=model,
        context=create_context(),
        config=DDPConfig(backend="gloo"),
    )

    from torch.nn.parallel import DistributedDataParallel

    assert not isinstance(wrapped_model, DistributedDataParallel)


def test_model_forward_pass():
    model = nn.Linear(4, 2)

    wrapped_model = wrap_model_with_ddp(
        model=model,
        context=create_context(),
        config=DDPConfig(backend="gloo"),
    )

    output = wrapped_model(torch.randn(2, 4))

    assert output.shape == (2, 2)


def test_invalid_model_raises_type_error():
    with pytest.raises(TypeError):
        wrap_model_with_ddp(
            model="invalid",
            context=create_context(),
            config=DDPConfig(backend="gloo"),
        )


def test_invalid_context_raises_type_error():
    with pytest.raises(TypeError):
        wrap_model_with_ddp(
            model=nn.Linear(4, 2),
            context="invalid",
            config=DDPConfig(backend="gloo"),
        )


def test_invalid_config_raises_type_error():
    with pytest.raises(TypeError):
        wrap_model_with_ddp(
            model=nn.Linear(4, 2),
            context=create_context(),
            config="invalid",
        )


def test_distributed_context_requires_initialized_group():
    model = nn.Linear(10, 2)

    context = DistributedContext(
        rank=0,
        local_rank=0,
        world_size=2,
        device=torch.device("cpu"),
        is_distributed=True,
        backend="gloo",
    )

    config = DDPConfig(backend="gloo")

    with pytest.raises(
        ValueError,
        match="Initialize the distributed process group before DDP wrapping"
    ):
        wrap_model_with_ddp(model, context, config)
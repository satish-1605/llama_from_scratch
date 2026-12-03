
"""
Unit tests for distributed training utilities.
"""

from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from configs.ddp_config import DDPConfig
from src.training.distributed import (
    DistributedContext,
    initialize_distributed,
    cleanup_distributed,
)


@pytest.fixture
def clean_distributed_environment(monkeypatch):
    """Remove torchrun environment variables for isolated tests."""

    for variable in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(variable, raising=False)


def test_single_process_cpu_execution(
    monkeypatch,
    clean_distributed_environment,
):
    """Test normal CPU execution without torchrun."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    context = initialize_distributed(DDPConfig())

    assert isinstance(context, DistributedContext)
    assert context.rank == 0
    assert context.local_rank == 0
    assert context.world_size == 1
    assert context.device == torch.device("cpu")
    assert context.backend is None
    assert context.is_distributed is False
    assert context.process_group_initialized is False
    assert context.is_main_process is True


def test_single_process_cuda_execution(
    monkeypatch,
    clean_distributed_environment,
):
    """Test single-GPU device selection."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    context = initialize_distributed(DDPConfig())

    assert context.device == torch.device("cuda", 0)
    assert context.rank == 0
    assert context.world_size == 1
    assert context.is_distributed is False


def test_distributed_gloo_initialization(monkeypatch):
    """Test distributed initialization using mocked Gloo backend."""

    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")

    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(dist, "is_gloo_available", lambda: True)

    init_mock = Mock()
    monkeypatch.setattr(dist, "init_process_group", init_mock)

    config = DDPConfig(
        backend="gloo",
        init_method="env://",
    )

    context = initialize_distributed(config)

    assert context.rank == 1
    assert context.local_rank == 1
    assert context.world_size == 2
    assert context.device == torch.device("cpu")
    assert context.backend == "gloo"
    assert context.is_distributed is True
    assert context.process_group_initialized is True
    assert context.is_main_process is False

    init_mock.assert_called_once_with(
        backend="gloo",
        init_method="env://",
        rank=1,
        world_size=2,
    )


def test_incomplete_environment_variables(monkeypatch):
    """Test that partial torchrun environment is rejected."""

    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    with pytest.raises(ValueError, match="Incomplete distributed environment"):
        initialize_distributed(DDPConfig(backend="gloo"))


def test_invalid_rank(monkeypatch):
    """Test rank validation."""

    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")

    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(dist, "is_gloo_available", lambda: True)

    with pytest.raises(ValueError, match="RANK must be"):
        initialize_distributed(DDPConfig(backend="gloo"))


def test_nccl_requires_cuda(monkeypatch):
    """Test that NCCL initialization fails without CUDA."""

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")

    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="requires CUDA"):
        initialize_distributed(DDPConfig(backend="nccl"))


def test_invalid_config_type():
    """Test configuration type validation."""

    with pytest.raises(TypeError, match="DDPConfig"):
        initialize_distributed({"backend": "gloo"})


def test_cleanup_distributed(monkeypatch):
    """Test process-group cleanup."""

    monkeypatch.setattr(dist, "is_initialized", lambda: True)

    destroy_mock = Mock()
    monkeypatch.setattr(dist, "destroy_process_group", destroy_mock)

    cleanup_distributed()

    destroy_mock.assert_called_once()


def test_cleanup_without_process_group(monkeypatch):
    """Test cleanup when no process group exists."""

    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    destroy_mock = Mock()
    monkeypatch.setattr(dist, "destroy_process_group", destroy_mock)

    cleanup_distributed()

    destroy_mock.assert_not_called()

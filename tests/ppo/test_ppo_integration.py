
"""End-to-end integration tests for PPO-based RLHF training."""

import pytest
import torch

from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.models.reward_model import RewardModel
from src.rlhf_ppo.value_model import ValueModel
from src.rlhf_ppo.ppo_trainer import PPOTrainer

from src.rlhf_ppo.ppo_checkpoint import (
    save_ppo_checkpoint,
    load_ppo_checkpoint,
)


@pytest.fixture
def device():
    """Return the available test device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def model_config():
    """Create a small LLaMA configuration for integration tests."""
    return ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_attn_heads=4,
        num_kv_heads=2,
        intermediate_size=64,
        max_seq_len=32,
        max_position_embeddings=32,
        original_max_position_embeddings=32,
        tie_word_embedding=True,
        attention_backend="sdpa",
    )


@pytest.fixture
def ppo_components(model_config, device):
    """Initialize four independent models and PPO optimizers."""

    policy_model = Llamma(model_config).to(device)

    reference_model = Llamma(model_config).to(device)

    reward_backbone = Llamma(model_config).to(device)
    reward_model = RewardModel(reward_backbone).to(device)

    value_backbone = Llamma(model_config).to(device)
    value_model = ValueModel(value_backbone).to(device)

    policy_optimizer = torch.optim.AdamW(
        policy_model.parameters(),
        lr=1e-4,
    )

    value_optimizer = torch.optim.AdamW(
        value_model.parameters(),
        lr=1e-4,
    )

    trainer = PPOTrainer(
        policy_model=policy_model,
        reference_model=reference_model,
        reward_model=reward_model,
        value_model=value_model,
        policy_optimizer=policy_optimizer,
        value_optimizer=value_optimizer,
        device=device,
        beta=0.1,
        gamma=1.0,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coefficient=0.5,
        entropy_coefficient=0.01,
        max_grad_norm=1.0,
        ppo_epochs=2,
        minibatch_size=2,
        max_new_tokens=3,
        temperature=1.0,
    )

    return {
        "trainer": trainer,
        "policy": policy_model,
        "reference": reference_model,
        "reward": reward_model,
        "value": value_model,
        "device": device,
    }


def _snapshot_parameters(model):
    """Create detached copies of model parameters."""
    return [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]


def _parameters_changed(before, model):
    """Check whether at least one model parameter changed."""
    return any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, model.parameters())
    )


def _parameters_unchanged(before, model):
    """Check whether every model parameter remained unchanged."""
    return all(
        torch.equal(old, new.detach())
        for old, new in zip(before, model.parameters())
    )


def _assert_finite_metrics(metrics):
    """Verify that all returned PPO metrics are finite."""
    assert metrics

    for name, value in metrics.items():
        assert isinstance(value, float), name
        assert torch.isfinite(torch.tensor(value)), name


def test_ppo_models_are_independent(ppo_components):
    """Verify that policy, reference, reward and value parameters are independent."""

    policy = ppo_components["policy"]
    reference = ppo_components["reference"]
    reward = ppo_components["reward"]
    value = ppo_components["value"]

    parameter_groups = [
        {id(p) for p in policy.parameters()},
        {id(p) for p in reference.parameters()},
        {id(p) for p in reward.parameters()},
        {id(p) for p in value.parameters()},
    ]

    for index, first_group in enumerate(parameter_groups):
        for second_group in parameter_groups[index + 1:]:
            assert first_group.isdisjoint(second_group)


def test_reference_and_reward_models_are_frozen(ppo_components):
    """Verify that reference and reward models remain frozen."""
    trainer = ppo_components["trainer"]

    assert not trainer.reference_model.training
    assert not trainer.reward_model.training

    assert all(
        not parameter.requires_grad
        for parameter in trainer.reference_model.parameters()
    )

    assert all(
        not parameter.requires_grad
        for parameter in trainer.reward_model.parameters()
    )


def test_ppo_rollout_collection(ppo_components):
    """Verify that rollout collection produces valid tensors."""
    trainer = ppo_components["trainer"]
    device = ppo_components["device"]

    prompts = torch.tensor(
        [
            [1, 5, 8],
            [1, 7, 9],
        ],
        dtype=torch.long,
        device=device,
    )

    rollout = trainer._collect_rollouts(
        prompts=prompts,
        eos_token_id=2,
    )

    assert rollout.input_ids.shape[0] == 2
    assert rollout.response_ids.shape[0] == 2

    assert rollout.response_mask.shape == rollout.response_ids.shape
    assert rollout.old_log_probs.shape == rollout.response_ids.shape
    assert rollout.ref_log_probs.shape == rollout.response_ids.shape
    assert rollout.old_values.shape == rollout.response_ids.shape
    assert rollout.dones.shape == rollout.response_ids.shape

    assert rollout.rm_scores.shape == (2,)

    assert torch.all(rollout.response_mask.sum(dim=1) > 0)

    assert torch.isfinite(rollout.old_log_probs).all()
    assert torch.isfinite(rollout.ref_log_probs).all()
    assert torch.isfinite(rollout.old_values).all()
    assert torch.isfinite(rollout.rm_scores).all()


def test_ppo_reward_and_gae_integration(ppo_components):
    """Verify that rollout rewards correctly flow into GAE."""
    trainer = ppo_components["trainer"]
    device = ppo_components["device"]

    prompts = torch.tensor(
        [[1, 5, 8], [1, 7, 9]],
        dtype=torch.long,
        device=device,
    )

    rollout = trainer._collect_rollouts(
        prompts=prompts,
        eos_token_id=2,
    )

    advantages, returns = trainer._prepare_advantages(rollout)

    assert advantages.shape == rollout.response_mask.shape
    assert returns.shape == rollout.response_mask.shape

    assert torch.isfinite(advantages).all()
    assert torch.isfinite(returns).all()

    mask = rollout.response_mask.bool()

    assert torch.all(advantages[~mask] == 0)
    assert torch.all(returns[~mask] == 0)


def test_complete_ppo_training_step(ppo_components):
    """Verify one complete PPO rollout and optimization cycle."""
    trainer = ppo_components["trainer"]
    device = ppo_components["device"]

    policy = ppo_components["policy"]
    reference = ppo_components["reference"]
    reward = ppo_components["reward"]
    value = ppo_components["value"]

    policy_before = _snapshot_parameters(policy)
    value_before = _snapshot_parameters(value)

    reference_before = _snapshot_parameters(reference)
    reward_before = _snapshot_parameters(reward)

    prompts = torch.tensor(
        [
            [1, 5, 8],
            [1, 7, 9],
        ],
        dtype=torch.long,
        device=device,
    )

    metrics = trainer.train_step(
        prompts=prompts,
        eos_token_id=2,
    )

    # PPO epochs=2 and batch size=2 with minibatch size=2:
    # exactly two optimizer updates per model.
    assert trainer.global_step == 2

    assert _parameters_changed(policy_before, policy)
    assert _parameters_changed(value_before, value)

    assert _parameters_unchanged(reference_before, reference)
    assert _parameters_unchanged(reward_before, reward)

    _assert_finite_metrics(metrics)

    assert "policy_loss" in metrics
    assert "value_loss" in metrics
    assert "total_loss" in metrics
    assert "entropy" in metrics
    assert "approx_kl" in metrics
    assert "clip_fraction" in metrics

    assert "mean_reward" in metrics
    assert "mean_kl" in metrics
    assert "mean_response_length" in metrics


def test_multiple_ppo_updates(ppo_components):
    """Verify that multiple PPO updates execute successfully."""
    trainer = ppo_components["trainer"]
    device = ppo_components["device"]

    prompts = torch.tensor(
        [
            [1, 5, 8],
            [1, 7, 9],
        ],
        dtype=torch.long,
        device=device,
    )

    first_metrics = trainer.train_step(
        prompts=prompts,
        eos_token_id=2,
    )

    second_metrics = trainer.train_step(
        prompts=prompts,
        eos_token_id=2,
    )

    assert trainer.global_step == 4

    _assert_finite_metrics(first_metrics)
    _assert_finite_metrics(second_metrics)



def test_ppo_checkpoint_save_and_restore(ppo_components, tmp_path):
    """Verify complete PPO checkpoint save and restore."""

    trainer = ppo_components["trainer"]

    # First create optimizer states through a training update.
    prompts = torch.tensor(
        [[1, 5, 8], [1, 7, 9]],
        dtype=torch.long,
        device=ppo_components["device"],
    )

    trainer.train_step(prompts=prompts, eos_token_id=2)

    policy_before = _snapshot_parameters(trainer.policy_model)
    value_before = _snapshot_parameters(trainer.value_model)

    reference_before = _snapshot_parameters(trainer.reference_model)
    reward_before = _snapshot_parameters(trainer.reward_model)

    expected_step = trainer.global_step

    checkpoint_path = tmp_path / "ppo_checkpoint.pt"

    save_ppo_checkpoint(
        path=checkpoint_path,
        trainer=trainer,
        config={"experiment": "ppo_smoke"},
    )

    # Modify the trainable models to verify restoration.
    with torch.no_grad():
        for parameter in trainer.policy_model.parameters():
            parameter.add_(1.0)

        for parameter in trainer.value_model.parameters():
            parameter.add_(1.0)

    trainer.global_step = 999

    metadata = load_ppo_checkpoint(
        path=checkpoint_path,
        trainer=trainer,
        restore_rng=False,
    )

    assert trainer.global_step == expected_step
    assert metadata["global_step"] == expected_step

    assert _parameters_unchanged(
        policy_before, trainer.policy_model
    )

    assert _parameters_unchanged(
        value_before, trainer.value_model
    )

    assert _parameters_unchanged(
        reference_before, trainer.reference_model
    )

    assert _parameters_unchanged(
        reward_before, trainer.reward_model
    )

    assert metadata["config"]["experiment"] == "ppo_smoke"


def test_ppo_checkpoint_file_not_found(ppo_components, tmp_path):
    """Verify missing checkpoint raises FileNotFoundError."""

    trainer = ppo_components["trainer"]

    with pytest.raises(FileNotFoundError):
        load_ppo_checkpoint(
            tmp_path / "missing.pt",
            trainer,
        )


def test_ppo_checkpoint_rejects_invalid_global_step(
    ppo_components,
    tmp_path,
):
    """Verify negative checkpoint steps are rejected."""

    trainer = ppo_components["trainer"]

    checkpoint_path = tmp_path / "invalid.pt"

    save_ppo_checkpoint(checkpoint_path, trainer)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    checkpoint["global_step"] = -1

    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="global_step"):
        load_ppo_checkpoint(
            checkpoint_path,
            trainer,
            restore_rng=False,
        )

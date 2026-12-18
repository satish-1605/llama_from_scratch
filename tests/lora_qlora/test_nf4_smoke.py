
import torch
import torch.nn as nn
import bitsandbytes as bnb
from loguru import logger


def test_nf4_quantization():
    """Validate NF4 quantization and forward/backward computation."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this test.")

    device = torch.device("cuda")
    compute_dtype = torch.bfloat16

    in_features = 384
    out_features = 256

    # Step 1: Create an original FP32 linear layer.
    original_layer = nn.Linear(
        in_features,
        out_features,
        bias=False,
    )

    original_params = original_layer.weight.detach().clone()

    logger.info("Original weight shape: {}", original_params.shape)

    # Step 2: Create BitsAndBytes NF4 layer.
    nf4_layer = bnb.nn.Linear4bit(
        in_features,
        out_features,
        bias=False,
        compute_dtype=compute_dtype,
        compress_statistics=True,
        quant_type="nf4",
    )

    # Transfer original weights into Params4bit.
    nf4_layer.weight = bnb.nn.Params4bit(
        original_params,
        requires_grad=False,
        compress_statistics=True,
        quant_type="nf4",
    )

    # Moving to CUDA triggers quantization.
    nf4_layer = nf4_layer.to(device)

    logger.info("Quantized weight dtype: {}", nf4_layer.weight.dtype)
    logger.info("Compute dtype: {}", nf4_layer.compute_dtype)

    # Step 3: Validate quantization metadata.
    assert nf4_layer.weight.quant_state is not None
    assert nf4_layer.weight.requires_grad is False

    logger.success("NF4 quantization successful.")

    # Step 4: Prepare input.
    x = torch.randn(
        2,
        16,
        in_features,
        device=device,
        dtype=compute_dtype,
        requires_grad=True,
    )

    # Step 5: Forward pass.
    output = nf4_layer(x)

    expected_shape = (2, 16, out_features)

    assert output.shape == expected_shape
    assert torch.isfinite(output).all()

    logger.success(
        "Forward pass successful | Output shape: {} | Dtype: {}",
        output.shape,
        output.dtype,
    )

    # Step 6: Backward pass.
    loss = output.float().square().mean()
    loss.backward()

    # Input gradient must exist.
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    # Frozen base weight must not have gradients.
    assert nf4_layer.weight.grad is None

    logger.success("Backward pass successful.")
    logger.success("Input gradient shape: {}", x.grad.shape)
    logger.success("Base weight gradient: None")

    logger.success("NF4 SMOKE TEST PASSED.")


if __name__ == "__main__":
    test_nf4_quantization()

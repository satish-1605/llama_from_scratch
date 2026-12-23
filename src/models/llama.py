
"""Complete LLaMA-style decoder-only language model with YaRN support."""

import torch
import torch.nn as nn

from loguru import logger

from configs.model_config import ModelConfig
from src.models.embeddings import TokenEmbedding, TiedLMHead
from src.models.initialization import initialize_llama_weights
from src.models.gqa import GroupedQueryAttention
from src.models.swiglu import SwiGLU
from src.models.normalization import RMSNorm
from src.models.transformer_block import TransformerBlock


class Llamma(nn.Module):
    """
    LLaMA-style decoder-only Transformer.

    Supports:
        - Grouped Query Attention
        - Original RoPE
        - Linear Position Interpolation
        - YaRN
        - Layer-wise KV caching
        - Tied and untied embeddings

    Input:
        input_ids: [B, T]

    Output:
        logits: [B, T, vocab_size]
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        if not isinstance(config, ModelConfig):
            raise TypeError("config must be a ModelConfig instance.")

        if config.vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        if config.hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")

        if config.num_layers <= 0:
            raise ValueError("num_layers must be positive.")

        if config.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")

        self.config = config
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_layers
        self.max_seq_len = config.max_seq_len

        # --------------------------------------------------
        # 1. Token embedding
        # --------------------------------------------------

        self.token_embedding = TokenEmbedding(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
        )

        # --------------------------------------------------
        # 2. Decoder Transformer blocks
        # --------------------------------------------------

        self.layers = nn.ModuleList()

        for layer_id in range(config.num_layers):

            attention = GroupedQueryAttention(
                hidden_dim=config.hidden_size,
                num_query_heads=config.num_attn_heads,
                num_kv_heads=config.num_kv_heads,
                dropout=0.1,
                rope_base=config.rope_theta,
                attention_backend=config.attention_backend,

                # YaRN / Linear PI configuration
                max_position_embeddings=config.max_seq_len,
                rope_scaling_type=config.rope_scaling_type,
                rope_scaling_factor=config.rope_scaling_factor,
                original_max_position_embeddings=(
                    config.original_max_position_embeddings
                ),
                yarn_beta_fast=config.yarn_beta_fast,
                yarn_beta_slow=config.yarn_beta_slow,
                yarn_attention_factor=config.yarn_attention_factor,
            )

            feed_forward = SwiGLU(
                d_model=config.hidden_size,
                hidden_dim=config.intermediate_size,
            )

            norm1 = RMSNorm(
                dim=config.hidden_size,
                eps=config.norm_eps,
            )

            norm2 = RMSNorm(
                dim=config.hidden_size,
                eps=config.norm_eps,
            )

            block = TransformerBlock(
                d_model=config.hidden_size,
                attention=attention,
                feed_forward=feed_forward,
                norm1=norm1,
                norm2=norm2,
            )

            self.layers.append(block)

        # --------------------------------------------------
        # 3. Final RMSNorm
        # --------------------------------------------------

        self.final_norm = RMSNorm(
            dim=config.hidden_size,
            eps=config.norm_eps,
        )

        # --------------------------------------------------
        # 4. Language modeling head
        # --------------------------------------------------

        self.tie_word_emebdding = config.tie_word_embedding

        if self.tie_word_emebdding:
            self.lm_head = TiedLMHead()
        else:
            self.lm_head = nn.Linear(
                config.hidden_size,
                config.vocab_size,
                bias=False,
            )

        # --------------------------------------------------
        # 5. Weight initialization
        # --------------------------------------------------

        residual_projection_names = (
            self._get_residual_projection_names()
        )

        initialize_llama_weights(
            model=self,
            n_layers=config.num_layers,
            init_std=config.embedding_init_std,
            residual_projection_names=residual_projection_names,
        )

        logger.info(
            "Initialized LLaMA | vocab={} | hidden={} | "
            "layers={} | context={} | RoPE={} | "
            "scaling_factor={}",
            config.vocab_size,
            config.hidden_size,
            config.num_layers,
            config.max_seq_len,
            config.rope_scaling_type,
            config.rope_scaling_factor,
        )

    # ------------------------------------------------------
    # Residual projection identification
    # ------------------------------------------------------

    def _get_residual_projection_names(self) -> tuple[str, ...]:
        """Identify attention and MLP residual output projections."""

        residual_suffixes = {"o_proj", "w2"}

        names = tuple(
            name
            for name, module in self.named_modules()
            if isinstance(module, nn.Linear)
            and name.rsplit(".", 1)[-1] in residual_suffixes
        )

        expected_count = 2 * self.num_layers

        if len(names) != expected_count:
            raise ValueError(
                f"Expected {expected_count} residual projections, "
                f"found {len(names)}: {names}."
            )

        return names

    # ------------------------------------------------------
    # Forward
    # ------------------------------------------------------

    
    def forward_hidden_states(
        self,
        input_ids: torch.Tensor,
        past_key_values: tuple | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple]:
        """
        Return final normalized Transformer hidden states.

        Args:
            input_ids: Token IDs with shape [B, T].
            past_key_values: Optional layer-wise K/V cache.
            use_cache: Whether to return updated K/V caches.

        Returns:
            Without cache:
                Hidden states [B, T, hidden_size].

            With cache:
                (hidden_states, present_key_values).
        """
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor.")

        if input_ids.ndim != 2:
            raise ValueError(
                f"Expected input_ids [B,T], got {tuple(input_ids.shape)}."
            )

        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must have dtype torch.long.")

        if not isinstance(use_cache, bool):
            raise TypeError("use_cache must be a boolean.")

        batch_size, seq_len = input_ids.shape

        if batch_size == 0 or seq_len == 0:
            raise ValueError(
                "Batch size and sequence length must be positive."
            )

        if torch.any(input_ids < 0) or torch.any(
            input_ids >= self.vocab_size
        ):
            raise ValueError(
                f"Token IDs must be in [0, {self.vocab_size - 1}]."
            )

        if past_key_values is not None and not use_cache:
            raise ValueError(
                "use_cache=True is required when past_key_values "
                "are provided."
            )

        if use_cache and self.config.attention_backend != "sdpa":
            raise RuntimeError(
                "KV Cache currently supports SDPA only."
            )

        # Validate previous layer caches.
        past_length = 0

        if past_key_values is not None:
            if not isinstance(past_key_values, (tuple, list)):
                raise TypeError(
                    "past_key_values must be a tuple or list."
                )

            if len(past_key_values) != self.num_layers:
                raise ValueError(
                    f"Expected {self.num_layers} layer caches, "
                    f"received {len(past_key_values)}."
                )

            cache_lengths = []
            expected_head_dim = (
                self.hidden_size // self.config.num_attn_heads
            )

            for layer_idx, layer_cache in enumerate(past_key_values):
                if not isinstance(layer_cache, (tuple, list)):
                    raise TypeError(
                        f"Layer {layer_idx} cache must be a K/V pair."
                    )

                if len(layer_cache) != 2:
                    raise ValueError(
                        f"Layer {layer_idx} cache must contain K and V."
                    )

                key, value = layer_cache

                if not isinstance(key, torch.Tensor) or not isinstance(
                    value, torch.Tensor
                ):
                    raise TypeError("Cached K/V must be tensors.")

                if key.ndim != 4 or value.ndim != 4:
                    raise ValueError("Cached K/V must be 4D tensors.")

                if key.shape != value.shape:
                    raise ValueError(
                        f"K/V shape mismatch in layer {layer_idx}."
                    )

                expected_prefix = (
                    batch_size,
                    self.config.num_kv_heads,
                )

                if key.shape[:2] != expected_prefix:
                    raise ValueError(
                        f"Invalid cache batch/head dimensions "
                        f"in layer {layer_idx}."
                    )

                if key.shape[-1] != expected_head_dim:
                    raise ValueError(
                        f"Invalid head dimension in layer {layer_idx}."
                    )

                if key.device != input_ids.device:
                    raise ValueError("Cache and input must share device.")

                if value.device != input_ids.device:
                    raise ValueError("Cache and input must share device.")

                if key.dtype != value.dtype:
                    raise ValueError("Cached K/V dtypes must match.")

                if key.dtype != next(self.parameters()).dtype:
                    raise ValueError(
                        "Cached K/V dtype must match model parameter dtype."
                    )

                cache_lengths.append(key.shape[-2])

            if len(set(cache_lengths)) != 1:
                raise ValueError(
                    "All layer caches must have equal sequence lengths."
                )

            past_length = cache_lengths[0]

        total_length = past_length + seq_len

        if total_length > self.max_seq_len:
            raise ValueError(
                f"Total sequence length {total_length} exceeds "
                f"maximum context length {self.max_seq_len}."
            )

        # Token embeddings.
        hidden_states = self.token_embedding(input_ids)

        # Transformer decoder layers.
        present_key_values = [] if use_cache else None

        for layer_idx, layer in enumerate(self.layers):
            layer_past = (
                past_key_values[layer_idx]
                if past_key_values is not None
                else None
            )

            if use_cache:
                hidden_states, present_key_value = layer(
                    hidden_states,
                    past_key_value=layer_past,
                    use_cache=True,
                )
                present_key_values.append(present_key_value)
            else:
                hidden_states = layer(hidden_states)

        # Final normalized hidden states.
        hidden_states = self.final_norm(hidden_states)

        logger.debug(
            "Hidden states generated | Shape={} | Cache={}",
            tuple(hidden_states.shape),
            use_cache,
        )

        if use_cache:
            return hidden_states, tuple(present_key_values)

        return hidden_states

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: tuple | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple]:
        """
        Execute the language model and return vocabulary logits.

        The existing generation and training interface is preserved.

        Args:
            input_ids: Token IDs [B, T].
            past_key_values: Optional layer-wise K/V cache.
            use_cache: Whether to return updated K/V caches.

        Returns:
            Without cache:
                Logits [B, T, vocab_size].

            With cache:
                (logits, present_key_values).
        """
        outputs = self.forward_hidden_states(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

        if use_cache:
            hidden_states, present_key_values = outputs
        else:
            hidden_states = outputs

        if self.tie_word_emebdding:
            logits = self.lm_head(
                hidden_states,
                self.token_embedding.weight,
            )
        else:
            logits = self.lm_head(hidden_states)

        if use_cache:
            return logits, present_key_values

        return logits


    # ------------------------------------------------------
    # Parameter counting
    # ------------------------------------------------------

    def count_parameters(self) -> dict:
        """Return total and trainable parameter counts."""

        total_params = sum(
            parameter.numel()
            for parameter in self.parameters()
        )

        trainable_params = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "total_parameters_millions": total_params / 1e6,
            "trainable_parameters_millions": trainable_params / 1e6,
        }

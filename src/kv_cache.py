"""
kv_cache.py — KV cache inspection and attention/position tensor helpers.

In autoregressive transformer decoding, each layer stores Key and Value
tensors for all tokens processed so far so they do not have to be recomputed.

Why this module exists:
  - Different versions of Hugging Face Transformers use either DynamicCache
    objects (4.38+ / 5.x) or legacy tuples of (key, value) tensors.
  - Treating `past_key_values` through small helper functions isolates any
    cache-API differences from the rest of the engine.
  - During chunked prefill and decode, the model must know:
      1. How many tokens are already cached (`past_len`).
      2. Which absolute positions the new tokens occupy (`position_ids`).
      3. Which total sequence positions are valid (`attention_mask`).
"""

from __future__ import annotations

import inspect
from typing import Any

import torch


def get_cache_seq_length(past_key_values: Any) -> int:
    """
    Return the number of token positions currently stored in a KV cache.

    Supports:
      - None (no cache yet -> 0)
      - Transformers Cache objects (e.g., DynamicCache) via `.get_seq_length()`
      - Custom test caches exposing `.seq_len`
      - Legacy tuple/list format `((k_layer0, v_layer0), ...)`
    """
    if past_key_values is None:
        return 0

    # Modern Transformers Cache API (DynamicCache, StaticCache, etc.)
    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())

    # Lightweight mock caches used in unit tests
    if hasattr(past_key_values, "seq_len"):
        return int(past_key_values.seq_len)

    # Legacy tuple-of-tuples format: shape [batch, num_heads, seq_len, head_dim]
    if isinstance(past_key_values, (tuple, list)) and len(past_key_values) > 0:
        first_layer = past_key_values[0]
        if isinstance(first_layer, (tuple, list)) and len(first_layer) > 0:
            return int(first_layer[0].shape[2])

    return 0


def build_attention_mask(total_seq_len: int, device: str | torch.device) -> torch.Tensor:
    """
    Create an all-ones attention mask of shape [1, total_seq_len].

    For a single-request forward pass without padding, every cached token plus
    every new token in the current chunk is valid (1). Causal masking (preventing
    tokens from attending to future tokens) is handled internally by Qwen2.
    """
    return torch.ones((1, total_seq_len), dtype=torch.long, device=device)


def build_position_ids(
    start_pos: int,
    length: int,
    device: str | torch.device,
) -> torch.Tensor:
    """
    Create absolute position indices of shape [1, length] for RoPE embeddings.

    Example: if 128 prompt tokens are already cached (`start_pos=128`) and we
    are running a 64-token chunk (`length=64`), position_ids are [128..191].
    """
    return torch.arange(
        start_pos,
        start_pos + length,
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)


def build_cache_position(
    start_pos: int,
    length: int,
    device: str | torch.device,
) -> torch.Tensor:
    """
    Create 1-D `cache_position` indices of shape [length] used by Transformers
    Cache objects to place new K/V entries at exact sequence offsets.
    """
    return torch.arange(
        start_pos,
        start_pos + length,
        dtype=torch.long,
        device=device,
    )


def supports_cache_position(model: Any) -> bool:
    """
    Inspect `model.forward` once to check if it accepts `cache_position`.

    Real Hugging Face Qwen2ForCausalLM models accept `cache_position`; tiny
    synthetic test models might only accept `(input_ids, past_key_values, ...)`.
    """
    forward_fn = getattr(model, "forward", None)
    if forward_fn is None:
        return False

    try:
        params = inspect.signature(forward_fn).parameters
    except (TypeError, ValueError):
        return False

    if "cache_position" in params:
        return True

    return any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in params.values()
    )

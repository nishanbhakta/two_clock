"""
kv_cache.py — KV cache inspection, batching, and attention/position tensor helpers.

In autoregressive transformer decoding, each layer stores Key and Value
tensors for all tokens processed so far so they do not have to be recomputed.

This module provides:
  - Version-safe sequence length inspection (`get_cache_seq_length`)
  - Attention mask, position_ids, and cache_position builders
  - Left-padded batched `DynamicCache` packing and per-request scatter updates
    so multiple decoding streams of different lengths can share one GPU forward
    pass while each request retains an independent unpadded KV cache.
"""

from __future__ import annotations

import inspect
from typing import Any

import torch
import torch.nn.functional as F


class BatchedMockCache:
    """Lightweight batched cache wrapper used when unit tests use mock caches."""

    def __init__(self, caches: list[Any], past_lengths: list[int]) -> None:
        self.caches = caches
        self.past_lengths = past_lengths
        self.seq_len = max(past_lengths) if past_lengths else 0

    def get_seq_length(self) -> int:
        return self.seq_len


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

    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())

    if hasattr(past_key_values, "seq_len"):
        return int(past_key_values.seq_len)

    if isinstance(past_key_values, (tuple, list)) and len(past_key_values) > 0:
        first_layer = past_key_values[0]
        if isinstance(first_layer, (tuple, list)) and len(first_layer) > 0:
            return int(first_layer[0].shape[2])

    return 0


def build_attention_mask(total_seq_len: int, device: str | torch.device) -> torch.Tensor:
    """Create an all-ones attention mask of shape [1, total_seq_len]."""
    return torch.ones((1, total_seq_len), dtype=torch.long, device=device)


def build_position_ids(
    start_pos: int,
    length: int,
    device: str | torch.device,
) -> torch.Tensor:
    """Create absolute position indices of shape [1, length] for RoPE embeddings."""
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
    """Create 1-D `cache_position` indices of shape [length]."""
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


def build_batched_decode_inputs(
    past_lengths: list[int],
    token_ids: list[int],
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build batched tensors for left-padded decode across `B` requests:
      - input_ids:      [B, 1]
      - attention_mask: [B, max_past_len + 1] (0 on left padding, 1 on valid tokens)
      - position_ids:   [B, 1] (each request's own next absolute token position)
      - cache_position: [1]    ([max_past_len])
    """
    batch_size = len(past_lengths)
    max_past_len = max(past_lengths)

    input_ids = torch.tensor([[tok] for tok in token_ids], dtype=torch.long, device=device)
    position_ids = torch.tensor([[seq_len] for seq_len in past_lengths], dtype=torch.long, device=device)
    cache_position = torch.tensor([max_past_len], dtype=torch.long, device=device)

    # Start with ones and zero out only left-pad regions for shorter requests.
    attention_mask = torch.ones((batch_size, max_past_len + 1), dtype=torch.long, device=device)
    for row_idx, seq_len in enumerate(past_lengths):
        pad_len = max_past_len - seq_len
        if pad_len > 0:
            attention_mask[row_idx, :pad_len] = 0

    return input_ids, attention_mask, position_ids, cache_position


def build_batched_cache(
    caches: list[Any],
    model_config: Any = None,
) -> tuple[Any, list[int]]:
    """
    Pack a list of single-request KV caches into one left-padded batched cache.

    Returns `(batched_cache, past_lengths)`.
    """
    past_lengths = [get_cache_seq_length(c) for c in caches]
    max_past_len = max(past_lengths)

    first = caches[0]
    if hasattr(first, "layers"):
        from transformers import DynamicCache

        batched = DynamicCache(config=model_config) if model_config is not None else DynamicCache()
        num_layers = len(first.layers)
        for layer_idx in range(num_layers):
            keys_list = []
            vals_list = []
            for cache, seq_len in zip(caches, past_lengths):
                layer = cache.layers[layer_idx]
                k = layer.keys
                v = layer.values
                pad_len = max_past_len - seq_len
                if pad_len > 0:
                    k = F.pad(k, (0, 0, pad_len, 0))
                    v = F.pad(v, (0, 0, pad_len, 0))
                keys_list.append(k)
                vals_list.append(v)
            batched.update(torch.cat(keys_list, dim=0), torch.cat(vals_list, dim=0), layer_idx)
        return batched, past_lengths

    # Synthetic mock cache path for unit tests
    return BatchedMockCache(caches, past_lengths), past_lengths


def scatter_batched_cache_updates(
    per_req_caches: list[Any],
    batched_cache: Any,
    indices: list[int] | None = None,
) -> None:
    """
    Copy only the newly appended decode KV entry (`[:, :, -1:, :]`) from the
    batched forward back into selected requests' independent unpadded caches.
    """
    target_indices = list(range(len(per_req_caches))) if indices is None else indices
    if not target_indices:
        return

    if hasattr(batched_cache, "layers"):
        num_layers = len(batched_cache.layers)
        for layer_idx in range(num_layers):
            batch_layer = batched_cache.layers[layer_idx]
            all_new_k = batch_layer.keys[:, :, -1:, :]
            all_new_v = batch_layer.values[:, :, -1:, :]
            for batch_idx in target_indices:
                per_req_caches[batch_idx].update(
                    all_new_k[batch_idx : batch_idx + 1],
                    all_new_v[batch_idx : batch_idx + 1],
                    layer_idx,
                )
        return

    if isinstance(batched_cache, BatchedMockCache):
        for batch_idx in target_indices:
            per_req_caches[batch_idx] = batched_cache.caches[batch_idx]


def scatter_batched_slice_updates(
    per_req_caches: list[Any],
    batched_cache: Any,
    max_past_len: int,
    keep_counts: list[int],
) -> None:
    """
    Copy variable-length accepted speculative slices (`[max_past_len : max_past_len + keep]`)
    from a batched `[B, S]` forward back into each request's unpadded cache.
    """
    if not any(k > 0 for k in keep_counts):
        return

    if hasattr(batched_cache, "layers"):
        num_layers = len(batched_cache.layers)
        for layer_idx in range(num_layers):
            batch_layer = batched_cache.layers[layer_idx]
            keys_all = batch_layer.keys
            vals_all = batch_layer.values
            for batch_idx, keep in enumerate(keep_counts):
                if keep <= 0:
                    continue
                end_pos = max_past_len + keep
                per_req_caches[batch_idx].update(
                    keys_all[batch_idx : batch_idx + 1, :, max_past_len:end_pos, :],
                    vals_all[batch_idx : batch_idx + 1, :, max_past_len:end_pos, :],
                    layer_idx,
                )
        return

    if isinstance(batched_cache, BatchedMockCache):
        for batch_idx, keep in enumerate(keep_counts):
            if keep > 0:
                per_req_caches[batch_idx] = batched_cache.caches[batch_idx]

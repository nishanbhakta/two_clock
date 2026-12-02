"""
inference.py — Shared single-request forward execution and greedy token selection.

Both chunked prefill and single-token decode invoke the target model with one
request (`batch_size = 1`) inside `torch.inference_mode()`. Centralizing that
path here avoids duplicated forward logic across `prefill.py` and `decode.py`.
"""

from __future__ import annotations

from typing import Any

import torch

from src.kv_cache import (
    build_attention_mask,
    build_cache_position,
    build_position_ids,
    get_cache_seq_length,
)


def select_greedy_token(logits_1d: torch.Tensor) -> int:
    """
    Pick the next token ID via greedy argmax, breaking ties toward the lowest ID.

    Args:
        logits_1d: 1-D tensor of shape [vocab_size].

    Returns:
        Python integer token ID.

    Note on tie-breaking:
        PyTorch's `torch.argmax` on a 1-D tensor returns the smallest index
        achieving the maximum value, matching the benchmark tie-breaking rule.
    """
    if logits_1d.ndim != 1:
        raise ValueError(f"Expected 1-D logits tensor, got shape {tuple(logits_1d.shape)}")
    return int(torch.argmax(logits_1d).item())


def forward_single_request(
    model: Any,
    token_ids: list[int],
    past_key_values: Any,
    device: str | torch.device,
    use_cache_position: bool = True,
) -> tuple[torch.Tensor, Any]:
    """
    Run one single-request forward pass (`batch_size = 1`) with KV cache reuse.

    Args:
        model: Target Qwen2ForCausalLM (or compatible test model) in eval mode.
        token_ids: Token IDs for the current prefill chunk or single decode step.
        past_key_values: Existing KV cache (`None` for the first prefill chunk).
        device: Target device (`"cuda"` or `"cpu"`).
        use_cache_position: Whether to pass `cache_position` to `model(...)`.

    Returns:
        (logits, updated_past_key_values)
    """
    if not token_ids:
        raise ValueError("token_ids must be non-empty for forward_single_request().")

    past_len = get_cache_seq_length(past_key_values)
    seq_len = len(token_ids)

    input_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)
    attention_mask = build_attention_mask(past_len + seq_len, device)
    position_ids = build_position_ids(past_len, seq_len, device)

    forward_kwargs: dict[str, Any] = {
        "input_ids": input_tensor,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "past_key_values": past_key_values,
        "use_cache": True,
    }
    if use_cache_position:
        forward_kwargs["cache_position"] = build_cache_position(past_len, seq_len, device)

    try:
        # inference_mode disables autograd tracking and version counters for
        # lower memory overhead and faster forward execution.
        with torch.inference_mode():
            outputs = model(**forward_kwargs)
    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise RuntimeError(
            f"CUDA out of memory during single-request forward "
            f"(past_len={past_len}, seq_len={seq_len})."
        ) from exc

    return outputs.logits, outputs.past_key_values

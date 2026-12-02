"""
prefill.py — Chunked prefill execution for a single request.

In baseline mode, each prefill call processes up to `chunk_size` (128) prompt
tokens for one request. Only the final prefill chunk produces a committed token:
its last-position logits determine the first generated token, which is then fed
into the first decode step.
"""

from __future__ import annotations

from typing import Any

import torch

from src.inference import forward_single_request, select_greedy_token
from src.request_manager import RequestState, RequestStatus


def run_prefill_chunk(
    model: Any,
    state: RequestState,
    chunk_size: int,
    device: str | torch.device,
    use_cache_position: bool = True,
) -> tuple[int | None, int]:
    """
    Advance a request's prompt prefill by up to `chunk_size` tokens.

    Args:
        model: Target causal LM.
        state: Request currently in `RequestStatus.PREFILL`.
        chunk_size: Maximum prompt tokens to process in this forward pass.
        device: Device where the model resides.
        use_cache_position: Whether `model.forward` accepts `cache_position`.

    Returns:
        (committed_token_id, processed_tokens):
          - `committed_token_id` is an integer if this chunk completed the prompt
            (the first generated token), or `None` if more prompt tokens remain.
          - `processed_tokens` is the number of prompt tokens processed in this chunk.
    """
    if state.status != RequestStatus.PREFILL:
        raise ValueError(
            f"Request {state.request_id!r} is in status {state.status}, expected PREFILL."
        )
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    start = state.prefilled_tokens
    end = min(start + chunk_size, state.prompt_len)
    chunk_ids = state.prompt_ids[start:end]

    logits, updated_cache = forward_single_request(
        model=model,
        token_ids=chunk_ids,
        past_key_values=state.past_key_values,
        device=device,
        use_cache_position=use_cache_position,
    )

    state.past_key_values = updated_cache
    state.prefilled_tokens = end
    processed_tokens = end - start

    # Only commit the first generated token once the entire prompt is prefilled.
    if not state.is_prefill_complete:
        return None, processed_tokens

    first_token_logits = logits[0, -1, :]
    first_token_id = select_greedy_token(first_token_logits)

    state.pending_token_id = first_token_id
    state.generated_count += 1

    # EOS does NOT terminate generation early; only reaching output_tokens does.
    if state.is_finished:
        state.status = RequestStatus.FINISHED
    else:
        state.status = RequestStatus.DECODE

    return first_token_id, processed_tokens

"""
decode.py — Single-token autoregressive decode execution for one request.

After prefill finishes and commits token #1, each decode forward takes only the
most recently committed token (`[1, 1]`) along with the request's KV cache,
extends the cache by 1 position, and predicts the next greedy token.
"""

from __future__ import annotations

from typing import Any

import torch

from src.inference import forward_single_request, select_greedy_token
from src.request_manager import RequestState, RequestStatus


def run_decode_step(
    model: Any,
    state: RequestState,
    device: str | torch.device,
    use_cache_position: bool = True,
) -> int:
    """
    Generate one token for an already-decoding request.

    Args:
        model: Target causal LM.
        state: Request currently in `RequestStatus.DECODE`.
        device: Device where the model resides.
        use_cache_position: Whether `model.forward` accepts `cache_position`.

    Returns:
        The newly committed integer token ID.
    """
    if state.status != RequestStatus.DECODE:
        raise ValueError(
            f"Request {state.request_id!r} is in status {state.status}, expected DECODE."
        )
    if state.pending_token_id is None:
        raise ValueError(f"Request {state.request_id!r} has no pending_token_id to decode.")

    logits, updated_cache = forward_single_request(
        model=model,
        token_ids=[state.pending_token_id],
        past_key_values=state.past_key_values,
        device=device,
        use_cache_position=use_cache_position,
    )

    next_token_logits = logits[0, -1, :]
    next_token_id = select_greedy_token(next_token_logits)

    state.past_key_values = updated_cache
    state.pending_token_id = next_token_id
    state.generated_count += 1

    # EOS is treated as an ordinary token; stop only at `output_tokens`.
    if state.is_finished:
        state.status = RequestStatus.FINISHED

    return next_token_id

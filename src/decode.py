"""
decode.py — Single-request and batched autoregressive decode execution.

After prefill finishes and commits token #1:
  - `run_decode_step`: advances one request by 1 token (`batch_size = 1`).
  - `group_decode_buckets`: groups decoding requests into tight sequence-length
    buckets so short streams (e.g., 128-token steady streams) are never padded
    out to 768+ tokens alongside long prompts.
  - `run_batched_decode_step`: batches requests in one `[B, 1]` forward pass
    and verifies any rare FP16 near-tie logit row (`top1 - top2 <= tie_guard_margin`)
    with an exact unpadded `batch=1` forward so exact greedy output is preserved.
"""

from __future__ import annotations

from typing import Any

import torch

from src.inference import forward_single_request, select_greedy_token
from src.kv_cache import (
    build_batched_cache,
    build_batched_decode_inputs,
    get_cache_seq_length,
    scatter_batched_cache_updates,
)
from src.request_manager import RequestState, RequestStatus
from src.row_decode import (
    commit_row_kv_slices,
    run_row_batched_forward,
    supports_row_decode,
)


DEFAULT_MAX_DECODE_PAD = 64
DEFAULT_TIE_GUARD_MARGIN = 0.20


def group_decode_buckets(
    states: list[RequestState],
    max_pad: int = DEFAULT_MAX_DECODE_PAD,
) -> list[list[RequestState]]:
    """
    Partition `states` into buckets where `max(seq_len) - min(seq_len) <= max_pad`.

    Preserves the earliest-admission order across buckets and admission order
    within each bucket.
    """
    if len(states) <= 1:
        return [states] if states else []

    annotated = sorted(
        enumerate(states),
        key=lambda item: (get_cache_seq_length(item[1].past_key_values), item[0]),
    )
    buckets_with_order: list[tuple[int, list[tuple[int, RequestState]]]] = []

    current: list[tuple[int, RequestState]] = []
    bucket_min_len = 0
    for orig_idx, state in annotated:
        seq_len = get_cache_seq_length(state.past_key_values)
        if not current:
            current = [(orig_idx, state)]
            bucket_min_len = seq_len
        elif seq_len - bucket_min_len <= max_pad:
            current.append((orig_idx, state))
        else:
            min_orig = min(idx for idx, _ in current)
            buckets_with_order.append((min_orig, sorted(current, key=lambda x: x[0])))
            current = [(orig_idx, state)]
            bucket_min_len = seq_len

    if current:
        min_orig = min(idx for idx, _ in current)
        buckets_with_order.append((min_orig, sorted(current, key=lambda x: x[0])))

    buckets_with_order.sort(key=lambda item: item[0])
    return [[state for _, state in items] for _, items in buckets_with_order]


def run_decode_step(
    model: Any,
    state: RequestState,
    device: str | torch.device,
    use_cache_position: bool = True,
) -> int:
    """Generate one token for a single already-decoding request (`batch_size = 1`)."""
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

    next_token_id = select_greedy_token(logits[0, -1, :])

    state.past_key_values = updated_cache
    state.pending_token_id = next_token_id
    state.generated_tokens.append(next_token_id)
    state.generated_count += 1

    # EOS is treated as an ordinary token; stop only at `output_tokens`.
    if state.is_finished:
        state.status = RequestStatus.FINISHED

    return next_token_id


def run_batched_decode_step(
    model: Any,
    states: list[RequestState],
    device: str | torch.device,
    use_cache_position: bool = True,
    tie_guard_margin: float = DEFAULT_TIE_GUARD_MARGIN,
) -> tuple[list[int], int]:
    """
    Generate one token for each request in `states` using one batched forward,
    falling back to `batch=1` only for any row with an FP16 near-tie margin.

    Uses GEMM-batched linear layers + unpadded per-request `q_len=1` attention
    (`run_row_batched_forward`) for real Qwen2 + `DynamicCache` models so left-
    padding SDPA drift and per-step batched KV copies are avoided cleanly.

    Returns `(committed_token_ids, forward_calls_executed)`.
    """
    if not states:
        return [], 0
    if len(states) == 1:
        return [run_decode_step(model, states[0], device, use_cache_position)], 1

    pending_tokens: list[int] = []
    per_req_caches: list[Any] = []
    for state in states:
        if state.status != RequestStatus.DECODE:
            raise ValueError(
                f"Request {state.request_id!r} is in status {state.status}, expected DECODE."
            )
        if state.pending_token_id is None:
            raise ValueError(f"Request {state.request_id!r} has no pending_token_id to decode.")
        pending_tokens.append(state.pending_token_id)
        per_req_caches.append(state.past_key_values)

    use_row_path = supports_row_decode(model, per_req_caches)
    pending_kv = None
    batched_outputs_kv = None

    if use_row_path:
        past_lengths = [get_cache_seq_length(c) for c in per_req_caches]
        groups = [(c, idx, idx + 1) for idx, c in enumerate(per_req_caches)]
        try:
            logits_last, pending_kv = run_row_batched_forward(
                model=model,
                row_token_ids=pending_tokens,
                row_positions=past_lengths,
                groups=groups,
                device=device,
            )
        except torch.cuda.OutOfMemoryError as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise RuntimeError(
                f"CUDA out of memory during row-batched decode (batch={len(states)}, "
                f"max_past_len={max(past_lengths)})."
            ) from exc
    else:
        model_config = getattr(model, "config", None)
        batched_cache, past_lengths = build_batched_cache(per_req_caches, model_config=model_config)
        input_ids, attention_mask, position_ids, cache_position = build_batched_decode_inputs(
            past_lengths=past_lengths,
            token_ids=pending_tokens,
            device=device,
        )

        forward_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "past_key_values": batched_cache,
            "use_cache": True,
        }
        if use_cache_position:
            forward_kwargs["cache_position"] = cache_position

        try:
            with torch.inference_mode():
                outputs = model(**forward_kwargs)
        except torch.cuda.OutOfMemoryError as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise RuntimeError(
                f"CUDA out of memory during batched decode (batch={len(states)}, "
                f"max_past_len={max(past_lengths)})."
            ) from exc

        logits_last = outputs.logits[:, -1, :]
        batched_outputs_kv = outputs.past_key_values

    forward_calls = 1

    # Check top-2 logit margins so rare FP16 ties/near-ties are verified with exact batch=1.
    top2_vals, _ = torch.topk(logits_last, k=min(2, logits_last.shape[-1]), dim=-1)
    safe_indices: list[int] = []
    ambiguous_indices: list[int] = []

    if top2_vals.shape[-1] == 2 and tie_guard_margin > 0.0:
        margins = (top2_vals[:, 0] - top2_vals[:, 1]).tolist()
        for idx, margin in enumerate(margins):
            if float(margin) <= tie_guard_margin:
                ambiguous_indices.append(idx)
            else:
                safe_indices.append(idx)
    else:
        safe_indices = list(range(len(states)))

    # Commit KV updates ONLY for clear-margin rows; ambiguous rows keep untouched caches.
    if use_row_path:
        keep_counts = [1 if i in set(safe_indices) else 0 for i in range(len(states))]
        commit_row_kv_slices(per_req_caches, pending_kv, keep_counts)
    else:
        scatter_batched_cache_updates(per_req_caches, batched_outputs_kv, indices=safe_indices)

    committed: list[int] = [0] * len(states)
    for idx in safe_indices:
        state = states[idx]
        next_token_id = select_greedy_token(logits_last[idx])
        state.past_key_values = per_req_caches[idx]
        state.pending_token_id = next_token_id
        state.generated_tokens.append(next_token_id)
        state.generated_count += 1
        if state.is_finished:
            state.status = RequestStatus.FINISHED
        committed[idx] = next_token_id

    # Re-verify only ambiguous near-tie rows on their untouched unpadded caches (M=1).
    for idx in ambiguous_indices:
        committed[idx] = run_decode_step(model, states[idx], device, use_cache_position)
        forward_calls += 1

    return committed, forward_calls

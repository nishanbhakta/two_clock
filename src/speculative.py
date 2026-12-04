"""
speculative.py — Zero-VRAM prompt-lookup speculative drafting and target verification.

Instead of loading a second draft model or generating only 1 token per decode
step, prompt-lookup searches the request's seen tokens (prompt + generated so far)
for matching trailing n-grams and proposes up to `max_draft` candidate tokens.
One target forward pass verifies `[pending_token_id, d_1, ..., d_k]` in parallel:
  - Every matching greedy token (plus the first mismatch/bonus token) is committed
    in a single step, up to `MAX_COMMITS_PER_STEP` (8).
  - Rejected tail KV entries are cropped immediately via `DynamicCache.crop(-n)`.
  - Any rare FP16 near-tie margin (`top1 - top2 <= tie_guard_margin`) stops
    speculation at that position and verifies with exact `batch=1` 1-token decode.
"""

from __future__ import annotations

from typing import Any

import torch

from config import MAX_COMMITS_PER_STEP
from src.decode import DEFAULT_TIE_GUARD_MARGIN, run_batched_decode_step, run_decode_step
from src.inference import select_greedy_token
from src.kv_cache import (
    build_attention_mask,
    build_batched_cache,
    build_cache_position,
    build_position_ids,
    get_cache_seq_length,
    scatter_batched_slice_updates,
)
from src.request_manager import RequestState, RequestStatus


def propose_lookup_tokens(
    context_tokens: list[int],
    max_draft: int,
    min_ngram: int = 2,
    max_ngram: int = 4,
) -> list[int]:
    """
    Find the longest recent trailing n-gram match in `context_tokens` and return
    up to `max_draft` continuation tokens.
    """
    if max_draft <= 0 or len(context_tokens) < min_ngram + 1:
        return []

    ctx_len = len(context_tokens)
    for n in range(min(max_ngram, ctx_len - 1), min_ngram - 1, -1):
        pattern = context_tokens[ctx_len - n :]
        # Search backward so the most recent matching context wins.
        for start in range(ctx_len - n - 1, -1, -1):
            if context_tokens[start : start + n] == pattern:
                cand_start = start + n
                # Do not copy past the end of previously observed tokens
                cand_end = min(cand_start + max_draft, ctx_len)
                if cand_end > cand_start:
                    return context_tokens[cand_start:cand_end]
    return []


def crop_cache_tail(past_key_values: Any, tokens_to_remove: int) -> None:
    """Roll back `tokens_to_remove` rejected tail KV entries in-place."""
    if tokens_to_remove <= 0 or past_key_values is None:
        return

    if hasattr(past_key_values, "crop"):
        # Transformers 5.x expects a negative count to remove tail tokens.
        past_key_values.crop(-tokens_to_remove)
        return

    if hasattr(past_key_values, "seq_len"):
        past_key_values.seq_len = max(0, past_key_values.seq_len - tokens_to_remove)
        if hasattr(past_key_values, "tokens"):
            past_key_values.tokens = past_key_values.tokens[:-tokens_to_remove]


def run_speculative_decode_step(
    model: Any,
    state: RequestState,
    device: str | torch.device,
    max_draft: int = 6,
    use_cache_position: bool = True,
    tie_guard_margin: float = DEFAULT_TIE_GUARD_MARGIN,
) -> tuple[list[int], int]:
    """
    Propose lookup tokens for a single decoding request and verify them in one
    target forward pass.

    Returns `(committed_token_ids, target_forward_calls)`.
    """
    if state.status != RequestStatus.DECODE:
        raise ValueError(
            f"Request {state.request_id!r} is in status {state.status}, expected DECODE."
        )
    if state.pending_token_id is None:
        raise ValueError(f"Request {state.request_id!r} has no pending_token_id.")

    remaining_budget = state.output_tokens - state.generated_count
    allowed_commits = min(MAX_COMMITS_PER_STEP, remaining_budget)
    draft_limit = min(max_draft, max(0, allowed_commits - 1))

    context_tokens = state.prompt_ids + state.generated_tokens
    draft_tokens = propose_lookup_tokens(context_tokens, max_draft=draft_limit)

    if not draft_tokens:
        tok = run_decode_step(model, state, device, use_cache_position=use_cache_position)
        return [tok], 1

    # Verify [pending_token_id, d_1, ..., d_k] in one target forward pass.
    verify_ids = [state.pending_token_id] + draft_tokens
    past_len = get_cache_seq_length(state.past_key_values)
    seq_len = len(verify_ids)

    input_tensor = torch.tensor([verify_ids], dtype=torch.long, device=device)
    attention_mask = build_attention_mask(past_len + seq_len, device)
    position_ids = build_position_ids(past_len, seq_len, device)

    forward_kwargs: dict[str, Any] = {
        "input_ids": input_tensor,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "past_key_values": state.past_key_values,
        "use_cache": True,
    }
    if use_cache_position:
        forward_kwargs["cache_position"] = build_cache_position(past_len, seq_len, device)

    try:
        with torch.inference_mode():
            outputs = model(**forward_kwargs)
    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise RuntimeError("CUDA out of memory during speculative verification.") from exc

    updated_cache = outputs.past_key_values
    logits = outputs.logits[0]  # [seq_len, vocab_size]

    # Check top-2 logit margins so any FP16 near-tie falls back to exact seq_len=1 decode.
    top2_vals, _ = torch.topk(logits, k=min(2, logits.shape[-1]), dim=-1)
    margins = (
        (top2_vals[:, 0] - top2_vals[:, 1]).tolist()
        if top2_vals.shape[-1] == 2 and tie_guard_margin > 0.0
        else [float("inf")] * seq_len
    )

    committed: list[int] = []
    matched_drafts = 0
    forward_calls = 1
    need_exact_fallback = False

    for pos in range(seq_len):
        if float(margins[pos]) <= tie_guard_margin:
            # Roll back from `pos` onward and resolve position `pos` via exact 1-token forward.
            need_exact_fallback = True
            break

        target_tok = select_greedy_token(logits[pos])
        committed.append(target_tok)
        state.generated_tokens.append(target_tok)
        state.generated_count += 1
        state.pending_token_id = target_tok

        if state.is_finished:
            state.status = RequestStatus.FINISHED
            break

        if pos < len(draft_tokens) and target_tok == draft_tokens[pos]:
            matched_drafts += 1
        else:
            break

    if need_exact_fallback:
        # Keep only `[old_pending] + accepted_before_tie` (`len(committed)` tokens),
        # so `state.pending_token_id` is NOT duplicated when `run_decode_step` runs.
        reject_count = seq_len - len(committed)
        crop_cache_tail(updated_cache, reject_count)
        state.past_key_values = updated_cache
        # Now `state.pending_token_id` holds the token right before the ambiguous position.
        exact_tok = run_decode_step(model, state, device, use_cache_position=use_cache_position)
        committed.append(exact_tok)
        forward_calls += 1
        return committed, forward_calls

    if state.is_finished:
        state.past_key_values = updated_cache
        return committed, forward_calls

    # Keep `[pending_tok] + matched_drafts` (`1 + matched_drafts` tokens) in cache.
    reject_count = len(draft_tokens) - matched_drafts
    crop_cache_tail(updated_cache, reject_count)
    state.past_key_values = updated_cache
    return committed, forward_calls


def run_batched_speculative_step(
    model: Any,
    states: list[RequestState],
    device: str | torch.device,
    max_draft: int = 6,
    use_cache_position: bool = True,
    tie_guard_margin: float = DEFAULT_TIE_GUARD_MARGIN,
) -> tuple[list[list[int]], int]:
    """
    Batched prompt-lookup speculative verification across a length bucket.

    When no request in the bucket finds a lookup match (`k_max == 0`), delegates
    directly to `run_batched_decode_step` with zero extra work.
    """
    if not states:
        return [], 0
    if len(states) == 1:
        toks, calls = run_speculative_decode_step(
            model=model,
            state=states[0],
            device=device,
            max_draft=max_draft,
            use_cache_position=use_cache_position,
            tie_guard_margin=tie_guard_margin,
        )
        return [toks], calls

    drafts_per_req: list[list[int]] = []
    per_req_caches: list[Any] = []
    for state in states:
        if state.status != RequestStatus.DECODE:
            raise ValueError(
                f"Request {state.request_id!r} is in status {state.status}, expected DECODE."
            )
        if state.pending_token_id is None:
            raise ValueError(f"Request {state.request_id!r} has no pending_token_id.")
        allowed_commits = min(MAX_COMMITS_PER_STEP, state.remaining_output_tokens)
        draft_limit = min(max_draft, max(0, allowed_commits - 1))
        drafts = propose_lookup_tokens(
            state.prompt_ids + state.generated_tokens,
            max_draft=draft_limit,
        )
        drafts_per_req.append(drafts)
        per_req_caches.append(state.past_key_values)

    k_max = max(len(d) for d in drafts_per_req)
    if k_max == 0:
        tokens, calls = run_batched_decode_step(
            model=model,
            states=states,
            device=device,
            use_cache_position=use_cache_position,
            tie_guard_margin=tie_guard_margin,
        )
        return [[t] for t in tokens], calls

    seq_len = 1 + k_max
    model_config = getattr(model, "config", None)
    batched_cache, past_lengths = build_batched_cache(per_req_caches, model_config=model_config)
    max_past_len = max(past_lengths)
    batch_size = len(states)

    # Pad shorter draft tails with 0; causal masking ensures dummy tails cannot affect earlier positions.
    rows = [
        [state.pending_token_id] + drafts + [0] * (k_max - len(drafts))
        for state, drafts in zip(states, drafts_per_req)
    ]
    input_ids = torch.tensor(rows, dtype=torch.long, device=device)

    attention_mask = torch.ones((batch_size, max_past_len + seq_len), dtype=torch.long, device=device)
    for row_idx, past_len in enumerate(past_lengths):
        pad_len = max_past_len - past_len
        if pad_len > 0:
            attention_mask[row_idx, :pad_len] = 0

    position_ids = torch.stack(
        [torch.arange(past_len, past_len + seq_len, dtype=torch.long, device=device) for past_len in past_lengths]
    )

    forward_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "past_key_values": batched_cache,
        "use_cache": True,
    }
    if use_cache_position:
        forward_kwargs["cache_position"] = torch.arange(
            max_past_len,
            max_past_len + seq_len,
            dtype=torch.long,
            device=device,
        )

    try:
        with torch.inference_mode():
            outputs = model(**forward_kwargs)
    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise RuntimeError(
            f"CUDA out of memory during batched speculative verification "
            f"(batch={batch_size}, seq_len={seq_len})."
        ) from exc

    forward_calls = 1
    logits_all = outputs.logits  # [B, seq_len, vocab_size]
    top2_vals, _ = torch.topk(logits_all, k=min(2, logits_all.shape[-1]), dim=-1)

    committed_all: list[list[int]] = []
    keep_counts: list[int] = []
    fallback_indices: list[int] = []

    for idx, (state, drafts) in enumerate(zip(states, drafts_per_req)):
        row_committed: list[int] = []
        matched_drafts = 0
        hit_near_tie = False
        valid_positions = 1 + len(drafts)

        for pos in range(valid_positions):
            if top2_vals.shape[-1] == 2 and tie_guard_margin > 0.0:
                margin = float((top2_vals[idx, pos, 0] - top2_vals[idx, pos, 1]).item())
                if margin <= tie_guard_margin:
                    hit_near_tie = True
                    break

            target_tok = select_greedy_token(logits_all[idx, pos])
            row_committed.append(target_tok)
            state.generated_tokens.append(target_tok)
            state.generated_count += 1
            state.pending_token_id = target_tok

            if state.is_finished:
                state.status = RequestStatus.FINISHED
                break

            if pos < len(drafts) and target_tok == drafts[pos]:
                matched_drafts += 1
            else:
                break

        committed_all.append(row_committed)
        if state.is_finished:
            keep_counts.append(0)
        elif hit_near_tie:
            # Keep only `[old_pending] + accepted_before_tie` (`len(row_committed)` tokens).
            keep_counts.append(len(row_committed))
            fallback_indices.append(idx)
        else:
            keep_counts.append(1 + matched_drafts)

    scatter_batched_slice_updates(
        per_req_caches=per_req_caches,
        batched_cache=outputs.past_key_values,
        max_past_len=max_past_len,
        keep_counts=keep_counts,
    )

    for idx, state in enumerate(states):
        if not state.is_finished:
            state.past_key_values = per_req_caches[idx]

    for idx in fallback_indices:
        exact_tok = run_decode_step(model, states[idx], device, use_cache_position=use_cache_position)
        committed_all[idx].append(exact_tok)
        forward_calls += 1

    return committed_all, forward_calls

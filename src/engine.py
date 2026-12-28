"""
engine.py — Target-only baseline inference engine implementing `step(arrivals, emit)`.

This module connects `RequestManager`, `BaselineScheduler`, `prefill`, and `decode`
behind the exact competition driver contract:

    engine.step(arrivals, emit) -> None

Every `BaselineEngine` instance starts with completely empty request queues and
KV cache state, never modifies or reloads the provided target model, and emits
committed integer token IDs synchronously via `emit(request_id, token_id)`.
"""

from __future__ import annotations

from typing import Any, Callable

from config import BASELINE_PREFILL_CHUNK_SIZE, MAX_ACTIVE_REQUESTS
from src.decode import group_decode_buckets, run_batched_decode_step, run_decode_step
from src.kv_cache import supports_cache_position
from src.prefill import run_prefill_chunk
from src.prefix_cache import PrefixCache
from src.request_manager import RequestManager
from src.row_decode import supports_row_decode
from src.scheduler import AdaptiveChunkScheduler, BaselineScheduler
from src.speculative import run_batched_speculative_step


class BaselineEngine:
    """
    Inference engine implementing `step(arrivals, emit)` across all variants.

    - `baseline`: fixed 128-token prefill chunks, 1 request per forward.
    - `ablation`: length-bucketed batched decode + adaptive 64/128/256 chunks.
    - `optimized`: batched speculative prompt-lookup verification + intra-replay
      prefix KV reuse + adaptive 32/128/256 chunks.
    """

    def __init__(
        self,
        target: Any,
        device: str = "cuda",
        eos_id: int | None = None,
        max_active: int = MAX_ACTIVE_REQUESTS,
        prefill_chunk_size: int = BASELINE_PREFILL_CHUNK_SIZE,
        scheduler: BaselineScheduler | AdaptiveChunkScheduler | None = None,
        prefix_cache: PrefixCache | None = None,
    ) -> None:
        self.target = target
        self.device = device
        self.eos_id = eos_id
        self.max_active = max_active
        self.prefill_chunk_size = prefill_chunk_size

        self._use_cache_position = supports_cache_position(target)
        self.request_manager = RequestManager(max_active=max_active)
        self.scheduler = (
            scheduler
            if scheduler is not None
            else BaselineScheduler(chunk_size=prefill_chunk_size)
        )
        self.prefix_cache = prefix_cache

        # Lightweight runtime counters for debugging and later trace analysis.
        self.stats: dict[str, int] = {
            "steps": 0,
            "admitted_requests": 0,
            "decode_forwards": 0,
            "prefill_forwards": 0,
            "prefill_tokens_processed": 0,
            "tokens_emitted": 0,
            "speculative_extra_commits": 0,
            "retired_requests": 0,
        }
        self.prefill_chunk_counts: dict[int, int] = {}

    def step(
        self,
        arrivals: list[dict[str, Any]],
        emit: Callable[[str, int], None],
    ) -> None:
        """
        Execute one scheduling/inference step and emit ready tokens synchronously.

        Args:
            arrivals: List of newly arrived request dicts (may be empty).
            emit: Callback `emit(request_id: str, token_id: int)`.
        """
        self.stats["steps"] += 1

        if arrivals:
            self.request_manager.enqueue(arrivals)

        admitted = self.request_manager.admit_fifo()
        self.stats["admitted_requests"] += len(admitted)

        plan = self.scheduler.plan_step(self.request_manager)

        # 1. Decode phase: row-batched/speculative decode when enabled, else 1 forward per request.
        if plan.batch_decode and plan.decode_requests:
            use_row_path = supports_row_decode(
                self.target, [req.past_key_values for req in plan.decode_requests]
            )
            buckets = (
                [plan.decode_requests]
                if use_row_path
                else group_decode_buckets(plan.decode_requests, max_pad=plan.max_decode_pad)
            )
            for bucket in buckets:
                if plan.use_speculative and plan.max_spec_draft > 0:
                    committed_lists, calls = run_batched_speculative_step(
                        model=self.target,
                        states=bucket,
                        device=self.device,
                        max_draft=plan.max_spec_draft,
                        use_cache_position=self._use_cache_position,
                    )
                    self.stats["decode_forwards"] += calls
                    for req, tok_list in zip(bucket, committed_lists):
                        self.stats["tokens_emitted"] += len(tok_list)
                        if len(tok_list) > 1:
                            self.stats["speculative_extra_commits"] += len(tok_list) - 1
                        for tok in tok_list:
                            emit(req.request_id, int(tok))
                else:
                    token_ids, calls = run_batched_decode_step(
                        model=self.target,
                        states=bucket,
                        device=self.device,
                        use_cache_position=self._use_cache_position,
                    )
                    self.stats["decode_forwards"] += calls
                    self.stats["tokens_emitted"] += len(token_ids)
                    for req, token_id in zip(bucket, token_ids):
                        emit(req.request_id, int(token_id))
        else:
            for req in plan.decode_requests:
                token_id = run_decode_step(
                    model=self.target,
                    state=req,
                    device=self.device,
                    use_cache_position=self._use_cache_position,
                )
                self.stats["decode_forwards"] += 1
                self.stats["tokens_emitted"] += 1
                emit(req.request_id, int(token_id))

        # 2. Prefill phase: 1 chunk for oldest prefilling request.
        if plan.prefill_request is not None:
            first_token_id, processed_tokens = run_prefill_chunk(
                model=self.target,
                state=plan.prefill_request,
                chunk_size=plan.prefill_chunk_size,
                device=self.device,
                use_cache_position=self._use_cache_position,
                prefix_cache=self.prefix_cache,
            )
            self.stats["prefill_forwards"] += 1
            self.stats["prefill_tokens_processed"] += processed_tokens
            self.prefill_chunk_counts[processed_tokens] = (
                self.prefill_chunk_counts.get(processed_tokens, 0) + 1
            )

            if first_token_id is not None:
                self.stats["tokens_emitted"] += 1
                emit(plan.prefill_request.request_id, int(first_token_id))

        # 3. Free finished requests and drop their KV caches immediately.
        retired = self.request_manager.retire_finished()
        self.stats["retired_requests"] += retired

    def has_pending_work(self) -> bool:
        """Return True if any requests are queued or still running."""
        return self.request_manager.has_pending_work()

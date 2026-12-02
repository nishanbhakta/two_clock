"""
scheduler.py — Baseline scheduling policy.

Exact baseline rules from the problem statement and scoring specification:
  1. Admit requests FIFO up to `max_active` (8).
  2. In each step, decode one token for every already-decoding request in
     admission order.
  3. Then process one 128-token prefill chunk for the oldest active request
     still in prefill.
  4. Use one request per forward operation.
"""

from __future__ import annotations

from dataclasses import dataclass

from config import BASELINE_PREFILL_CHUNK_SIZE
from src.request_manager import RequestManager, RequestState


@dataclass(frozen=True)
class BaselineSchedulePlan:
    """Work items selected for a single `engine.step()` call."""

    decode_requests: list[RequestState]
    prefill_request: RequestState | None
    prefill_chunk_size: int


class BaselineScheduler:
    """Deterministic FIFO, decode-first, 128-token chunked prefill scheduler."""

    def __init__(self, chunk_size: int = BASELINE_PREFILL_CHUNK_SIZE) -> None:
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        self.chunk_size = chunk_size

    def plan_step(self, request_manager: RequestManager) -> BaselineSchedulePlan:
        """
        Snapshot the exact decode and prefill work for one baseline step.

        Note: `decode_requests` is snapshotted before prefill runs so a request
        that completes prefill during this step does NOT also run a decode pass
        in the same step.
        """
        decode_requests = request_manager.get_decoding_requests()
        prefill_request = request_manager.get_oldest_prefill_request()
        return BaselineSchedulePlan(
            decode_requests=decode_requests,
            prefill_request=prefill_request,
            prefill_chunk_size=self.chunk_size,
        )

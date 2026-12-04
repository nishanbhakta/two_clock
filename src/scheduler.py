"""
scheduler.py — Scheduling policies for baseline and decode-aware variants.

Baseline policy (`problem-statement.md`):
  1. Admit requests FIFO up to `max_active` (8).
  2. Decode one token for every already-decoding request in admission order,
     one request per forward (`batch_decode=False`).
  3. Process one 128-token prefill chunk for the oldest active request in prefill.

Adaptive chunking + batched decode policy:
  - Batches all already-decoding active requests into a single decode forward
    (`batch_decode=True`), eliminating repeated per-stream weight reads and
    kernel launches.
  - Selects prefill chunk size from live decode & queue state:
      * `chunk_no_decode` (256) when 0 requests are decoding.
      * `chunk_light_decode` (128) when 1-2 requests are decoding (avoids
        throttling early burst arrivals when only 1-2 streams have finished prefill).
      * `chunk_with_decode` (64) when >= 3 requests are actively decoding
        (protects steady decode streams from large prefill stalls).
"""

from __future__ import annotations

from dataclasses import dataclass

from config import (
    ADAPTIVE_HEAVY_DECODE_THRESHOLD,
    ADAPTIVE_PREFILL_CHUNK_LIGHT_DECODE,
    ADAPTIVE_PREFILL_CHUNK_NO_DECODE,
    ADAPTIVE_PREFILL_CHUNK_WITH_DECODE,
    BASELINE_PREFILL_CHUNK_SIZE,
)
from src.request_manager import RequestManager, RequestState


@dataclass(frozen=True)
class BaselineSchedulePlan:
    """Work items selected for a single `engine.step()` call."""

    decode_requests: list[RequestState]
    prefill_request: RequestState | None
    prefill_chunk_size: int
    batch_decode: bool = False
    use_speculative: bool = False
    max_spec_draft: int = 0
    max_decode_pad: int = 64


class BaselineScheduler:
    """Deterministic FIFO, decode-first, fixed 128-token chunked prefill scheduler."""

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
            batch_decode=False,
        )


class AdaptiveChunkScheduler:
    """
    Queue- and decode-aware adaptive prefill chunk scheduler with batched decode.
    """

    def __init__(
        self,
        chunk_with_decode: int = ADAPTIVE_PREFILL_CHUNK_WITH_DECODE,
        chunk_light_decode: int = ADAPTIVE_PREFILL_CHUNK_LIGHT_DECODE,
        chunk_no_decode: int = ADAPTIVE_PREFILL_CHUNK_NO_DECODE,
        heavy_decode_threshold: int = ADAPTIVE_HEAVY_DECODE_THRESHOLD,
        batch_decode: bool = True,
        use_speculative: bool = False,
        max_spec_draft: int = 0,
        chunk_deep_queue: int | None = None,
        deep_queue_threshold: int = 3,
        max_decode_pad: int = 64,
    ) -> None:
        if chunk_with_decode < 1 or chunk_light_decode < 1 or chunk_no_decode < 1:
            raise ValueError("All chunk sizes must be >= 1.")
        if chunk_deep_queue is not None and chunk_deep_queue < 1:
            raise ValueError("chunk_deep_queue must be >= 1.")
        if heavy_decode_threshold < 1:
            raise ValueError("heavy_decode_threshold must be >= 1.")
        self.chunk_with_decode = chunk_with_decode
        self.chunk_light_decode = chunk_light_decode
        self.chunk_no_decode = chunk_no_decode
        self.heavy_decode_threshold = heavy_decode_threshold
        self.batch_decode = batch_decode
        self.use_speculative = use_speculative
        self.max_spec_draft = max_spec_draft
        self.chunk_deep_queue = chunk_deep_queue
        self.deep_queue_threshold = deep_queue_threshold
        self.max_decode_pad = max_decode_pad

    def plan_step(self, request_manager: RequestManager) -> BaselineSchedulePlan:
        decode_requests = request_manager.get_decoding_requests()
        prefill_request = request_manager.get_oldest_prefill_request()
        num_decoding = len(decode_requests)

        if num_decoding == 0:
            chunk_size = self.chunk_no_decode
        elif num_decoding < self.heavy_decode_threshold:
            chunk_size = self.chunk_light_decode
        elif (
            self.chunk_deep_queue is not None
            and len(request_manager.waiting_queue) >= self.deep_queue_threshold
        ):
            chunk_size = self.chunk_deep_queue
        else:
            chunk_size = self.chunk_with_decode

        # Only run multi-token speculative verification when no prefill is active:
        # avoids adding verify latency to steady-stream gaps under prefill load
        # and keeps active streams' KV caches aligned during prefill contention.
        allow_spec = self.use_speculative and (prefill_request is None)

        return BaselineSchedulePlan(
            decode_requests=decode_requests,
            prefill_request=prefill_request,
            prefill_chunk_size=chunk_size,
            batch_decode=self.batch_decode,
            use_speculative=allow_spec,
            max_spec_draft=self.max_spec_draft,
            max_decode_pad=self.max_decode_pad,
        )

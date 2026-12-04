"""
request_manager.py — Request lifecycle state, FIFO waiting queue, and admission.

The benchmark driver supplies arrived requests through `engine.step(arrivals, emit)`
at most once per request. The engine must:
  1. Keep unfinished requests across `step()` calls.
  2. Maintain independent state (prompt progress, generated count, KV cache) per request.
  3. Admit at most `max_active` (8) requests concurrently in FIFO order.
  4. Queue any excess arrivals until an active slot frees up.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RequestStatus(str, Enum):
    """Lifecycle stage of an individual request."""

    QUEUED = "queued"
    PREFILL = "prefill"
    DECODE = "decode"
    FINISHED = "finished"


@dataclass
class RequestState:
    """Per-request execution state and KV cache ownership."""

    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int

    status: RequestStatus = RequestStatus.QUEUED
    prefilled_tokens: int = 0
    generated_count: int = 0
    pending_token_id: int | None = None
    past_key_values: Any = None
    generated_tokens: list[int] = field(default_factory=list)

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def remaining_prompt_tokens(self) -> int:
        return self.prompt_len - self.prefilled_tokens

    @property
    def remaining_output_tokens(self) -> int:
        return self.output_tokens - self.generated_count

    @property
    def is_prefill_complete(self) -> bool:
        return self.prefilled_tokens >= self.prompt_len

    @property
    def is_finished(self) -> bool:
        return self.generated_count >= self.output_tokens

    def clear_cache(self) -> None:
        """Drop KV cache references immediately so GPU memory can be reclaimed."""
        self.past_key_values = None


class RequestManager:
    """
    Manages incoming arrivals, FIFO admission up to `max_active`, and retirement.

    `active_requests` preserves exact admission order:
      - Newly admitted requests are appended at the tail.
      - Decode iterates `active_requests` in admission order.
      - Baseline prefill picks the oldest active request still in PREFILL.
    """

    def __init__(self, max_active: int = 8) -> None:
        if max_active < 1:
            raise ValueError(f"max_active must be >= 1, got {max_active}")
        self.max_active = max_active
        self.waiting_queue: deque[RequestState] = deque()
        self.active_requests: list[RequestState] = []

    def enqueue(self, arrivals: list[dict[str, Any]]) -> None:
        """Validate and append newly arrived request dictionaries to the FIFO queue."""
        for req in arrivals:
            prompt_ids = list(req["prompt_ids"])
            output_tokens = int(req["output_tokens"])
            if not prompt_ids:
                raise ValueError(f"Request {req['request_id']!r} has an empty prompt_ids list.")
            if output_tokens < 1:
                raise ValueError(
                    f"Request {req['request_id']!r} has invalid output_tokens={output_tokens}."
                )

            state = RequestState(
                request_id=str(req["request_id"]),
                arrival_ms=float(req["arrival_ms"]),
                prompt_ids=prompt_ids,
                output_tokens=output_tokens,
                status=RequestStatus.QUEUED,
            )
            self.waiting_queue.append(state)

    def admit_fifo(self) -> list[RequestState]:
        """
        Admit queued requests in FIFO order until `len(active_requests) == max_active`.

        Returns the list of requests admitted during this call.
        """
        admitted: list[RequestState] = []
        while self.waiting_queue and len(self.active_requests) < self.max_active:
            req = self.waiting_queue.popleft()
            req.status = RequestStatus.PREFILL
            self.active_requests.append(req)
            admitted.append(req)
        return admitted

    def get_decoding_requests(self) -> list[RequestState]:
        """Return all active requests currently in DECODE phase, in admission order."""
        return [
            req for req in self.active_requests
            if req.status == RequestStatus.DECODE
        ]

    def get_oldest_prefill_request(self) -> RequestState | None:
        """Return the oldest active request still in PREFILL phase, or None."""
        for req in self.active_requests:
            if req.status == RequestStatus.PREFILL:
                return req
        return None

    def retire_finished(self) -> int:
        """
        Remove finished requests from `active_requests` and release their KV caches.

        Returns the number of retired requests.
        """
        still_active: list[RequestState] = []
        retired = 0
        for req in self.active_requests:
            if req.status == RequestStatus.FINISHED or req.is_finished:
                req.status = RequestStatus.FINISHED
                req.clear_cache()
                retired += 1
            else:
                still_active.append(req)
        self.active_requests = still_active
        return retired

    def has_pending_work(self) -> bool:
        """True if any request is queued or currently active."""
        return bool(self.waiting_queue or self.active_requests)

    def reset(self) -> None:
        """Clear all queues, active requests, and cached KV states."""
        for req in self.active_requests:
            req.clear_cache()
        self.active_requests.clear()
        self.waiting_queue.clear()

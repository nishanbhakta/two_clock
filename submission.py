from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


from config import (
    ADAPTIVE_HEAVY_DECODE_THRESHOLD,
    ADAPTIVE_PREFILL_CHUNK_LIGHT_DECODE,
    ADAPTIVE_PREFILL_CHUNK_NO_DECODE,
    ADAPTIVE_PREFILL_CHUNK_WITH_DECODE,
    OPTIMIZED_DEEP_QUEUE_THRESHOLD,
    OPTIMIZED_MAX_DECODE_PAD,
    OPTIMIZED_MAX_SPEC_DRAFT,
    OPTIMIZED_PREFILL_CHUNK_DEEP_QUEUE,
    OPTIMIZED_PREFILL_CHUNK_LIGHT_DECODE,
    OPTIMIZED_PREFILL_CHUNK_NO_DECODE,
    OPTIMIZED_PREFILL_CHUNK_WITH_DECODE,
    OPTIMIZED_PREFIX_BLOCK_SIZE,
    OPTIMIZED_PREFIX_MAX_BLOCKS,
)
from src.engine import BaselineEngine
from src.prefix_cache import PrefixCache
from src.scheduler import AdaptiveChunkScheduler


def make_engine(
    context: Context,
    variant: Literal["baseline", "optimized", "ablation"],
) -> Engine:
    """
    Create a fresh engine instance using the judge-provided context.

    Never reloads or mutates `context.target`; every returned engine starts with
    empty request queues, empty KV caches, and empty prefix cache state.
    """
    if variant == "baseline":
        return BaselineEngine(
            target=context.target,
            device=context.device,
            eos_id=context.eos_id,
            max_active=context.max_active,
        )
    if variant == "ablation":
        return BaselineEngine(
            target=context.target,
            device=context.device,
            eos_id=context.eos_id,
            max_active=context.max_active,
            scheduler=AdaptiveChunkScheduler(
                chunk_with_decode=ADAPTIVE_PREFILL_CHUNK_WITH_DECODE,
                chunk_light_decode=ADAPTIVE_PREFILL_CHUNK_LIGHT_DECODE,
                chunk_no_decode=ADAPTIVE_PREFILL_CHUNK_NO_DECODE,
                heavy_decode_threshold=ADAPTIVE_HEAVY_DECODE_THRESHOLD,
                batch_decode=True,
            ),
        )
    if variant == "optimized":
        return BaselineEngine(
            target=context.target,
            device=context.device,
            eos_id=context.eos_id,
            max_active=context.max_active,
            scheduler=AdaptiveChunkScheduler(
                chunk_with_decode=OPTIMIZED_PREFILL_CHUNK_WITH_DECODE,
                chunk_light_decode=OPTIMIZED_PREFILL_CHUNK_LIGHT_DECODE,
                chunk_no_decode=OPTIMIZED_PREFILL_CHUNK_NO_DECODE,
                heavy_decode_threshold=ADAPTIVE_HEAVY_DECODE_THRESHOLD,
                batch_decode=True,
                use_speculative=True,
                max_spec_draft=OPTIMIZED_MAX_SPEC_DRAFT,
                chunk_deep_queue=OPTIMIZED_PREFILL_CHUNK_DEEP_QUEUE,
                deep_queue_threshold=OPTIMIZED_DEEP_QUEUE_THRESHOLD,
                max_decode_pad=OPTIMIZED_MAX_DECODE_PAD,
            ),
            prefix_cache=PrefixCache(
                block_size=OPTIMIZED_PREFIX_BLOCK_SIZE,
                max_blocks=OPTIMIZED_PREFIX_MAX_BLOCKS,
            ),
        )
    raise ValueError(f"Unknown engine variant: {variant!r}")

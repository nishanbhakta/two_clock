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
)
from src.engine import BaselineEngine
from src.scheduler import AdaptiveChunkScheduler


def make_engine(
    context: Context,
    variant: Literal["baseline", "optimized", "ablation"],
) -> Engine:
    """
    Create a fresh engine instance using the judge-provided context.

    Never reloads or mutates `context.target`; every returned engine starts with
    empty request queues and empty KV cache state.
    """
    if variant in ("baseline", "optimized"):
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
    raise ValueError(f"Unknown engine variant: {variant!r}")

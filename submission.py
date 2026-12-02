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


from src.engine import BaselineEngine


def make_engine(
    context: Context,
    variant: Literal["baseline", "optimized", "ablation"],
) -> Engine:
    """
    Create a fresh engine instance using the judge-provided context.

    Never reloads or mutates `context.target`; every returned engine starts with
    empty request queues and empty KV cache state.
    """
    if variant == "baseline":
        return BaselineEngine(
            target=context.target,
            device=context.device,
            eos_id=context.eos_id,
            max_active=context.max_active,
        )
    if variant in ("optimized", "ablation"):
        raise NotImplementedError(
            f"Variant {variant!r} is not implemented yet; baseline must be verified first."
        )
    raise ValueError(f"Unknown engine variant: {variant!r}")

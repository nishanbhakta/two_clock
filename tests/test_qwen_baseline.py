"""
test_qwen_baseline.py — End-to-end exactness test against Qwen/Qwen2.5-1.5B FP16.

Verifies that `BaselineEngine` (via `submission.make_engine(context, "baseline")`)
produces the exact same greedy token sequences as a single-request 128-token
chunked oracle on the real pinned Qwen2.5-1.5B model.

Run manually once dependencies and GPU/model cache are ready:
    python tests/test_qwen_baseline.py
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch
    import transformers  # noqa: F401
    DEPS_AVAILABLE = True
except ImportError:
    DEPS_AVAILABLE = False


@dataclass
class LocalContext:
    target: object
    device: str
    eos_id: int
    max_active: int = 8


def run_single_request_oracle(model, prompt_ids: list[int], output_tokens: int, device: str, chunk_size: int = 128) -> list[int]:
    """Reference single-request 128-token chunked greedy generator."""
    from src.inference import forward_single_request, select_greedy_token
    from src.kv_cache import supports_cache_position

    use_cache_pos = supports_cache_position(model)
    past = None
    last_logits = None

    for start in range(0, len(prompt_ids), chunk_size):
        chunk = prompt_ids[start : start + chunk_size]
        last_logits, past = forward_single_request(
            model=model,
            token_ids=chunk,
            past_key_values=past,
            device=device,
            use_cache_position=use_cache_pos,
        )

    assert last_logits is not None
    tokens = [select_greedy_token(last_logits[0, -1, :])]
    while len(tokens) < output_tokens:
        logits, past = forward_single_request(
            model=model,
            token_ids=[tokens[-1]],
            past_key_values=past,
            device=device,
            use_cache_position=use_cache_pos,
        )
        tokens.append(select_greedy_token(logits[0, -1, :]))
    return tokens


@unittest.skipUnless(DEPS_AVAILABLE, "Requires torch and transformers installed.")
class TestQwenBaselineParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from load_model import load_model, load_tokenizer

        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.tokenizer = load_tokenizer()
        cls.model = load_model(device=cls.device)

    def test_concurrent_requests_match_oracle_exactly(self) -> None:
        from submission import make_engine

        prompts = [
            ("q0", "The capital of France is", 8),
            ("q1", "Read these notes from the materials room:\n" * 18, 6),  # > 128 tokens
            ("q2", "1, 2, 3, 4, 5,", 4),
        ]
        requests = [
            {
                "request_id": rid,
                "arrival_ms": float(idx * 5),
                "prompt_ids": self.tokenizer.encode(text, add_special_tokens=False),
                "output_tokens": out_len,
            }
            for idx, (rid, text, out_len) in enumerate(prompts)
        ]

        expected = {
            req["request_id"]: run_single_request_oracle(
                self.model,
                req["prompt_ids"],
                req["output_tokens"],
                self.device,
            )
            for req in requests
        }

        ctx = LocalContext(
            target=self.model,
            device=self.device,
            eos_id=int(self.tokenizer.eos_token_id),
            max_active=8,
        )
        engine = make_engine(ctx, "baseline")

        actual: dict[str, list[int]] = {req["request_id"]: [] for req in requests}

        def emit(rid: str, tok: int) -> None:
            actual[rid].append(tok)

        # Stagger arrivals across steps to exercise interleaved decode + chunked prefill.
        engine.step([requests[0]], emit)
        engine.step([requests[1], requests[2]], emit)
        while engine.has_pending_work():
            engine.step([], emit)

        for req in requests:
            rid = req["request_id"]
            self.assertEqual(actual[rid], expected[rid], msg=f"Mismatch on {rid}")

    def test_ablation_dynamic_chunks_match_oracle_exactly(self) -> None:
        from submission import make_engine

        prompts = [
            ("a0", "The capital of France is", 5),
            ("a1", "Read these notes from the materials room:\n" * 24, 4),  # > 256 tokens
            ("a2", "Inventory item 42:", 4),
        ]
        requests = [
            {
                "request_id": rid,
                "arrival_ms": float(idx * 5),
                "prompt_ids": self.tokenizer.encode(text, add_special_tokens=False),
                "output_tokens": out_len,
            }
            for idx, (rid, text, out_len) in enumerate(prompts)
        ]

        expected = {
            req["request_id"]: run_single_request_oracle(
                self.model,
                req["prompt_ids"],
                req["output_tokens"],
                self.device,
            )
            for req in requests
        }

        ctx = LocalContext(
            target=self.model,
            device=self.device,
            eos_id=int(self.tokenizer.eos_token_id),
            max_active=8,
        )
        engine = make_engine(ctx, "ablation")

        actual: dict[str, list[int]] = {req["request_id"]: [] for req in requests}
        engine.step([requests[0]], lambda rid, tok: actual[rid].append(tok))
        engine.step([requests[1], requests[2]], lambda rid, tok: actual[rid].append(tok))
        while engine.has_pending_work():
            engine.step([], lambda rid, tok: actual[rid].append(tok))

        for req in requests:
            rid = req["request_id"]
            self.assertEqual(actual[rid], expected[rid], msg=f"Ablation mismatch on {rid}")

    def test_optimized_prefix_and_speculative_match_oracle_exactly(self) -> None:
        from submission import make_engine

        shared_header = "Read these notes from the materials room and continue the inventory in the same format.\n"
        rec = "A volunteer labels a blue crate with the inspection date and returns the clipboard to the desk.\n"
        prompts = [
            ("o0", shared_header + rec * 5 + "Next entry:", 12),
            ("o1", shared_header + rec * 5 + "Next entry:", 10),  # exact repeated prompt -> prefix reuse
            ("o2", shared_header + rec * 10 + "Next entry:", 8),  # > 128 tokens + shared prefix
        ]
        requests = [
            {
                "request_id": rid,
                "arrival_ms": float(idx * 5),
                "prompt_ids": self.tokenizer.encode(text, add_special_tokens=False),
                "output_tokens": out_len,
            }
            for idx, (rid, text, out_len) in enumerate(prompts)
        ]

        expected = {
            req["request_id"]: run_single_request_oracle(
                self.model,
                req["prompt_ids"],
                req["output_tokens"],
                self.device,
            )
            for req in requests
        }

        ctx = LocalContext(
            target=self.model,
            device=self.device,
            eos_id=int(self.tokenizer.eos_token_id),
            max_active=8,
        )
        engine = make_engine(ctx, "optimized")

        actual: dict[str, list[int]] = {req["request_id"]: [] for req in requests}
        engine.step([requests[0]], lambda rid, tok: actual[rid].append(tok))
        engine.step([requests[1], requests[2]], lambda rid, tok: actual[rid].append(tok))
        while engine.has_pending_work():
            engine.step([], lambda rid, tok: actual[rid].append(tok))

        for req in requests:
            rid = req["request_id"]
            self.assertEqual(actual[rid], expected[rid], msg=f"Optimized mismatch on {rid}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

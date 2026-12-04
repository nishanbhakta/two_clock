"""
test_baseline.py — Unit and behavioral tests for the BaselineEngine and adapter.

Tests run against deterministic synthetic models (including `adapter-canary.json`)
so every scheduler, queue, KV-cache, and correctness invariant can be verified
fast without downloading model weights.

Run with:
    python -m unittest tests/test_baseline.py -v
"""

from __future__ import annotations

import json
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

# Ensure repository root is importable regardless of test runner cwd.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

if TORCH_AVAILABLE:
    from src.decode import group_decode_buckets, run_batched_decode_step
    from src.engine import BaselineEngine
    from src.kv_cache import BatchedMockCache, get_cache_seq_length
    from src.request_manager import RequestState, RequestStatus
    from submission import make_engine


class FakeCache:
    """Minimal KV cache object mimicking Transformers' `.get_seq_length()` API."""

    def __init__(self, seq_len: int) -> None:
        self.seq_len = seq_len

    def get_seq_length(self) -> int:
        return self.seq_len


class CanarySyntheticModel:
    """
    Synthetic model driven by `adapter-canary.json`'s `next_token_logits` rows.

    Records every forward call so tests can inspect exact chunk sizes and masks.
    """

    def __init__(self, logits_rows: list[list[float]]) -> None:
        self.logits_rows = logits_rows
        self.calls: list[dict] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = True,
        cache_position: torch.Tensor | None = None,
    ):
        past_len = get_cache_seq_length(past_key_values)
        seq_len = int(input_ids.shape[1])
        self.calls.append(
            {
                "input_ids": input_ids.tolist(),
                "attention_mask_len": int(attention_mask.shape[1]),
                "position_ids": position_ids.tolist(),
                "past_len": past_len,
                "cache_position": cache_position.tolist() if cache_position is not None else None,
            }
        )

        # Determine which step row to serve based on generated token count.
        # Prompt length is 2 in adapter-canary; step 0 is prefill, steps 1..3 are decode.
        row_idx = max(0, past_len + seq_len - 2)
        vocab_size = len(self.logits_rows[0])
        logits = torch.zeros((1, seq_len, vocab_size), dtype=torch.float32)
        logits[0, -1, :] = torch.tensor(self.logits_rows[row_idx], dtype=torch.float32)

        return SimpleNamespace(
            logits=logits,
            past_key_values=FakeCache(past_len + seq_len),
        )

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


class DeterministicPositionModel:
    """
    Synthetic causal LM whose next token depends deterministically on the
    running token history (sum of prompt + generated tokens and current position).

    This guarantees that any bug in KV cache tracking, position_ids,
    attention_mask, or cross-request isolation immediately alters the logits
    and fails exact-output assertions.
    """

    def __init__(self, vocab_size: int = 32, eos_id: int = 0) -> None:
        self.vocab_size = vocab_size
        self.eos_id = eos_id
        self.trace: list[tuple[str, int, int]] = []  # (phase, past_len, seq_len)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = True,
        cache_position: torch.Tensor | None = None,
    ):
        batch_size = int(input_ids.shape[0])
        seq_len = int(input_ids.shape[1])

        if isinstance(past_key_values, BatchedMockCache):
            assert seq_len == 1
            max_past = max(past_key_values.past_lengths)
            assert attention_mask.shape == (batch_size, max_past + 1)
            logits = torch.zeros((batch_size, 1, self.vocab_size), dtype=torch.float32)
            for bi, c in enumerate(past_key_values.caches):
                req_past = c.seq_len
                pad_len = max_past - req_past
                assert int(position_ids[bi, 0].item()) == req_past
                assert torch.all(attention_mask[bi, :pad_len] == 0)
                assert torch.all(attention_mask[bi, pad_len:] == 1)
                c.tokens.append(int(input_ids[bi, 0].item()))
                c.seq_len += 1
                target_tok = (sum(c.tokens) + len(c.tokens)) % self.vocab_size
                logits[bi, 0, target_tok] = 10.0

            self.trace.append((f"batched_decode_{batch_size}", max_past, 1))
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

        assert batch_size == 1
        past_len = get_cache_seq_length(past_key_values)
        assert attention_mask.shape == (1, past_len + seq_len)
        assert torch.equal(
            position_ids,
            torch.arange(past_len, past_len + seq_len, dtype=torch.long).unsqueeze(0),
        )
        if cache_position is not None:
            assert torch.equal(
                cache_position,
                torch.arange(past_len, past_len + seq_len, dtype=torch.long),
            )

        phase = "decode" if past_len > 0 and seq_len == 1 else "prefill"
        self.trace.append((phase, past_len, seq_len))

        history = list(past_key_values.tokens) if past_key_values is not None else []
        history.extend(int(t) for t in input_ids[0].tolist())

        target_tok = (sum(history) + len(history)) % self.vocab_size
        logits = torch.zeros((1, seq_len, self.vocab_size), dtype=torch.float32)
        logits[0, -1, target_tok] = 10.0

        cache = FakeCache(len(history))
        cache.tokens = history  # type: ignore[attr-defined]
        return SimpleNamespace(logits=logits, past_key_values=cache)

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


@dataclass
class DummyContext:
    target: object
    device: str = "cpu"
    eos_id: int = 0
    max_active: int = 8


def oracle_generate_single(model, req: dict, chunk_size: int = 128) -> list[int]:
    """Single-request 128-token-chunked greedy oracle matching evaluation.md."""
    prompt_ids = req["prompt_ids"]
    past = None
    for start in range(0, len(prompt_ids), chunk_size):
        chunk = prompt_ids[start : start + chunk_size]
        past_len = get_cache_seq_length(past)
        seq_len = len(chunk)
        out = model(
            input_ids=torch.tensor([chunk], dtype=torch.long),
            attention_mask=torch.ones((1, past_len + seq_len), dtype=torch.long),
            position_ids=torch.arange(past_len, past_len + seq_len).unsqueeze(0),
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        logits = out.logits

    generated = [int(torch.argmax(logits[0, -1, :]).item())]
    while len(generated) < req["output_tokens"]:
        past_len = get_cache_seq_length(past)
        out = model(
            input_ids=torch.tensor([[generated[-1]]], dtype=torch.long),
            attention_mask=torch.ones((1, past_len + 1), dtype=torch.long),
            position_ids=torch.tensor([[past_len]], dtype=torch.long),
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        generated.append(int(torch.argmax(out.logits[0, -1, :]).item()))
    return generated


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required to run baseline engine tests.")
class TestBaselineEngine(unittest.TestCase):
    def test_adapter_canary_tie_breaking_and_eos(self):
        canary = json.loads((ROOT / "adapter-canary.json").read_text(encoding="utf-8"))
        model = CanarySyntheticModel(canary["next_token_logits"])
        ctx = DummyContext(target=model, device="cpu", eos_id=canary["eos_id"], max_active=8)

        engine = make_engine(ctx, "baseline")
        emitted: list[tuple[str, int]] = []

        def emit(req_id: str, tok_id: int) -> None:
            self.assertIsInstance(tok_id, int)
            emitted.append((req_id, tok_id))

        engine.step([canary["request"]], emit)
        while engine.has_pending_work():
            engine.step([], emit)

        tokens = [tok for _, tok in emitted]
        self.assertEqual(tokens, canary["expected_token_ids"])
        self.assertEqual([rid for rid, _ in emitted], ["adapter-canary"] * 4)

    def test_chunked_prefill_non_aligned_300_tokens(self):
        model = DeterministicPositionModel()
        ctx = DummyContext(target=model, device="cpu", eos_id=0, max_active=8)
        engine = make_engine(ctx, "baseline")

        req = {
            "request_id": "non-aligned",
            "arrival_ms": 0,
            "prompt_ids": list(range(1, 301)),
            "output_tokens": 3,
        }
        expected = oracle_generate_single(DeterministicPositionModel(), req)

        emitted: list[int] = []
        step_emits: list[int] = []

        def emit(_rid: str, tok: int) -> None:
            emitted.append(tok)
            step_emits[-1] += 1

        step_emits.append(0)
        engine.step([req], emit)
        while engine.has_pending_work():
            step_emits.append(0)
            engine.step([], emit)

        # 300 tokens = 128 + 128 + 44 -> token #1 arrives on step 3, then 2 decode steps.
        self.assertEqual(step_emits, [0, 0, 1, 1, 1])
        self.assertEqual(emitted, expected)

    def test_decode_runs_before_prefill_in_same_step(self):
        model = DeterministicPositionModel()
        engine = BaselineEngine(target=model, device="cpu", eos_id=0, max_active=8)

        r0 = {"request_id": "r0", "arrival_ms": 0, "prompt_ids": [1, 2, 3], "output_tokens": 3}
        r1 = {"request_id": "r1", "arrival_ms": 1, "prompt_ids": [4] * 200, "output_tokens": 2}

        emitted: dict[str, list[int]] = {"r0": [], "r1": []}
        emit = lambda rid, tok: emitted[rid].append(tok)

        # Step 1: r0 prefills (3 tokens) and commits token #1; r1 does not prefill yet.
        engine.step([r0, r1], emit)
        self.assertEqual(len(emitted["r0"]), 1)
        self.assertEqual(len(emitted["r1"]), 0)

        # Step 2: r0 decodes BEFORE r1 runs its first 128-token prefill chunk.
        model.trace.clear()
        engine.step([], emit)
        self.assertEqual(model.trace, [("decode", 3, 1), ("prefill", 0, 128)])
        self.assertEqual(len(emitted["r0"]), 2)
        self.assertEqual(len(emitted["r1"]), 0)

        # Step 3: r0 decodes final token (#3), r1 finishes remaining 72 prefill tokens.
        # r1 must NOT decode in Step 3 even though its prefill finished in Step 3.
        model.trace.clear()
        engine.step([], emit)
        self.assertEqual(model.trace, [("decode", 4, 1), ("prefill", 128, 72)])
        self.assertEqual(len(emitted["r0"]), 3)
        self.assertEqual(len(emitted["r1"]), 1)

        # Step 4: r1 decodes its 2nd and final token.
        engine.step([], emit)
        self.assertEqual(len(emitted["r1"]), 2)
        self.assertFalse(engine.has_pending_work())

    def test_fifo_admission_over_eight_queued_requests_and_mixed_budgets(self):
        model = DeterministicPositionModel()
        engine = BaselineEngine(target=model, device="cpu", eos_id=0, max_active=8)

        requests = [
            {
                "request_id": f"req-{i}",
                "arrival_ms": float(i),
                "prompt_ids": [i + 1] * (20 + i * 35),  # spans <128, =128..256, >256
                "output_tokens": 1 if i == 0 else (2 + (i % 5)),
            }
            for i in range(11)
        ]

        emitted: dict[str, list[int]] = {r["request_id"]: [] for r in requests}
        first_seen_order: list[str] = []

        def emit(rid: str, tok: int) -> None:
            if not emitted[rid]:
                first_seen_order.append(rid)
            emitted[rid].append(tok)

        # Send all 11 requests at once; enforce active <= 8 on every step.
        engine.step(requests[:6], emit)
        self.assertLessEqual(len(engine.request_manager.active_requests), 8)
        engine.step(requests[6:], emit)
        self.assertLessEqual(len(engine.request_manager.active_requests), 8)

        while engine.has_pending_work():
            self.assertLessEqual(len(engine.request_manager.active_requests), 8)
            step_counts: dict[str, int] = {}

            def checked_emit(rid: str, tok: int) -> None:
                step_counts[rid] = step_counts.get(rid, 0) + 1
                self.assertLessEqual(step_counts[rid], 8)
                emit(rid, tok)

            engine.step([], checked_emit)

        for req in requests:
            expected = oracle_generate_single(DeterministicPositionModel(), req)
            self.assertEqual(emitted[req["request_id"]], expected)

        # First 8 admitted FIFO should finish prefill before queued req-8..req-10.
        self.assertEqual(first_seen_order[:8], [f"req-{i}" for i in range(8)])
        self.assertEqual(first_seen_order[8:], ["req-8", "req-9", "req-10"])

    def test_fresh_engine_instances_do_not_share_state(self):
        model = DeterministicPositionModel()
        ctx = DummyContext(target=model, device="cpu", eos_id=0, max_active=8)

        engine_a = make_engine(ctx, "baseline")
        engine_b = make_engine(ctx, "baseline")

        req = {"request_id": "only-a", "arrival_ms": 0, "prompt_ids": [1, 2, 3], "output_tokens": 4}
        emitted_b: list[tuple[str, int]] = []

        engine_a.step([req], lambda _rid, _tok: None)
        self.assertTrue(engine_a.has_pending_work())
        self.assertFalse(engine_b.has_pending_work())

        engine_b.step([], lambda rid, tok: emitted_b.append((rid, tok)))
        self.assertEqual(emitted_b, [])

    def test_submission_variants_baseline_optimized_ablation(self):
        canary = json.loads((ROOT / "adapter-canary.json").read_text(encoding="utf-8"))

        for variant in ("baseline", "optimized", "ablation"):
            model = CanarySyntheticModel(canary["next_token_logits"])
            ctx = DummyContext(target=model, device="cpu", eos_id=canary["eos_id"], max_active=8)
            engine = make_engine(ctx, variant)
            emitted: list[int] = []
            engine.step([canary["request"]], lambda _rid, tok: emitted.append(tok))
            while engine.has_pending_work():
                engine.step([], lambda _rid, tok: emitted.append(tok))
            self.assertEqual(emitted, canary["expected_token_ids"], msg=f"Failed for {variant}")

        with self.assertRaises(ValueError):
            make_engine(DummyContext(target=CanarySyntheticModel(canary["next_token_logits"])), "unknown")  # type: ignore[arg-type]

    def test_ablation_batched_decode_and_queue_aware_chunks(self):
        model = DeterministicPositionModel()
        ctx = DummyContext(target=model, device="cpu", eos_id=0, max_active=8)
        engine = make_engine(ctx, "ablation")

        # Case 1: Decode is empty -> 300-token prompt prefills as 256 + 44.
        r_idle = {
            "request_id": "idle-300",
            "arrival_ms": 0,
            "prompt_ids": list(range(1, 301)),
            "output_tokens": 2,
        }
        engine.step([r_idle], lambda _rid, _tok: None)
        while engine.has_pending_work():
            engine.step([], lambda _rid, _tok: None)

        prefill_chunks_idle = [seq for phase, _past, seq in model.trace if phase == "prefill"]
        self.assertEqual(prefill_chunks_idle, [256, 44])

        # Case 2: 1-3 active decoders -> 128-token prefill chunks;
        # >=4 active decoders -> 64-token prefill chunks + batched decode!
        model2 = DeterministicPositionModel()
        engine2 = make_engine(DummyContext(target=model2, device="cpu", eos_id=0, max_active=8), "ablation")

        d0 = {"request_id": "d0", "arrival_ms": 0, "prompt_ids": [1, 2], "output_tokens": 10}
        d1 = {"request_id": "d1", "arrival_ms": 0, "prompt_ids": [3, 4, 5], "output_tokens": 10}
        d2 = {"request_id": "d2", "arrival_ms": 0, "prompt_ids": [6, 7, 8, 9], "output_tokens": 10}
        d3 = {"request_id": "d3", "arrival_ms": 0, "prompt_ids": [2, 4, 6, 8, 10], "output_tokens": 10}
        long_req = {"request_id": "long", "arrival_ms": 0, "prompt_ids": [7] * 300, "output_tokens": 2}

        emitted: dict[str, list[int]] = {r["request_id"]: [] for r in (d0, d1, d2, d3, long_req)}
        emit = lambda rid, tok: emitted[rid].append(tok)

        # Step 1: d0 prefills (2)
        # Step 2: d0 decodes, d1 prefills (3) -> 2 decoders
        # Step 3: batched_decode_2, d2 prefills (4) -> 3 decoders
        # Step 4: batched_decode_3, d3 prefills (5) -> 4 decoders
        # Step 5+: batched_decode_4, long prefills [64, 64, 64, 64, 44]
        engine2.step([d0, d1, d2, d3, long_req], emit)
        while engine2.has_pending_work():
            engine2.step([], emit)

        prefill_chunks = [seq for phase, _past, seq in model2.trace if phase == "prefill"]
        self.assertEqual(prefill_chunks, [2, 3, 4, 5, 64, 64, 64, 64, 44])
        self.assertTrue(any(phase == "batched_decode_4" for phase, _, _ in model2.trace))

        for req in (d0, d1, d2, d3, long_req):
            self.assertEqual(emitted[req["request_id"]], oracle_generate_single(DeterministicPositionModel(), req))

        # Verify 1-2 active decoders uses 128-token chunks (light decode regime).
        model3 = DeterministicPositionModel()
        engine3 = make_engine(DummyContext(target=model3, device="cpu", eos_id=0, max_active=8), "ablation")
        light_d = {"request_id": "ld", "arrival_ms": 0, "prompt_ids": [1, 2], "output_tokens": 5}
        light_p = {"request_id": "lp", "arrival_ms": 0, "prompt_ids": [5] * 200, "output_tokens": 2}
        engine3.step([light_d, light_p], lambda _r, _t: None)
        while engine3.has_pending_work():
            engine3.step([], lambda _r, _t: None)
        self.assertEqual([seq for phase, _, seq in model3.trace if phase == "prefill"], [2, 128, 72])

    def test_decode_length_bucketing_and_tie_guard_fallback(self):
        short0 = RequestState("s0", 0.0, [1], 4, RequestStatus.DECODE, 1, 1, 5, FakeCache(155))
        short1 = RequestState("s1", 0.0, [1], 4, RequestStatus.DECODE, 1, 1, 6, FakeCache(160))
        long0 = RequestState("p0", 0.0, [1], 4, RequestStatus.DECODE, 1, 1, 7, FakeCache(768))

        buckets = group_decode_buckets([short0, long0, short1], max_pad=64)
        self.assertEqual([[r.request_id for r in b] for b in buckets], [["s0", "s1"], ["p0"]])

        # Simulate a batched forward where row 1 has a near-tie (margin 0.01 <= 0.08)
        # that only resolves accurately on the unpadded batch=1 fallback!
        class NearTieModel:
            def forward(self, input_ids, attention_mask, position_ids, past_key_values=None, use_cache=True, cache_position=None):
                b = int(input_ids.shape[0])
                logits = torch.zeros((b, 1, 10), dtype=torch.float32)
                if isinstance(past_key_values, BatchedMockCache):
                    logits[0, 0, 3] = 10.0  # clear winner for row 0
                    logits[1, 0, 8] = 5.00
                    logits[1, 0, 2] = 4.99  # near-tie margin = 0.01 -> triggers fallback!
                    return SimpleNamespace(logits=logits, past_key_values=past_key_values)
                # Unpadded batch=1 fallback picks true winner 2
                logits[0, 0, 2] = 5.01
                logits[0, 0, 8] = 5.00
                return SimpleNamespace(logits=logits, past_key_values=FakeCache(get_cache_seq_length(past_key_values) + 1))

            def __call__(self, **kwargs):
                return self.forward(**kwargs)

        tokens, calls = run_batched_decode_step(NearTieModel(), [short0, short1], device="cpu")
        self.assertEqual(tokens, [3, 2])
        self.assertEqual(calls, 2)  # 1 batched call + 1 fallback verification


if __name__ == "__main__":
    unittest.main()

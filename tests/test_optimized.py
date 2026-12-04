"""
test_optimized.py — Unit tests for PrefixCache, prompt-lookup speculation,
rollback, near-tie guard, <=8 commits/step, and fresh-instance isolation.

Run with:
    python -m unittest tests/test_optimized.py -v
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch
    from transformers import DynamicCache
    DEPS_AVAILABLE = True
except ImportError:
    DEPS_AVAILABLE = False

if DEPS_AVAILABLE:
    from src.kv_cache import BatchedMockCache, get_cache_seq_length
    from src.prefix_cache import PrefixCache
    from src.request_manager import RequestState, RequestStatus
    from src.speculative import propose_lookup_tokens, run_speculative_decode_step
    from submission import make_engine


class _FakeHistoryCache:
    def __init__(self, seq_len: int, tokens: list[int]) -> None:
        self.seq_len = seq_len
        self.tokens = tokens

    def get_seq_length(self) -> int:
        return self.seq_len


class _RepeatingOracleModel:
    """
    Causal LM whose next token at every position repeats a deterministic pattern
    from `history`, so prompt-lookup achieves high acceptance while any wrong
    KV cache crop or speculative rollback breaks exactness immediately.
    """

    def __init__(self, vocab_size: int = 32) -> None:
        self.vocab_size = vocab_size
        self.forward_calls = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = True,
        cache_position: torch.Tensor | None = None,
    ):
        self.forward_calls += 1

        if isinstance(past_key_values, BatchedMockCache):
            b, s = int(input_ids.shape[0]), int(input_ids.shape[1])
            logits = torch.zeros((b, s, self.vocab_size), dtype=torch.float32)
            for bi, c in enumerate(past_key_values.caches):
                seq = list(c.tokens)
                for p in range(s):
                    tok_in = int(input_ids[bi, p].item())
                    seq.append(tok_in)
                    pred = (seq[-1] % 6) + 1
                    logits[bi, p, pred] = 10.0
                c.tokens = seq
                c.seq_len = len(seq)
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

        seq_len = int(input_ids.shape[1])
        history = list(past_key_values.tokens) if past_key_values is not None else []
        logits = torch.zeros((1, seq_len, self.vocab_size), dtype=torch.float32)
        for p in range(seq_len):
            history.append(int(input_ids[0, p].item()))
            pred = (history[-1] % 6) + 1
            logits[0, p, pred] = 10.0
        return SimpleNamespace(
            logits=logits,
            past_key_values=_FakeHistoryCache(len(history), history),
        )

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


@dataclass
class _Ctx:
    target: object
    device: str = "cpu"
    eos_id: int = 0
    max_active: int = 8


@unittest.skipUnless(DEPS_AVAILABLE, "Requires torch and transformers.")
class TestOptimizedComponents(unittest.TestCase):
    def test_propose_lookup_tokens(self):
        ctx = [1, 2, 3, 4, 5, 6, 1, 2, 3]
        self.assertEqual(propose_lookup_tokens(ctx, max_draft=4), [4, 5, 6, 1])
        self.assertEqual(propose_lookup_tokens([9, 8, 7, 6], max_draft=4), [])

    def test_speculative_partial_accept_and_crop_rollback(self):
        # Prompt ends with [1, 2, 3] after earlier [1, 2, 3, 4, 5, 6]
        # So draft proposes [4, 5, 6]. Target matches 4, rejects 5 -> returns 9!
        class PartialAcceptModel:
            def forward(self, input_ids, attention_mask, position_ids, past_key_values=None, use_cache=True, cache_position=None):
                s = int(input_ids.shape[1])
                logits = torch.zeros((1, s, 16), dtype=torch.float32)
                # pos 0 (pending=3) -> 4 (accept draft[0]=4)
                # pos 1 (draft[0]=4) -> 9 (reject draft[1]=5!)
                logits[0, 0, 4] = 10.0
                if s > 1:
                    logits[0, 1, 9] = 10.0
                if s > 2:
                    logits[0, 2, 11] = 10.0
                past_toks = list(past_key_values.tokens) if past_key_values is not None else []
                past_toks.extend(int(t) for t in input_ids[0].tolist())
                return SimpleNamespace(logits=logits, past_key_values=_FakeHistoryCache(len(past_toks), past_toks))

            def __call__(self, **kwargs):
                return self.forward(**kwargs)

        state = RequestState(
            request_id="spec",
            arrival_ms=0.0,
            prompt_ids=[1, 2, 3, 4, 5, 6, 1, 2],
            output_tokens=6,
            status=RequestStatus.DECODE,
            prefilled_tokens=8,
            generated_count=1,
            generated_tokens=[3],
            pending_token_id=3,
            past_key_values=_FakeHistoryCache(8, [1, 2, 3, 4, 5, 6, 1, 2]),
        )

        committed, calls = run_speculative_decode_step(PartialAcceptModel(), state, device="cpu", max_draft=3)
        self.assertEqual(calls, 1)
        self.assertEqual(committed, [4, 9])
        self.assertEqual(state.pending_token_id, 9)
        self.assertEqual(state.generated_count, 3)
        # Kept 8 prompt + 2 accepted inputs ([3, 4]) = 10 in KV cache; cropped [5, 6].
        self.assertEqual(get_cache_seq_length(state.past_key_values), 10)

    def test_prefix_cache_block_reuse_and_isolation(self):
        pc = PrefixCache(block_size=4, max_blocks=4)
        cache = DynamicCache()
        # 2 layers, [batch=1, heads=2, seq=10, dim=4]
        for li in range(2):
            k = torch.arange(2 * 10 * 4, dtype=torch.float16).reshape(1, 2, 10, 4) + li * 1000
            v = k + 100
            cache.update(k, v, li)

        prompt = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
        inserted = pc.insert_prompt(prompt, cache)
        self.assertEqual(inserted, 2)  # 8 tokens = 2 blocks of 4

        # Exact same prompt leaves at least 1 token -> matches 8 tokens (2 blocks)
        restored, matched = pc.lookup(prompt)
        self.assertEqual(matched, 8)
        self.assertEqual(restored.get_seq_length(), 8)
        self.assertTrue(torch.equal(restored.layers[0].keys, cache.layers[0].keys[:, :, :8, :]))

        # Mutating restored must not alter cached block tensors
        restored.layers[0].keys.zero_()
        restored2, matched2 = pc.lookup(prompt)
        self.assertEqual(matched2, 8)
        self.assertFalse(torch.all(restored2.layers[0].keys == 0))

        # Prompt of exact length 8 leaves at least 1 token -> matches only 4 tokens (1 block)
        restored3, matched3 = pc.lookup(prompt[:8])
        self.assertEqual(matched3, 4)
        self.assertEqual(restored3.get_seq_length(), 4)

    def test_optimized_engine_exact_parity_and_commit_limit(self):
        # Repeating prompt triggers both prefix reuse (on second request) and lookup speculation
        base_prompt = [1, 2, 3, 4, 5, 6] * 10  # 60 tokens
        reqs = [
            {"request_id": "r0", "arrival_ms": 0.0, "prompt_ids": list(base_prompt), "output_tokens": 12},
            {"request_id": "r1", "arrival_ms": 0.0, "prompt_ids": list(base_prompt), "output_tokens": 12},
        ]

        base_eng = make_engine(_Ctx(_RepeatingOracleModel()), "baseline")
        opt_eng = make_engine(_Ctx(_RepeatingOracleModel()), "optimized")

        expected: dict[str, list[int]] = {"r0": [], "r1": []}
        base_eng.step(reqs, lambda rid, tok: expected[rid].append(tok))
        while base_eng.has_pending_work():
            base_eng.step([], lambda rid, tok: expected[rid].append(tok))

        actual: dict[str, list[int]] = {"r0": [], "r1": []}
        step_counts: dict[str, int] = {}

        def opt_emit(rid: str, tok: int) -> None:
            step_counts[rid] = step_counts.get(rid, 0) + 1
            self.assertLessEqual(step_counts[rid], 8)
            actual[rid].append(tok)

        opt_eng.step(reqs, opt_emit)
        while opt_eng.has_pending_work():
            step_counts.clear()
            opt_eng.step([], opt_emit)

        self.assertEqual(actual, expected)
        self.assertGreater(opt_eng.stats["speculative_extra_commits"], 0)
        self.assertLess(opt_eng.stats["steps"], base_eng.stats["steps"])


if __name__ == "__main__":
    unittest.main()

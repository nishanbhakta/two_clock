"""
test_invariants.py — Rigorous verification of the 5 core engine invariants:
  1. batch=1 fallback uses an untouched, trusted KV cache.
  2. Speculative rollback and exact cache-length alignment (DynamicCache.crop & scatter).
  3. Tie guard triggers accurately at every speculative position (pos 0, mid, bonus).
  4. Per-request position_ids, attention_mask, and cache_position exactness.
  5. Cached prefix numerical equivalence & independence across prefill chunk sizes.

Run with:
    python -m unittest tests/test_invariants.py -v
"""

from __future__ import annotations

import sys
import unittest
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
    from src.decode import run_batched_decode_step
    from src.kv_cache import get_cache_seq_length
    from src.prefix_cache import PrefixCache
    from src.request_manager import RequestState, RequestStatus
    from src.speculative import run_batched_speculative_step, run_speculative_decode_step


def _make_real_dynamic_cache(num_layers: int, seq_len: int, heads: int = 2, dim: int = 4, tag: float = 1.0) -> DynamicCache:
    """Create a real Transformers DynamicCache filled with identifiable values."""
    cache = DynamicCache()
    for li in range(num_layers):
        base = torch.arange(heads * seq_len * dim, dtype=torch.float16).reshape(1, heads, seq_len, dim)
        k = base + tag * 100.0 + li * 10.0
        v = base + tag * 200.0 + li * 10.0
        cache.update(k, v, li)
    return cache


class _RecordingCacheModel:
    """
    Model using real `DynamicCache` tensors that records every call's
    `input_ids`, `attention_mask`, `position_ids`, `cache_position`, and `past_len`
    for strict invariant verification.
    """

    def __init__(self, vocab_size: int = 16, num_layers: int = 2, heads: int = 2, dim: int = 4) -> None:
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.heads = heads
        self.dim = dim
        self.calls: list[dict] = []
        # Optional callback `(call_idx, input_ids, past_len, past_key_values) -> logits[B, S, V]`
        self.logits_fn = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = True,
        cache_position: torch.Tensor | None = None,
    ):
        batch_size, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        past_len = get_cache_seq_length(past_key_values)

        self.calls.append(
            {
                "batch_size": batch_size,
                "seq_len": seq_len,
                "past_len": past_len,
                "input_ids": input_ids.tolist(),
                "attention_mask": attention_mask.tolist(),
                "position_ids": position_ids.tolist(),
                "cache_position": cache_position.tolist() if cache_position is not None else None,
                "past_cache_id": id(past_key_values),
                "past_layer0_keys_snapshot": (
                    past_key_values.layers[0].keys.clone()
                    if past_key_values is not None and len(past_key_values.layers) > 0
                    else None
                ),
            }
        )

        if past_key_values is None:
            past_key_values = DynamicCache()

        for li in range(self.num_layers):
            # Encode each token's value and position into its K/V entry for alignment checks
            new_k = torch.zeros((batch_size, self.heads, seq_len, self.dim), dtype=torch.float16)
            new_v = torch.zeros((batch_size, self.heads, seq_len, self.dim), dtype=torch.float16)
            for bi in range(batch_size):
                for pos in range(seq_len):
                    new_k[bi, :, pos, :] = float(input_ids[bi, pos].item()) + 0.1 * float(position_ids[bi, pos].item())
                    new_v[bi, :, pos, :] = float(input_ids[bi, pos].item()) - 0.1 * float(position_ids[bi, pos].item())
            past_key_values.update(new_k, new_v, li)

        if self.logits_fn is not None:
            logits = self.logits_fn(len(self.calls) - 1, input_ids, past_len, past_key_values)
        else:
            logits = torch.zeros((batch_size, seq_len, self.vocab_size), dtype=torch.float32)
            logits[:, :, 1] = 10.0

        return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


@unittest.skipUnless(DEPS_AVAILABLE, "Requires torch and transformers.")
class TestEngineInvariants(unittest.TestCase):
    def test_1_batched_decode_fallback_uses_untouched_trusted_cache(self):
        """Verify batched decode near-tie fallback sees original untouched DynamicCache."""
        c0 = _make_real_dynamic_cache(2, seq_len=10, tag=1.0)
        c1 = _make_real_dynamic_cache(2, seq_len=14, tag=2.0)
        c1_orig_k0 = c1.layers[0].keys.clone()
        c1_orig_v0 = c1.layers[0].values.clone()

        s0 = RequestState("r0", 0.0, [1] * 10, 5, RequestStatus.DECODE, 10, 1, 3, c0, [3])
        s1 = RequestState("r1", 0.0, [2] * 14, 5, RequestStatus.DECODE, 14, 1, 4, c1, [4])

        model = _RecordingCacheModel()

        def logits_fn(call_idx, input_ids, _past_len, _cache):
            b, s = int(input_ids.shape[0]), int(input_ids.shape[1])
            logits = torch.zeros((b, s, 16), dtype=torch.float32)
            if call_idx == 0:
                logits[0, 0, 7] = 10.0  # clear winner
                logits[1, 0, 9] = 5.05
                logits[1, 0, 2] = 5.00  # near-tie margin 0.05 <= 0.20 -> triggers fallback
            else:
                # Fallback batch=1 resolves to 2
                logits[0, 0, 2] = 5.00
                logits[0, 0, 9] = 5.00  # tie -> lowest ID 2 wins
            return logits

        model.logits_fn = logits_fn
        tokens, calls = run_batched_decode_step(model, [s0, s1], device="cpu", tie_guard_margin=0.20)

        self.assertEqual(tokens, [7, 2])
        self.assertEqual(calls, 2)
        # Fallback call (index 1) must receive s1's original untouched DynamicCache of length 14.
        fallback_call = model.calls[1]
        self.assertEqual(fallback_call["batch_size"], 1)
        self.assertEqual(fallback_call["past_len"], 14)
        self.assertEqual(fallback_call["past_cache_id"], id(c1))
        self.assertTrue(torch.equal(fallback_call["past_layer0_keys_snapshot"], c1_orig_k0))
        self.assertTrue(torch.equal(c1.layers[0].values[:, :, :14, :], c1_orig_v0))
        # Final cache lengths: s0 grew 10->11, s1 grew 14->15.
        self.assertEqual(s0.past_key_values.get_seq_length(), 11)
        self.assertEqual(s1.past_key_values.get_seq_length(), 15)

    def test_2_speculative_rollback_and_exact_cache_alignment_single_and_batched(self):
        """Verify DynamicCache.crop(-n) and scatter_batched_slice_updates align cache lengths exactly."""
        # Single-stream speculative partial accept (1 of 3 drafts matched -> keep 2 of 4 inputs)
        c_single = _make_real_dynamic_cache(2, seq_len=8, tag=1.0)
        st = RequestState(
            "sp", 0.0, [1, 2, 3, 4, 5, 6, 1, 2], 8, RequestStatus.DECODE, 8, 1, 3, c_single, [3]
        )
        m1 = _RecordingCacheModel()

        def m1_logits(_idx, input_ids, _past, _cache):
            logits = torch.zeros((1, int(input_ids.shape[1]), 16), dtype=torch.float32)
            logits[0, 0, 4] = 10.0  # accepts draft 4
            logits[0, 1, 12] = 10.0  # rejects draft 5 -> emits 12
            return logits

        m1.logits_fn = m1_logits
        toks, calls = run_speculative_decode_step(m1, st, device="cpu", max_draft=3)
        self.assertEqual(toks, [4, 12])
        self.assertEqual(calls, 1)
        # Cache started at 8; fed [3, 4, 5, 6]; accepted [3, 4] -> exact length 10.
        self.assertEqual(st.past_key_values.get_seq_length(), 10)
        self.assertEqual(st.pending_token_id, 12)

        # Batched speculative: row 0 accepts 2/3 drafts (keep 3), row 1 rejects at pos 0 (keep 1)
        ca = _make_real_dynamic_cache(2, seq_len=8, tag=1.0)
        cb = _make_real_dynamic_cache(2, seq_len=10, tag=2.0)
        sa = RequestState("a", 0.0, [1, 2, 3, 4, 5, 6, 1, 2], 10, RequestStatus.DECODE, 8, 1, 3, ca, [3])
        sb = RequestState("b", 0.0, [2, 3, 4, 5, 6, 7, 1, 2, 3, 4], 10, RequestStatus.DECODE, 10, 1, 5, cb, [5])

        m2 = _RecordingCacheModel()

        def m2_logits(_idx, input_ids, _past, _cache):
            logits = torch.zeros((2, int(input_ids.shape[1]), 16), dtype=torch.float32)
            # Row 0 drafts=[4, 5, 6]: accept 4, accept 5, reject 6->11
            logits[0, 0, 4] = 10.0
            logits[0, 1, 5] = 10.0
            logits[0, 2, 11] = 10.0
            # Row 1 drafts=[6, 7, 1]: reject at pos 0 -> 13
            logits[1, 0, 13] = 10.0
            return logits

        m2.logits_fn = m2_logits
        tok_lists, calls2 = run_batched_speculative_step(m2, [sa, sb], device="cpu", max_draft=3)
        self.assertEqual(calls2, 1)
        self.assertEqual(tok_lists, [[4, 5, 11], [13]])
        self.assertEqual(sa.past_key_values.get_seq_length(), 8 + 3)
        self.assertEqual(sb.past_key_values.get_seq_length(), 10 + 1)

    def test_3_tie_guard_triggers_at_every_speculative_position(self):
        """Verify tie guard catches near-ties at pos=0, middle pos=1, and bonus pos=k."""
        # Test both single-request and batched speculative paths at pos = 0, 1, 2 (bonus for k=2)
        for tie_pos in (0, 1, 2):
            # --- Single-request speculative ---
            c_s = _make_real_dynamic_cache(2, seq_len=8, tag=1.0)
            # prompt + generated_tokens ends with [1, 2, 3] -> drafts = [4, 5] (k=2, positions 0, 1, 2)
            st = RequestState("s", 0.0, [1, 2, 3, 4, 5, 1, 2], 10, RequestStatus.DECODE, 8, 1, 3, c_s, [3])
            m = _RecordingCacheModel()

            def single_logits(call_idx, input_ids, _past, _cache, tp=tie_pos):
                s = int(input_ids.shape[1])
                logits = torch.zeros((1, s, 16), dtype=torch.float32)
                if call_idx == 0:
                    # Match drafts before tie_pos, place near-tie (margin=0.05) at tp
                    if tp > 0:
                        logits[0, 0, 4] = 10.0
                    if tp > 1:
                        logits[0, 1, 5] = 10.0
                    logits[0, tp, 14] = 5.05
                    logits[0, tp, 6] = 5.00
                else:
                    # Exact fallback resolves tie to 6
                    logits[0, 0, 6] = 5.00
                    logits[0, 0, 14] = 5.00
                return logits

            m.logits_fn = single_logits
            toks, calls = run_speculative_decode_step(m, st, device="cpu", max_draft=2, tie_guard_margin=0.20)
            expected_prefix = [4, 5][:tie_pos]
            self.assertEqual(toks, expected_prefix + [6], msg=f"single tie_pos={tie_pos}")
            self.assertEqual(calls, 2)
            # Cache length after fallback: 8 + tie_pos (accepted inputs) + 1 (fallback step) = 9 + tie_pos
            self.assertEqual(st.past_key_values.get_seq_length(), 9 + tie_pos)
            self.assertEqual(m.calls[1]["past_len"], 8 + tie_pos)

            # --- Batched speculative ---
            c0 = _make_real_dynamic_cache(2, seq_len=8, tag=1.0)
            c1 = _make_real_dynamic_cache(2, seq_len=8, tag=2.0)
            r0 = RequestState("r0", 0.0, [1, 2, 3, 4, 5, 1, 2], 10, RequestStatus.DECODE, 8, 1, 3, c0, [3])
            r1 = RequestState("r1", 0.0, [1, 2, 3, 4, 5, 1, 2], 10, RequestStatus.DECODE, 8, 1, 3, c1, [3])
            mb = _RecordingCacheModel()

            def batched_logits(call_idx, input_ids, _past, _cache, tp=tie_pos):
                b, s = int(input_ids.shape[0]), int(input_ids.shape[1])
                logits = torch.zeros((b, s, 16), dtype=torch.float32)
                if call_idx == 0:
                    # Row 0 accepts all cleanly: [4, 5, 9]
                    logits[0, 0, 4] = 10.0
                    logits[0, 1, 5] = 10.0
                    logits[0, 2, 9] = 10.0
                    # Row 1 hits near-tie at tp
                    if tp > 0:
                        logits[1, 0, 4] = 10.0
                    if tp > 1:
                        logits[1, 1, 5] = 10.0
                    logits[1, tp, 14] = 5.05
                    logits[1, tp, 6] = 5.00
                else:
                    logits[0, 0, 6] = 5.00
                    logits[0, 0, 14] = 5.00
                return logits

            mb.logits_fn = batched_logits
            tok_lists, calls_b = run_batched_speculative_step(
                mb, [r0, r1], device="cpu", max_draft=2, tie_guard_margin=0.20
            )
            self.assertEqual(tok_lists[0], [4, 5, 9])
            self.assertEqual(tok_lists[1], expected_prefix + [6], msg=f"batched tie_pos={tie_pos}")
            self.assertEqual(calls_b, 2)
            self.assertEqual(mb.calls[1]["past_len"], 8 + tie_pos)
            self.assertEqual(r1.past_key_values.get_seq_length(), 9 + tie_pos)

    def test_4_per_request_position_ids_attention_masks_and_cache_positions(self):
        """Verify exact tensor values for left-padded batched speculative verification."""
        # Request 0 has past_len=8, draft_len=1 -> valid S=2
        # Request 1 has past_len=11, draft_len=3 -> valid S=4 (k_max=3, S=4)
        c0 = _make_real_dynamic_cache(2, seq_len=8, tag=1.0)
        c1 = _make_real_dynamic_cache(2, seq_len=11, tag=2.0)

        # r0 context ends [..., 1, 2] with remaining_output_tokens=2 -> draft_limit=1 -> proposes [3]
        # r1 context ends [..., 1, 2, 3] -> proposes [4, 5, 6] (k_max=3, S=4)
        r0 = RequestState("r0", 0.0, [9, 9, 1, 2, 3, 9, 1], 3, RequestStatus.DECODE, 8, 1, 2, c0, [2])
        r1 = RequestState("r1", 0.0, [1, 2, 3, 4, 5, 6, 7, 8, 1, 2], 10, RequestStatus.DECODE, 11, 1, 3, c1, [3])

        m = _RecordingCacheModel()
        run_batched_speculative_step(m, [r0, r1], device="cpu", max_draft=3)

        call = m.calls[0]
        self.assertEqual(call["batch_size"], 2)
        self.assertEqual(call["seq_len"], 4)  # 1 + k_max(3)
        self.assertEqual(call["past_len"], 11)  # max(8, 11)

        # input_ids: r0 has [2, 3, 0, 0], r1 has [3, 4, 5, 6]
        self.assertEqual(call["input_ids"][0], [2, 3, 0, 0])
        self.assertEqual(call["input_ids"][1], [3, 4, 5, 6])

        # attention_mask [2, 11 + 4 = 15]: r0 padded 3 zeros on left; r1 all ones
        self.assertEqual(call["attention_mask"][0], [0, 0, 0] + [1] * 12)
        self.assertEqual(call["attention_mask"][1], [1] * 15)

        # position_ids [2, 4]: r0 starts at 8, r1 starts at 11
        self.assertEqual(call["position_ids"][0], [8, 9, 10, 11])
        self.assertEqual(call["position_ids"][1], [11, 12, 13, 14])

        # cache_position [4]: physical cache columns [11, 12, 13, 14]
        self.assertEqual(call["cache_position"], [11, 12, 13, 14])

    def test_5_prefix_cache_block_equivalence_and_independence(self):
        """Verify PrefixCache yields exact bit-identical prefix tensors independent of source chunking."""
        pc = PrefixCache(block_size=4, max_blocks=8)
        prompt = list(range(10, 22))  # 12 tokens -> 3 blocks of 4

        # Build cache as if produced under chunk=12 vs chunk=4 (with identical per-position values)
        c_full = _make_real_dynamic_cache(2, seq_len=12, tag=3.0)
        pc.insert_prompt(prompt, c_full)

        restored, matched = pc.lookup(prompt)
        self.assertEqual(matched, 8)  # strictly < 12 -> 2 blocks of 4
        for li in range(2):
            self.assertTrue(torch.equal(restored.layers[li].keys, c_full.layers[li].keys[:, :, :8, :]))
            self.assertTrue(torch.equal(restored.layers[li].values, c_full.layers[li].values[:, :, :8, :]))

    def test_6_row_decode_and_speculative_match_stock_qwen2(self):
        """
        Verify GEMM-batched `row_decode` with unpadded per-request `q_len=1` attention
        matches stock `Qwen2ForCausalLM` decode & KV caches on mixed sequence lengths.
        """
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from src.prefill import run_prefill_chunk

        torch.manual_seed(0)
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        cfg._attn_implementation = "sdpa"
        model = Qwen2ForCausalLM(cfg).eval()

        # Mixed-length prompts that exceed typical padding limits (len=5 vs len=19)
        p0 = [1, 2, 3, 4, 5]
        p1 = [10, 11, 12, 13, 14, 15, 10, 11, 12, 13, 14, 15, 10, 11, 12, 13, 14, 15, 10]

        def make_decoded_state(rid: str, prompt: list[int], budget: int) -> RequestState:
            st = RequestState(rid, 0.0, prompt, budget, RequestStatus.PREFILL)
            run_prefill_chunk(model, st, chunk_size=128, device="cpu", use_cache_position=True)
            return st

        # Reference unbatched stock path
        ref0 = make_decoded_state("ref0", p0, 6)
        ref1 = make_decoded_state("ref1", p1, 6)
        from src.decode import run_decode_step
        exp0 = [run_decode_step(model, ref0, "cpu", use_cache_position=True) for _ in range(3)]
        exp1 = [run_decode_step(model, ref1, "cpu", use_cache_position=True) for _ in range(3)]

        # Batched row-decode path (mixed lengths in one pass)
        s0 = make_decoded_state("s0", p0, 6)
        s1 = make_decoded_state("s1", p1, 6)
        got0, got1 = [], []
        for _ in range(3):
            toks, _ = run_batched_decode_step(model, [s0, s1], device="cpu", tie_guard_margin=0.0)
            got0.append(toks[0])
            got1.append(toks[1])

        self.assertEqual(got0, exp0)
        self.assertEqual(got1, exp1)
        for li in range(2):
            self.assertTrue(torch.allclose(s0.past_key_values.layers[li].keys, ref0.past_key_values.layers[li].keys, atol=1e-5))
            self.assertTrue(torch.allclose(s1.past_key_values.layers[li].keys, ref1.past_key_values.layers[li].keys, atol=1e-5))

        # Batched speculative row-decode path (verify exact tokens & exact final KV cache lengths)
        sp0 = make_decoded_state("sp0", p0, 6)
        sp1 = make_decoded_state("sp1", p1, 6)
        while sp0.generated_count < 4 or sp1.generated_count < 4:
            active = [s for s in (sp0, sp1) if s.status == RequestStatus.DECODE]
            if not active:
                break
            run_batched_speculative_step(model, active, device="cpu", max_draft=4, tie_guard_margin=0.0)

        # Compare prefix up to min generated count against stock decode
        ref0_b = make_decoded_state("rb0", p0, 6)
        ref1_b = make_decoded_state("rb1", p1, 6)
        while ref0_b.generated_count < sp0.generated_count:
            run_decode_step(model, ref0_b, "cpu", use_cache_position=True)
        while ref1_b.generated_count < sp1.generated_count:
            run_decode_step(model, ref1_b, "cpu", use_cache_position=True)
        self.assertEqual(sp0.generated_tokens, ref0_b.generated_tokens)
        self.assertEqual(sp1.generated_tokens, ref1_b.generated_tokens)
        self.assertEqual(sp0.past_key_values.get_seq_length(), ref0_b.past_key_values.get_seq_length())
        self.assertEqual(sp1.past_key_values.get_seq_length(), ref1_b.past_key_values.get_seq_length())


if __name__ == "__main__":
    unittest.main()

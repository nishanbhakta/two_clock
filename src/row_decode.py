"""
row_decode.py — GEMM-batched, unpadded per-request SDPA decode & speculative verify.

Why this architecture:
  - Linear projections (`q/k/v/o_proj`, `mlp`, `lm_head`), RMSNorm, and RoPE run
    on stacked `[M, 1, K]` tensors so weight reads (~3 GB/token) are shared
    across all active requests in one pass.
  - Self-attention runs unpadded `q_len = 1` per request (`attention_mask = None`)
    directly against each request's contiguous `DynamicCache`, avoiding any
    left-padding attention-mask differences, bucket length restrictions, or
    per-step 28-layer batched KV copies.
  - Speculative candidate positions `[pending, d_1, ..., d_k]` flatten cleanly
    into `k + 1` rows in the same `[M, 1, K]` pass, each attending to its own
    contiguous `[0 : L + j + 1]` prefix with zero `q_len > 1` causal-kernel shift
    and zero `DynamicCache.crop()` rollbacks (only accepted slices commit).
"""

from __future__ import annotations

from typing import Any

import torch


def supports_row_decode(model: Any, caches: list[Any]) -> bool:
    """
    Return True if `model` exposes Qwen2 decoder internals and every cache in
    `caches` is an initialized HF `DynamicCache`.
    """
    if not caches:
        return False
    base = getattr(model, "model", None)
    if base is None or getattr(model, "lm_head", None) is None:
        return False
    if not all(hasattr(base, attr) for attr in ("layers", "embed_tokens", "rotary_emb", "norm")):
        return False
    num_layers = len(base.layers)
    if num_layers == 0:
        return False
    for cache in caches:
        layers = getattr(cache, "layers", None)
        if layers is None or len(layers) != num_layers:
            return False
        if not getattr(layers[0], "is_initialized", True):
            return False
    return True


@torch.inference_mode()
def run_row_batched_forward(
    model: Any,
    row_token_ids: list[int],
    row_positions: list[int],
    groups: list[tuple[Any, int, int]],
    device: str | torch.device,
) -> tuple[torch.Tensor, list[list[tuple[torch.Tensor, torch.Tensor]]]]:
    """
    Execute one GEMM-batched forward across `M = len(row_token_ids)` rows with
    unpadded per-request `q_len = 1` self-attention.

    Does NOT mutate `groups[gi][0]` caches in-place; returns
    `(logits[M, V], pending_kv_per_group)` so callers can commit only verified
    and tie-free slices via `commit_row_kv_slices`.
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, eager_attention_forward

    num_rows = len(row_token_ids)
    ids = torch.tensor(row_token_ids, dtype=torch.long, device=device).unsqueeze(1)
    pos = torch.tensor(row_positions, dtype=torch.long, device=device).unsqueeze(1)

    m = model.model
    h = m.embed_tokens(ids)
    cos, sin = m.rotary_emb(h, pos)

    num_layers = len(m.layers)
    pending_kv: list[list[tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in groups]
    attn_iface_cache: dict[str, Any] = {}

    for li, layer in enumerate(m.layers):
        attn = layer.self_attn
        x = layer.input_layernorm(h)

        q = attn.q_proj(x).view(num_rows, 1, -1, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(x).view(num_rows, 1, -1, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(x).view(num_rows, 1, -1, attn.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        attn_impl = getattr(getattr(attn, "config", None), "_attn_implementation", "sdpa")
        attn_fn = attn_iface_cache.get(attn_impl)
        if attn_fn is None:
            attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(attn_impl, eager_attention_forward)
            attn_iface_cache[attn_impl] = attn_fn
        sliding_window = getattr(attn, "sliding_window", None)

        attn_outs: list[torch.Tensor] = []
        for gi, (cache, start, end) in enumerate(groups):
            past_layer = cache.layers[li]
            past_k = past_layer.keys
            past_v = past_layer.values
            span = end - start

            # k[start:end] has shape [span, kv_heads, 1, head_dim] -> [1, kv_heads, span, head_dim]
            k_new = k[start:end].permute(2, 1, 0, 3).contiguous()
            v_new = v[start:end].permute(2, 1, 0, 3).contiguous()
            pending_kv[gi].append((k_new, v_new))

            full_k = torch.cat([past_k, k_new], dim=-2)
            full_v = torch.cat([past_v, v_new], dim=-2)

            if span == 1:
                o, _ = attn_fn(
                    attn,
                    q[start:end],
                    full_k,
                    full_v,
                    None,
                    dropout=0.0,
                    scaling=attn.scaling,
                    sliding_window=sliding_window,
                )
                attn_outs.append(o.reshape(1, 1, -1))
            else:
                base_len = int(past_k.shape[-2])
                for j in range(span):
                    end_len = base_len + j + 1
                    is_last = j == span - 1
                    k_slice = full_k if is_last else full_k[:, :, :end_len, :].contiguous()
                    v_slice = full_v if is_last else full_v[:, :, :end_len, :].contiguous()
                    o, _ = attn_fn(
                        attn,
                        q[start + j : start + j + 1],
                        k_slice,
                        v_slice,
                        None,
                        dropout=0.0,
                        scaling=attn.scaling,
                        sliding_window=sliding_window,
                    )
                    attn_outs.append(o.reshape(1, 1, -1))

        attn_cat = torch.cat(attn_outs, dim=0).contiguous()
        h = h + attn.o_proj(attn_cat)
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    logits = model.lm_head(m.norm(h))[:, 0, :]
    return logits, pending_kv


def commit_row_kv_slices(
    caches: list[Any],
    pending_kv: list[list[tuple[torch.Tensor, torch.Tensor]]],
    keep_counts: list[int],
) -> None:
    """Append `[0 : keep_count]` new KV slices into each request's `DynamicCache`."""
    for gi, keep in enumerate(keep_counts):
        if keep <= 0:
            continue
        cache = caches[gi]
        for li, (k_new, v_new) in enumerate(pending_kv[gi]):
            k_commit = k_new if k_new.shape[-2] == keep else k_new[:, :, :keep, :].contiguous()
            v_commit = v_new if v_new.shape[-2] == keep else v_new[:, :, :keep, :].contiguous()
            cache.update(k_commit, v_commit, li)

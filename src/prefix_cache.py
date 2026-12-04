"""
prefix_cache.py — Intra-replay prefix KV cache reuse using block-aligned tries.

Rules from `problem-statement.md`:
  - Prefix reuse based on inputs already seen in the *current replay* is allowed.
  - Every fresh engine instance starts with an empty prefix cache.
  - Never mutate shared cached tensors; restored caches own independent memory.

Design:
  - Prompt token IDs are indexed in a trie of fixed `block_size` (32-token) chunks.
  - Each trie node stores cloned `[1, num_kv_heads, block_size, head_dim]` tensors
    per transformer layer, so shared prefixes across multiple requests are stored
    only once in VRAM.
  - LRU-style block limit (`max_blocks`) bounds total VRAM overhead (~0.55 MiB
    per 32-token block on Qwen2.5-1.5B -> 128 blocks ≈ 70 MiB max).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class _TrieNode:
    token_block: tuple[int, ...]
    parent: _TrieNode | None
    layer_keys: list[torch.Tensor]
    layer_values: list[torch.Tensor]
    children: dict[tuple[int, ...], _TrieNode] = field(default_factory=dict)


class PrefixCache:
    """Per-engine-instance trie storing reusable prompt-prefix KV blocks."""

    def __init__(self, block_size: int = 32, max_blocks: int = 128) -> None:
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        self.block_size = block_size
        self.max_blocks = max_blocks
        self._root: dict[tuple[int, ...], _TrieNode] = {}
        self._lru: OrderedDict[int, _TrieNode] = OrderedDict()
        self.hits_tokens = 0
        self.stored_blocks = 0

    def lookup(
        self,
        prompt_ids: list[int],
        model_config: Any = None,
    ) -> tuple[Any, int]:
        """
        Find the longest cached block-aligned prefix strictly shorter than
        `len(prompt_ids)` (at least 1 prompt token remains for final logits).

        Returns `(restored_cache_or_None, matched_token_count)`.
        """
        max_usable = len(prompt_ids) - 1
        num_full_blocks = max_usable // self.block_size
        if num_full_blocks <= 0:
            return None, 0

        matched_nodes: list[_TrieNode] = []
        children = self._root
        for blk_idx in range(num_full_blocks):
            start = blk_idx * self.block_size
            key = tuple(prompt_ids[start : start + self.block_size])
            node = children.get(key)
            if node is None:
                break
            matched_nodes.append(node)
            self._lru.move_to_end(id(node), last=True)
            children = node.children

        if not matched_nodes:
            return None, 0

        from transformers import DynamicCache

        restored = DynamicCache(config=model_config) if model_config is not None else DynamicCache()
        num_layers = len(matched_nodes[0].layer_keys)
        for layer_idx in range(num_layers):
            if len(matched_nodes) == 1:
                k_cat = matched_nodes[0].layer_keys[layer_idx].clone()
                v_cat = matched_nodes[0].layer_values[layer_idx].clone()
            else:
                k_cat = torch.cat([n.layer_keys[layer_idx] for n in matched_nodes], dim=-2)
                v_cat = torch.cat([n.layer_values[layer_idx] for n in matched_nodes], dim=-2)
            restored.update(k_cat, v_cat, layer_idx)

        matched_tokens = len(matched_nodes) * self.block_size
        self.hits_tokens += matched_tokens
        return restored, matched_tokens

    def insert_prompt(self, prompt_ids: list[int], past_key_values: Any) -> int:
        """
        Store all complete `block_size` blocks from a prefilled `DynamicCache`.

        Returns the number of newly inserted blocks.
        """
        if not hasattr(past_key_values, "layers"):
            return 0

        total_blocks = len(prompt_ids) // self.block_size
        if total_blocks <= 0 or len(past_key_values.layers) == 0:
            return 0

        cached_len = past_key_values.get_seq_length()
        if cached_len < total_blocks * self.block_size:
            return 0

        inserted = 0
        parent: _TrieNode | None = None
        children = self._root
        num_layers = len(past_key_values.layers)

        for blk_idx in range(total_blocks):
            start = blk_idx * self.block_size
            end = start + self.block_size
            key = tuple(prompt_ids[start:end])
            node = children.get(key)
            if node is None:
                self._evict_if_needed()
                layer_keys = [
                    past_key_values.layers[li].keys[:, :, start:end, :].clone()
                    for li in range(num_layers)
                ]
                layer_values = [
                    past_key_values.layers[li].values[:, :, start:end, :].clone()
                    for li in range(num_layers)
                ]
                node = _TrieNode(
                    token_block=key,
                    parent=parent,
                    layer_keys=layer_keys,
                    layer_values=layer_values,
                )
                children[key] = node
                self._lru[id(node)] = node
                inserted += 1
                self.stored_blocks += 1
            else:
                self._lru.move_to_end(id(node), last=True)
            parent = node
            children = node.children

        return inserted

    def _evict_if_needed(self) -> None:
        while len(self._lru) >= self.max_blocks:
            # Evict least-recently-used leaf node if possible.
            evict_id = None
            for node_id, node in self._lru.items():
                if not node.children:
                    evict_id = node_id
                    break
            if evict_id is None:
                evict_id = next(iter(self._lru))
            node = self._lru.pop(evict_id)
            if node.parent is None:
                self._root.pop(node.token_block, None)
            else:
                node.parent.children.pop(node.token_block, None)

    def clear(self) -> None:
        self._root.clear()
        self._lru.clear()

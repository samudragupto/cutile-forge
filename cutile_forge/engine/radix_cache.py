"""Radix-tree and block-level prefix KV-caches with namespace isolation & LRU eviction."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass(frozen=True)
class PrefixNamespace:
    """Strict isolation key preventing cross-tenant, cross-model, or cross-config prefix hits."""

    tenant_id: str
    model_revision: str
    adapter_id: str = ""
    kv_dtype: str = "fp16"
    kv_layout: str = "paged_bh_sd"
    rope_config_hash: str = ""
    sliding_window: int = 0
    multimodal_hash: str = ""


def _resolve_namespace(
    *,
    tenant_id: str | None = "default",
    model_revision: str | None = "default",
    adapter_id: str = "",
    kv_dtype: str = "fp16",
    kv_layout: str = "paged_bh_sd",
    rope_config_hash: str = "",
    sliding_window: int | None = None,
    multimodal_hash: str = "",
) -> PrefixNamespace | None:
    """Normalize isolation metadata; return None (fail-closed) if required identity is empty."""
    if tenant_id is None or not str(tenant_id).strip():
        return None
    if model_revision is None or not str(model_revision).strip():
        return None
    return PrefixNamespace(
        tenant_id=str(tenant_id).strip(),
        model_revision=str(model_revision).strip(),
        adapter_id=str(adapter_id or ""),
        kv_dtype=str(kv_dtype or "fp16"),
        kv_layout=str(kv_layout or "paged_bh_sd"),
        rope_config_hash=str(rope_config_hash or ""),
        sliding_window=int(sliding_window or 0),
        multimodal_hash=str(multimodal_hash or ""),
    )


@dataclass
class _RadixNode:
    token_id: int
    children: dict[int, _RadixNode] = field(default_factory=dict)
    entry_key: tuple[PrefixNamespace, tuple[int, ...]] | None = None


@dataclass
class PrefixCacheEntry:
    """Cached KV tensors per layer and final prefill logits for a token prefix."""

    token_ids: tuple[int, ...]
    kv_per_layer: dict[int, tuple[torch.Tensor, torch.Tensor]]
    last_logits: torch.Tensor
    namespace: PrefixNamespace | None = None


class RadixPrefixCache:
    """Namespaced prefix-tree KV-cache with LRU eviction and fail-closed identity rules."""

    def __init__(self, max_entries: int = 64) -> None:
        self.max_entries = max(1, max_entries)
        self._roots: dict[PrefixNamespace, _RadixNode] = {}
        self._entries: OrderedDict[tuple[PrefixNamespace, tuple[int, ...]], PrefixCacheEntry] = (
            OrderedDict()
        )
        self.lookups: int = 0
        self.hits: int = 0
        self.partial_hits: int = 0
        self.evictions: int = 0
        self.rejected_lookups: int = 0

    @property
    def prefix_cache_hit_rate(self) -> float:
        return self.hits / float(max(1, self.lookups))

    def match_prefix(
        self,
        token_ids: list[int],
        *,
        tenant_id: str | None = "default",
        model_revision: str | None = "default",
        adapter_id: str = "",
        kv_dtype: str = "fp16",
        kv_layout: str = "paged_bh_sd",
        rope_config_hash: str = "",
        sliding_window: int | None = None,
        multimodal_hash: str = "",
    ) -> tuple[int, dict[int, tuple[torch.Tensor, torch.Tensor]] | None, torch.Tensor | None]:
        """Find the longest cached prefix of `token_ids` within the matching isolated namespace."""
        self.lookups += 1
        ns = _resolve_namespace(
            tenant_id=tenant_id,
            model_revision=model_revision,
            adapter_id=adapter_id,
            kv_dtype=kv_dtype,
            kv_layout=kv_layout,
            rope_config_hash=rope_config_hash,
            sliding_window=sliding_window,
            multimodal_hash=multimodal_hash,
        )
        if ns is None:
            self.rejected_lookups += 1
            return 0, None, None

        node = self._roots.get(ns)
        if node is None:
            return 0, None, None

        best_key: tuple[PrefixNamespace, tuple[int, ...]] | None = None
        for tok in token_ids:
            nxt = node.children.get(tok)
            if nxt is None:
                break
            node = nxt
            if node.entry_key is not None and node.entry_key in self._entries:
                best_key = node.entry_key

        if best_key is None:
            return 0, None, None

        self._entries.move_to_end(best_key)
        entry = self._entries[best_key]
        self.hits += 1
        matched_len = len(best_key[1])
        if matched_len < len(token_ids):
            self.partial_hits += 1
        return matched_len, entry.kv_per_layer, entry.last_logits

    def insert(
        self,
        token_ids: list[int],
        kv_per_layer: dict[int, tuple[torch.Tensor, torch.Tensor]],
        last_logits: torch.Tensor,
        *,
        tenant_id: str | None = "default",
        model_revision: str | None = "default",
        adapter_id: str = "",
        kv_dtype: str = "fp16",
        kv_layout: str = "paged_bh_sd",
        rope_config_hash: str = "",
        sliding_window: int | None = None,
        multimodal_hash: str = "",
    ) -> None:
        """Insert or refresh a cached prefix entry with LRU eviction (fail-closed if unkeyed)."""
        ns = _resolve_namespace(
            tenant_id=tenant_id,
            model_revision=model_revision,
            adapter_id=adapter_id,
            kv_dtype=kv_dtype,
            kv_layout=kv_layout,
            rope_config_hash=rope_config_hash,
            sliding_window=sliding_window,
            multimodal_hash=multimodal_hash,
        )
        tok_key = tuple(token_ids)
        if ns is None or not tok_key:
            return

        full_key = (ns, tok_key)
        if full_key in self._entries:
            self._entries.move_to_end(full_key)
            self._entries[full_key] = PrefixCacheEntry(
                token_ids=tok_key,
                kv_per_layer={
                    l_idx: (k.detach().clone(), v.detach().clone())
                    for l_idx, (k, v) in kv_per_layer.items()
                },
                last_logits=last_logits.detach().clone(),
                namespace=ns,
            )
            return

        while len(self._entries) >= self.max_entries:
            old_key, _ = self._entries.popitem(last=False)
            self._clear_tree_key(old_key)
            self.evictions += 1

        root = self._roots.setdefault(ns, _RadixNode(token_id=-1))
        node = root
        for tok in tok_key:
            if tok not in node.children:
                node.children[tok] = _RadixNode(token_id=tok)
            node = node.children[tok]
        node.entry_key = full_key
        self._entries[full_key] = PrefixCacheEntry(
            token_ids=tok_key,
            kv_per_layer={
                l_idx: (k.detach().clone(), v.detach().clone())
                for l_idx, (k, v) in kv_per_layer.items()
            },
            last_logits=last_logits.detach().clone(),
            namespace=ns,
        )

    def invalidate_model(
        self,
        model_revision: str | None = None,
        adapter_id: str | None = None,
        tenant_id: str | None = None,
    ) -> int:
        """Invalidate cached entries matching the given model/adapter/tenant filter."""
        to_del = []
        for full_key in self._entries:
            ns = full_key[0]
            if model_revision is not None and ns.model_revision != model_revision:
                continue
            if adapter_id is not None and ns.adapter_id != adapter_id:
                continue
            if tenant_id is not None and ns.tenant_id != tenant_id:
                continue
            to_del.append(full_key)
        for fk in to_del:
            self._entries.pop(fk, None)
            self._clear_tree_key(fk)
        return len(to_del)

    def _clear_tree_key(self, full_key: tuple[PrefixNamespace, tuple[int, ...]]) -> None:
        ns, tok_key = full_key
        node = self._roots.get(ns)
        if node is None:
            return
        for tok in tok_key:
            nxt = node.children.get(tok)
            if nxt is None:
                return
            node = nxt
        if node.entry_key == full_key:
            node.entry_key = None

    def clear(self) -> None:
        self._roots.clear()
        self._entries.clear()
        self.lookups = 0
        self.hits = 0
        self.partial_hits = 0
        self.evictions = 0
        self.rejected_lookups = 0


class BlockRadixPrefixCache:
    """Completed-block physical prefix cache over `DynamicBlockPool` with private suffix tails."""

    def __init__(self, block_pool: Any) -> None:
        self.pool = block_pool
        self.block_size: int = int(block_pool.block_size)
        # Map (PrefixNamespace, block_idx, tuple(tokens[:end])) -> physical block_id
        self._block_map: OrderedDict[tuple[PrefixNamespace, int, tuple[int, ...]], int] = (
            OrderedDict()
        )
        self._by_block_id: dict[int, tuple[PrefixNamespace, int, tuple[int, ...]]] = {}
        self.lookups: int = 0
        self.block_hits: int = 0
        self.rejected_lookups: int = 0
        self.pool.register_reclaim_callback(self._on_pool_block_reclaimed)

    def _on_pool_block_reclaimed(self, block_id: int, prefix_key: Any) -> None:
        key = self._by_block_id.pop(block_id, None)
        if key is not None:
            self._block_map.pop(key, None)
        elif prefix_key in self._block_map:
            self._block_map.pop(prefix_key, None)

    def match_blocks(
        self,
        prompt_ids: list[int],
        req_id: str | int | None = None,
        *,
        tenant_id: str | None = "default",
        model_revision: str | None = "default",
        adapter_id: str = "",
        kv_dtype: str = "fp16",
        kv_layout: str = "paged_bh_sd",
        rope_config_hash: str = "",
        sliding_window: int | None = None,
        multimodal_hash: str = "",
    ) -> tuple[int, list[int]]:
        """Match consecutive completed immutable prefix blocks, leaving >=1 private suffix token."""
        self.lookups += 1
        ns = _resolve_namespace(
            tenant_id=tenant_id,
            model_revision=model_revision,
            adapter_id=adapter_id,
            kv_dtype=kv_dtype,
            kv_layout=kv_layout,
            rope_config_hash=rope_config_hash,
            sliding_window=sliding_window,
            multimodal_hash=multimodal_hash,
        )
        if ns is None:
            self.rejected_lookups += 1
            return 0, []

        # Keep at least 1 token un-shared so suffix prefill runs in a fresh private tail block.
        max_completed_tokens = ((max(0, len(prompt_ids) - 1)) // self.block_size) * self.block_size
        n_full_blks = max_completed_tokens // self.block_size
        matched_ids: list[int] = []
        for blk_idx in range(n_full_blks):
            end = (blk_idx + 1) * self.block_size
            key = (ns, blk_idx, tuple(prompt_ids[:end]))
            bid = self._block_map.get(key)
            if bid is None:
                break
            meta = self.pool._blocks.get(bid)
            if meta is None or meta.prefix_key != key:
                self._block_map.pop(key, None)
                self._by_block_id.pop(bid, None)
                break
            self._block_map.move_to_end(key)
            if req_id is not None:
                self.pool.share_block(req_id, bid)
            matched_ids.append(bid)

        if matched_ids:
            self.block_hits += len(matched_ids)
        return len(matched_ids) * self.block_size, matched_ids

    def register_completed_blocks(
        self,
        req_id: str | int,
        prompt_ids: list[int],
        *,
        tenant_id: str | None = "default",
        model_revision: str | None = "default",
        adapter_id: str = "",
        kv_dtype: str = "fp16",
        kv_layout: str = "paged_bh_sd",
        rope_config_hash: str = "",
        sliding_window: int | None = None,
        multimodal_hash: str = "",
    ) -> int:
        """Publish completed prefix blocks `[0..max_completed)` as shareable immutable blocks."""
        ns = _resolve_namespace(
            tenant_id=tenant_id,
            model_revision=model_revision,
            adapter_id=adapter_id,
            kv_dtype=kv_dtype,
            kv_layout=kv_layout,
            rope_config_hash=rope_config_hash,
            sliding_window=sliding_window,
            multimodal_hash=multimodal_hash,
        )
        if ns is None:
            return 0
        req_blocks = self.pool.get_request_block_ids(req_id)
        max_completed = (max(0, len(prompt_ids) - 1)) // self.block_size
        registered = 0
        for blk_idx in range(min(max_completed, len(req_blocks))):
            bid = req_blocks[blk_idx]
            if bid is None:
                continue
            end = (blk_idx + 1) * self.block_size
            key = (ns, blk_idx, tuple(prompt_ids[:end]))
            if key in self._block_map:
                continue
            self.pool.mark_prefix_block(bid, prefix_key=key, req_id=req_id)
            self._block_map[key] = bid
            self._by_block_id[bid] = key
            registered += 1
        return registered

    def invalidate_namespace(
        self,
        model_revision: str | None = None,
        adapter_id: str | None = None,
        tenant_id: str | None = None,
    ) -> int:
        """Invalidate all block-cache mappings matching the given model/adapter/tenant filter."""

        def _matches(key: Any) -> bool:
            if not isinstance(key, tuple) or not key or not isinstance(key[0], PrefixNamespace):
                return False
            ns = key[0]
            if model_revision is not None and ns.model_revision != model_revision:
                return False
            if adapter_id is not None and ns.adapter_id != adapter_id:
                return False
            if tenant_id is not None and ns.tenant_id != tenant_id:
                return False
            return True

        stale_keys = [k for k in self._block_map if _matches(k)]
        for k in stale_keys:
            bid = self._block_map.pop(k, None)
            if bid is not None:
                self._by_block_id.pop(bid, None)
        self.pool.invalidate_prefix_blocks(predicate=_matches)
        return len(stale_keys)

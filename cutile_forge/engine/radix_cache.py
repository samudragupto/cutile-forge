"""Radix-tree and block-level prefix KV-caches with namespace isolation & LRU eviction."""

from __future__ import annotations

import sys
import threading
from collections import OrderedDict
from collections.abc import Callable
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
    pos_offset: int = 0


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
    pos_offset: int = 0,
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
        pos_offset=int(pos_offset or 0),
    )


def _default_block_hash(tokens: tuple[int, ...]) -> int:
    """Fast deterministic hash over canonical integer token chunk."""
    return hash(tokens)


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
    kv_scales_per_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None


class RadixPrefixCache:
    """Namespaced standalone prefix-tree KV-cache with LRU eviction and fail-closed identity rules.

    Note: Standalone dense-tensor cache clones K/V tensors for single-sequence fallback callers;
    continuous-batch HTTP/scheduler serving uses zero-copy `BlockRadixPrefixCache` instead.
    """

    def __init__(self, max_entries: int = 64) -> None:
        self.max_entries = max(1, max_entries)
        self._lock = threading.RLock()
        self._roots: dict[PrefixNamespace, _RadixNode] = {}
        self._entries: OrderedDict[tuple[PrefixNamespace, tuple[int, ...]], PrefixCacheEntry] = (
            OrderedDict()
        )
        self._ref_counts: dict[tuple[PrefixNamespace, tuple[int, ...]], int] = {}
        self.lookups: int = 0
        self.hits: int = 0
        self.partial_hits: int = 0
        self.evictions: int = 0
        self.rejected_lookups: int = 0
        self.kv_copy_count: int = 0

    @property
    def prefix_cache_hit_rate(self) -> float:
        return self.hits / float(max(1, self.lookups))

    def acquire_ref(self, entry_key: tuple[PrefixNamespace, tuple[int, ...]]) -> int:
        """Increment live reference pin count on a cached entry."""
        with self._lock:
            nxt = self._ref_counts.get(entry_key, 0) + 1
            self._ref_counts[entry_key] = nxt
            return nxt

    def release_ref(self, entry_key: tuple[PrefixNamespace, tuple[int, ...]]) -> int:
        """Decrement live reference pin count on a cached entry."""
        with self._lock:
            cur = self._ref_counts.get(entry_key, 0)
            if cur <= 1:
                self._ref_counts.pop(entry_key, None)
                return 0
            self._ref_counts[entry_key] = cur - 1
            return cur - 1

    def pin(self, entry_key: tuple[PrefixNamespace, tuple[int, ...]]) -> int:
        """Alias for `acquire_ref`."""
        return self.acquire_ref(entry_key)

    def unpin(self, entry_key: tuple[PrefixNamespace, tuple[int, ...]]) -> int:
        """Alias for `release_ref`."""
        return self.release_ref(entry_key)

    def match_prefix_ex(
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
        pos_offset: int = 0,
    ) -> tuple[
        int,
        dict[int, tuple[torch.Tensor, torch.Tensor]] | None,
        dict[int, tuple[torch.Tensor, torch.Tensor]] | None,
        torch.Tensor | None,
    ]:
        """Find longest cached prefix including optional raw quantization scales."""
        with self._lock:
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
                pos_offset=pos_offset,
            )
            if ns is None:
                self.rejected_lookups += 1
                return 0, None, None, None

            node = self._roots.get(ns)
            if node is None:
                return 0, None, None, None

            best_key: tuple[PrefixNamespace, tuple[int, ...]] | None = None
            for tok in token_ids:
                nxt = node.children.get(int(tok))
                if nxt is None:
                    break
                node = nxt
                if node.entry_key is not None and node.entry_key in self._entries:
                    best_key = node.entry_key

            if best_key is None:
                return 0, None, None, None

            self._entries.move_to_end(best_key)
            entry = self._entries[best_key]
            self.hits += 1
            matched_len = len(best_key[1])
            if matched_len < len(token_ids):
                self.partial_hits += 1
            return matched_len, entry.kv_per_layer, entry.kv_scales_per_layer, entry.last_logits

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
        pos_offset: int = 0,
    ) -> tuple[int, dict[int, tuple[torch.Tensor, torch.Tensor]] | None, torch.Tensor | None]:
        """Find the longest cached prefix of `token_ids` within the matching isolated namespace."""
        m_len, kv_map, _scales, logits = self.match_prefix_ex(
            token_ids,
            tenant_id=tenant_id,
            model_revision=model_revision,
            adapter_id=adapter_id,
            kv_dtype=kv_dtype,
            kv_layout=kv_layout,
            rope_config_hash=rope_config_hash,
            sliding_window=sliding_window,
            multimodal_hash=multimodal_hash,
            pos_offset=pos_offset,
        )
        return m_len, kv_map, logits

    def _evict_one_unpinned_locked(self) -> bool:
        victim: tuple[PrefixNamespace, tuple[int, ...]] | None = None
        for full_key in self._entries:
            if self._ref_counts.get(full_key, 0) <= 0:
                victim = full_key
                break
        if victim is None:
            victim, _ = self._entries.popitem(last=False)
        else:
            self._entries.pop(victim, None)
        self._clear_tree_key(victim)
        self.evictions += 1
        return True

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
        pos_offset: int = 0,
        kv_scales_per_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        """Insert or refresh a cached prefix entry with LRU eviction (fail-closed if unkeyed)."""
        with self._lock:
            ns = _resolve_namespace(
                tenant_id=tenant_id,
                model_revision=model_revision,
                adapter_id=adapter_id,
                kv_dtype=kv_dtype,
                kv_layout=kv_layout,
                rope_config_hash=rope_config_hash,
                sliding_window=sliding_window,
                multimodal_hash=multimodal_hash,
                pos_offset=pos_offset,
            )
            tok_key = tuple(int(t) for t in token_ids)
            if ns is None or not tok_key:
                return

            cloned_kv = {
                l_idx: (k.detach().clone(), v.detach().clone())
                for l_idx, (k, v) in kv_per_layer.items()
            }
            cloned_scales = (
                {
                    l_idx: (ks.detach().clone(), vs.detach().clone())
                    for l_idx, (ks, vs) in kv_scales_per_layer.items()
                }
                if kv_scales_per_layer is not None
                else None
            )
            self.kv_copy_count += len(cloned_kv)

            full_key = (ns, tok_key)
            if full_key in self._entries:
                self._entries.move_to_end(full_key)
                self._entries[full_key] = PrefixCacheEntry(
                    token_ids=tok_key,
                    kv_per_layer=cloned_kv,
                    last_logits=last_logits.detach().clone(),
                    namespace=ns,
                    kv_scales_per_layer=cloned_scales,
                )
                return

            while len(self._entries) >= self.max_entries:
                self._evict_one_unpinned_locked()

            root = self._roots.setdefault(ns, _RadixNode(token_id=-1))
            node = root
            for tok in tok_key:
                if tok not in node.children:
                    node.children[tok] = _RadixNode(token_id=tok)
                node = node.children[tok]
            node.entry_key = full_key
            self._entries[full_key] = PrefixCacheEntry(
                token_ids=tok_key,
                kv_per_layer=cloned_kv,
                last_logits=last_logits.detach().clone(),
                namespace=ns,
                kv_scales_per_layer=cloned_scales,
            )

    def invalidate_model(
        self,
        model_revision: str | None = None,
        adapter_id: str | None = None,
        tenant_id: str | None = None,
    ) -> int:
        """Invalidate cached entries matching the given model/adapter/tenant filter."""
        with self._lock:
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
                self._ref_counts.pop(fk, None)
                self._clear_tree_key(fk)
            return len(to_del)

    def _clear_tree_key(self, full_key: tuple[PrefixNamespace, tuple[int, ...]]) -> None:
        ns, tok_key = full_key
        root = self._roots.get(ns)
        if root is None:
            return
        path: list[tuple[_RadixNode, int, _RadixNode]] = []
        node = root
        for tok in tok_key:
            nxt = node.children.get(tok)
            if nxt is None:
                return
            path.append((node, tok, nxt))
            node = nxt
        if node.entry_key == full_key:
            node.entry_key = None
        for parent, tok, child in reversed(path):
            if child.entry_key is None and not child.children:
                parent.children.pop(tok, None)
            else:
                break
        if root.entry_key is None and not root.children:
            self._roots.pop(ns, None)

    def clear(self) -> None:
        with self._lock:
            self._roots.clear()
            self._entries.clear()
            self._ref_counts.clear()
            self.lookups = 0
            self.hits = 0
            self.partial_hits = 0
            self.evictions = 0
            self.rejected_lookups = 0
            self.kv_copy_count = 0


@dataclass(slots=True)
class _BlockRadixNode:
    block_tokens: tuple[int, ...]
    pos_offset: int
    namespace: PrefixNamespace
    chunk_hash: int = 0
    block_id: int | None = None
    parent: _BlockRadixNode | None = None
    children: dict[int, list[_BlockRadixNode]] = field(default_factory=dict)


class BlockRadixPrefixCache:
    """Zero-copy $O(1)$-per-block radix prefix cache backed by `DynamicBlockPool`."""

    def __init__(
        self,
        block_pool: Any,
        *,
        _hash_fn: Callable[[tuple[int, ...]], int] | None = None,
    ) -> None:
        self.pool = block_pool
        self.block_size: int = int(block_pool.block_size)
        self._lock = threading.RLock()
        self._hash_fn: Callable[[tuple[int, ...]], int] = _hash_fn or _default_block_hash
        self._roots: dict[PrefixNamespace, _BlockRadixNode] = {}
        self._by_block_id: dict[int, _BlockRadixNode] = {}
        self.lookups: int = 0
        self.request_hits: int = 0
        self.request_misses: int = 0
        self.block_hits: int = 0
        self.hit_tokens: int = 0
        self.rejected_lookups: int = 0
        self.collision_rejections: int = 0
        self.pool.register_reclaim_callback(self._on_pool_block_reclaimed)

    @property
    def hits(self) -> int:
        return self.request_hits

    @property
    def prefix_cache_hit_rate(self) -> float:
        return float(self.request_hits) / float(max(1, self.lookups))

    @property
    def active_cached_blocks(self) -> int:
        with self._lock:
            return len(self._by_block_id)

    def invalidate_model(
        self,
        model_revision: str | None = None,
        adapter_id: str | None = None,
        tenant_id: str | None = None,
    ) -> int:
        """Alias for `invalidate_namespace`."""
        return self.invalidate_namespace(
            model_revision=model_revision,
            adapter_id=adapter_id,
            tenant_id=tenant_id,
        )

    def index_overhead_bytes(self) -> int:
        """Accounted metadata estimate (`96 B/node + 64 B/root`); excludes CPython headers, tuples & dicts."""
        with self._lock:
            return len(self._by_block_id) * 96 + len(self._roots) * 64

    def index_bytes_per_cached_block(self) -> float:
        """Accounted metadata estimate per active cached block (excludes CPython object/dict overhead)."""
        with self._lock:
            n = len(self._by_block_id)
            if n <= 0:
                return 0.0
            return float(self.index_overhead_bytes()) / float(n)

    def cpython_index_overhead_bytes(self) -> int:
        """Measure recursive CPython object-graph byte size (`sys.getsizeof`, deduplicated by `id`)."""
        with self._lock:
            seen: set[int] = set()

            def _deep_size(obj: Any) -> int:
                oid = id(obj)
                if oid in seen:
                    return 0
                seen.add(oid)
                sz = sys.getsizeof(obj)
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        sz += _deep_size(k) + _deep_size(v)
                elif isinstance(obj, (list, tuple, set, frozenset)):
                    for item in obj:
                        sz += _deep_size(item)
                elif hasattr(obj, "__dict__"):
                    sz += _deep_size(obj.__dict__)
                return sz

            return _deep_size(self._roots) + _deep_size(self._by_block_id)

    def cpython_index_bytes_per_cached_block(self) -> float:
        """Measured recursive CPython object-graph bytes per active cached block."""
        with self._lock:
            n = len(self._by_block_id)
            if n <= 0:
                return 0.0
            return float(self.cpython_index_overhead_bytes()) / float(n)

    def _prune_node_locked(self, node: _BlockRadixNode) -> None:
        cur = node
        while cur.parent is not None and cur.block_id is None and not cur.children:
            par = cur.parent
            bucket = par.children.get(cur.chunk_hash)
            if bucket is not None:
                par.children[cur.chunk_hash] = [c for c in bucket if c is not cur]
                if not par.children[cur.chunk_hash]:
                    par.children.pop(cur.chunk_hash, None)
            cur = par
        if cur.parent is None and not cur.children and cur.block_id is None:
            self._roots.pop(cur.namespace, None)

    def _on_pool_block_reclaimed(self, block_id: int, prefix_key: Any) -> None:
        _ = prefix_key
        with self._lock:
            node = self._by_block_id.pop(block_id, None)
            if node is not None:
                node.block_id = None
                self._prune_node_locked(node)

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
        allow_full_prompt: bool = False,
    ) -> tuple[int, list[int]]:
        r"""Match consecutive immutable prefix blocks in $O(L / block\_size)$ with canonical verification."""
        with self._lock:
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
                self.request_misses += 1
                return 0, []

            root = self._roots.get(ns)
            if root is None:
                self.request_misses += 1
                return 0, []

            n_tok = len(prompt_ids)
            n_full_blks = (
                (n_tok // self.block_size)
                if allow_full_prompt
                else (max(0, n_tok - 1) // self.block_size)
            )
            matched_ids: list[int] = []
            node = root
            for blk_idx in range(n_full_blks):
                start = blk_idx * self.block_size
                end = start + self.block_size
                blk_tokens = tuple(int(x) for x in prompt_ids[start:end])
                ch = self._hash_fn(blk_tokens)
                bucket = node.children.get(ch)
                if not bucket:
                    break
                matched_child: _BlockRadixNode | None = None
                saw_collision_candidate = False
                for cand in bucket:
                    if cand.block_tokens == blk_tokens and cand.pos_offset == start:
                        matched_child = cand
                        break
                    saw_collision_candidate = True
                if matched_child is None:
                    if saw_collision_candidate:
                        self.collision_rejections += 1
                    break
                bid = matched_child.block_id
                if bid is None:
                    break
                meta = self.pool._blocks.get(bid)
                if (
                    meta is None
                    or meta.prefix_key is None
                    or meta.token_ids != blk_tokens
                    or meta.pos_offset != start
                    or meta.namespace != ns
                ):
                    self.collision_rejections += 1
                    self._by_block_id.pop(bid, None)
                    matched_child.block_id = None
                    self._prune_node_locked(matched_child)
                    break

                self.pool.touch_block(bid)
                if req_id is not None:
                    self.pool.share_block(req_id, bid)
                matched_ids.append(bid)
                node = matched_child

            if matched_ids:
                self.request_hits += 1
                self.block_hits += len(matched_ids)
                self.hit_tokens += len(matched_ids) * self.block_size
            else:
                self.request_misses += 1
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
        include_final_block: bool = False,
    ) -> int:
        """Publish completed full blocks (`include_final_block` includes exact multiples)."""
        with self._lock:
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
            norm_ids = [int(x) for x in prompt_ids]
            req_blocks = self.pool.get_request_block_ids(req_id)
            max_completed = (
                (len(norm_ids) // self.block_size)
                if include_final_block
                else (max(0, len(norm_ids) - 1) // self.block_size)
            )
            if max_completed <= 0 or not req_blocks:
                return 0

            root = self._roots.setdefault(
                ns, _BlockRadixNode(block_tokens=(), pos_offset=-1, namespace=ns)
            )
            node = root
            registered = 0
            for blk_idx in range(min(max_completed, len(req_blocks))):
                bid = req_blocks[blk_idx]
                if bid is None:
                    break
                start = blk_idx * self.block_size
                end = start + self.block_size
                blk_tokens = tuple(norm_ids[start:end])
                ch = self._hash_fn(blk_tokens)
                bucket = node.children.setdefault(ch, [])
                child: _BlockRadixNode | None = None
                for cand in bucket:
                    if cand.block_tokens == blk_tokens and cand.pos_offset == start:
                        child = cand
                        break
                if child is None:
                    child = _BlockRadixNode(
                        block_tokens=blk_tokens,
                        pos_offset=start,
                        namespace=ns,
                        chunk_hash=ch,
                        block_id=bid,
                        parent=node,
                    )
                    bucket.append(child)
                    key = (ns, blk_idx, ch, blk_tokens)
                    self.pool.mark_prefix_block(
                        bid,
                        prefix_key=key,
                        req_id=req_id,
                        token_ids=blk_tokens,
                        pos_offset=start,
                        namespace=ns,
                    )
                    self._by_block_id[bid] = child
                    registered += 1
                elif child.block_id is None or child.block_id not in self.pool._blocks:
                    child.block_id = bid
                    key = (ns, blk_idx, ch, blk_tokens)
                    self.pool.mark_prefix_block(
                        bid,
                        prefix_key=key,
                        req_id=req_id,
                        token_ids=blk_tokens,
                        pos_offset=start,
                        namespace=ns,
                    )
                    self._by_block_id[bid] = child
                    registered += 1
                node = child
            return registered

    def invalidate_namespace(
        self,
        model_revision: str | None = None,
        adapter_id: str | None = None,
        tenant_id: str | None = None,
    ) -> int:
        """Invalidate all block-cache mappings matching the given model/adapter/tenant filter."""
        with self._lock:

            def _ns_matches(ns: PrefixNamespace) -> bool:
                if model_revision is not None and ns.model_revision != model_revision:
                    return False
                if adapter_id is not None and ns.adapter_id != adapter_id:
                    return False
                if tenant_id is not None and ns.tenant_id != tenant_id:
                    return False
                return True

            def _key_matches(key: Any) -> bool:
                if not isinstance(key, tuple) or not key or not isinstance(key[0], PrefixNamespace):
                    return False
                return _ns_matches(key[0])

            for ns in [n for n in self._roots if _ns_matches(n)]:
                self._roots.pop(ns, None)
            to_pop = [bid for bid, node in self._by_block_id.items() if _ns_matches(node.namespace)]
            for bid in to_pop:
                self._by_block_id.pop(bid, None)
            self.pool.invalidate_prefix_blocks(predicate=_key_matches)
            return len(to_pop)

    def clear(self) -> None:
        """Clear all indexed prefix nodes and invalidate cached blocks in pool."""
        with self._lock:
            self.invalidate_namespace()
            self.lookups = 0
            self.request_hits = 0
            self.request_misses = 0
            self.block_hits = 0
            self.hit_tokens = 0
            self.rejected_lookups = 0
            self.collision_rejections = 0

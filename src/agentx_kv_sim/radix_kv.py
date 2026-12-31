from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable, List, Set, Tuple


class EvictionPolicy(str, Enum):
    LRU = "lru"
    LFU = "lfu"
    SESSION_TTL = "session_ttl"
    FORK_AWARE = "fork_aware"


@dataclass
class BlockMeta:
    key: Tuple[str, int]  # (session_scope, prefix_block_hash)
    last_access_ms: float
    access_count: int = 1
    session_id: str = ""
    pin_count: int = 0  # >0 when active subagent branches depend on this prefix


@dataclass
class LookupResult:
    total_blocks: int
    l1_hits: int
    l2_hits: int
    misses: int
    offload_blocks: int
    reload_blocks: int


class MultiTierRadixKVCache:
    """Pure-CPU multi-tier prefix KV cache modeling L1 (HBM) and L2 (DRAM).

    Tracks contiguous prefix matching per (session_scope, hash_id) with shared
    system prefix across sessions, plus pluggable eviction policies.
    """

    def __init__(
        self,
        l1_capacity_blocks: int = 1200,
        l2_capacity_blocks: int = 4800,
        policy: EvictionPolicy = EvictionPolicy.LRU,
        session_ttl_ms: float = 15000.0,
        shared_system_max_id: int = 100,
    ) -> None:
        self.l1_capacity = l1_capacity_blocks
        self.l2_capacity = l2_capacity_blocks
        self.policy = policy
        self.session_ttl_ms = session_ttl_ms
        self.shared_system_max_id = shared_system_max_id

        self.l1: Dict[Tuple[str, int], BlockMeta] = {}
        self.l2: Dict[Tuple[str, int], BlockMeta] = {}
        self.active_sessions: Set[str] = set()

    def _scope_key(self, session_id: str, block_hash: int) -> Tuple[str, int]:
        if block_hash <= self.shared_system_max_id:
            return ("__global_sys__", block_hash)
        return (session_id, block_hash)

    def pin_prefix(self, session_id: str, hash_ids: Iterable[int]) -> None:
        if self.policy != EvictionPolicy.FORK_AWARE:
            return
        for h in hash_ids:
            k = self._scope_key(session_id, h)
            if k in self.l1:
                self.l1[k].pin_count += 1
            elif k in self.l2:
                self.l2[k].pin_count += 1

    def unpin_prefix(self, session_id: str, hash_ids: Iterable[int]) -> None:
        if self.policy != EvictionPolicy.FORK_AWARE:
            return
        for h in hash_ids:
            k = self._scope_key(session_id, h)
            if k in self.l1:
                self.l1[k].pin_count = max(0, self.l1[k].pin_count - 1)
            elif k in self.l2:
                self.l2[k].pin_count = max(0, self.l2[k].pin_count - 1)

    def mark_session_active(self, session_id: str) -> None:
        self.active_sessions.add(session_id)

    def mark_session_done(self, session_id: str) -> None:
        self.active_sessions.discard(session_id)

    def _select_victim(self, store: Dict[Tuple[str, int], BlockMeta], now_ms: float) -> Tuple[str, int]:
        if self.policy == EvictionPolicy.LRU:
            return min(store.items(), key=lambda kv: kv[1].last_access_ms)[0]
        if self.policy == EvictionPolicy.LFU:
            return min(store.items(), key=lambda kv: (kv[1].access_count, kv[1].last_access_ms))[0]
        if self.policy == EvictionPolicy.SESSION_TTL:
            def score_ttl(item: Tuple[Tuple[str, int], BlockMeta]) -> Tuple[int, float]:
                meta = item[1]
                expired = (meta.session_id not in self.active_sessions) or (
                    (now_ms - meta.last_access_ms) > self.session_ttl_ms
                )
                return (0 if expired else 1, meta.last_access_ms)
            return min(store.items(), key=score_ttl)[0]
        # FORK_AWARE: strongly protect pinned fork prefixes & active sessions before LRU fallback
        def score_fork(item: Tuple[Tuple[str, int], BlockMeta]) -> Tuple[int, int, float]:
            meta = item[1]
            pinned = 1 if meta.pin_count > 0 else 0
            active = 1 if (meta.session_id in self.active_sessions or item[0][0] == "__global_sys__") else 0
            return (pinned, active, meta.last_access_ms)
        return min(store.items(), key=score_fork)[0]

    def _evict_from_l1_if_needed(self, now_ms: float, protect: Set[Tuple[str, int]]) -> int:
        offloaded = 0
        while len(self.l1) > self.l1_capacity:
            candidates = {k: v for k, v in self.l1.items() if k not in protect}
            victim = self._select_victim(candidates if candidates else self.l1, now_ms)
            meta = self.l1.pop(victim)
            if self.l2_capacity > 0:
                self.l2[victim] = meta
                offloaded += 1
                while len(self.l2) > self.l2_capacity:
                    l2_victim = self._select_victim(self.l2, now_ms)
                    self.l2.pop(l2_victim)
        return offloaded

    def access_prefix(self, session_id: str, hash_ids: Tuple[int, ...], now_ms: float) -> LookupResult:
        """Simulate contiguous RadixTree prefix lookup + promotion + insertion."""
        l1_hits = 0
        l2_hits = 0
        misses = 0
        reload_blocks = 0
        prefix_broken = False
        touched: Set[Tuple[str, int]] = set()

        for h in hash_ids:
            k = self._scope_key(session_id, h)
            touched.add(k)
            if not prefix_broken and k in self.l1:
                meta = self.l1[k]
                meta.last_access_ms = now_ms
                meta.access_count += 1
                l1_hits += 1
            elif not prefix_broken and k in self.l2:
                meta = self.l2.pop(k)
                meta.last_access_ms = now_ms
                meta.access_count += 1
                self.l1[k] = meta
                l2_hits += 1
                reload_blocks += 1
            else:
                prefix_broken = True
                misses += 1
                self.l1[k] = BlockMeta(
                    key=k,
                    last_access_ms=now_ms,
                    access_count=1,
                    session_id=session_id,
                )

        offloaded = self._evict_from_l1_if_needed(now_ms, protect=touched)
        return LookupResult(
            total_blocks=len(hash_ids),
            l1_hits=l1_hits,
            l2_hits=l2_hits,
            misses=misses,
            offload_blocks=offloaded,
            reload_blocks=reload_blocks,
        )

from __future__ import annotations

import heapq
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

from .radix_kv import EvictionPolicy, MultiTierRadixKVCache
from .schema import RequestNode, TraceCorpus


@dataclass
class ReplayConfig:
    closed_loop: bool = True
    l1_capacity_blocks: int = 1200
    l2_capacity_blocks: int = 4800
    policy: EvictionPolicy = EvictionPolicy.LRU
    # Calibratable hardware latency parameters (defaults approximate Qwen3-8B on single L4 24GB)
    prefill_ms_per_block: float = 1.85
    l2_reload_ms_per_block: float = 0.22
    decode_ms_per_token: float = 14.5
    kv_bytes_per_block: int = 64 * 131072  # 8 MB per 64-token block (approximate)


@dataclass
class ReplayMetrics:
    policy: str
    mode: str
    total_requests: int
    total_input_blocks: int
    l1_hit_rate: float
    total_hit_rate: float
    mean_ttft_ms: float
    p95_ttft_ms: float
    mean_session_jct_ms: float
    offload_gb: float
    reload_gb: float


class DiscreteEventReplayer:
    """Pure-CPU discrete-event replayer supporting both Open-Loop and Closed-Loop DAG replay."""

    def __init__(self, corpus: TraceCorpus, config: ReplayConfig) -> None:
        self.corpus = corpus
        self.config = config

    def run(self, output_dir: Path | None = None) -> ReplayMetrics:
        cfg = self.config
        cache = MultiTierRadixKVCache(
            l1_capacity_blocks=cfg.l1_capacity_blocks,
            l2_capacity_blocks=cfg.l2_capacity_blocks,
            policy=cfg.policy,
        )

        # Build lookup tables across all sessions
        nodes: Dict[str, RequestNode] = {}
        dependents: Dict[str, List[str]] = {}
        remaining_deps: Dict[str, int] = {}
        session_remaining: Dict[str, int] = {}
        subagent_remaining_for_parent: Dict[str, int] = {}
        parent_hash_map: Dict[str, Tuple[str, Tuple[int, ...]]] = {}

        for sess in self.corpus.sessions:
            session_remaining[sess.session_id] = len(sess.nodes)
            for n in sess.nodes:
                nodes[n.request_id] = n
                remaining_deps[n.request_id] = len(n.depends_on)
                for dep in n.depends_on:
                    dependents.setdefault(dep, []).append(n.request_id)
                if n.fork_parent_id:
                    subagent_remaining_for_parent[n.fork_parent_id] = (
                        subagent_remaining_for_parent.get(n.fork_parent_id, 0) + 1
                    )

        # Event heap: (event_time_ms, tie_breaker, event_type, request_id)
        # event_type: 0 = ARRIVAL, 1 = FINISH
        heap: List[Tuple[float, int, int, str]] = []
        seq = 0

        if cfg.closed_loop:
            for rid, deg in remaining_deps.items():
                if deg == 0:
                    seq += 1
                    heapq.heappush(heap, (nodes[rid].scheduled_arrival_ms, seq, 0, rid))
        else:
            for rid, n in nodes.items():
                seq += 1
                heapq.heappush(heap, (n.scheduled_arrival_ms, seq, 0, rid))

        server_free_ms = 0.0
        session_start: Dict[str, float] = {}
        session_end: Dict[str, float] = {}
        ttfts: List[float] = []
        request_logs: List[dict] = []

        total_blocks = 0
        total_l1_hits = 0
        total_l2_hits = 0
        total_offload = 0
        total_reload = 0

        while heap:
            now_ms, _, ev_type, rid = heapq.heappop(heap)
            node = nodes[rid]

            if ev_type == 0:  # ARRIVAL
                cache.mark_session_active(node.session_id)
                session_start.setdefault(node.session_id, now_ms)
                start_exec = max(now_ms, server_free_ms)
                queue_wait = start_exec - now_ms

                res = cache.access_prefix(node.session_id, node.hash_ids, start_exec)
                total_blocks += res.total_blocks
                total_l1_hits += res.l1_hits
                total_l2_hits += res.l2_hits
                total_offload += res.offload_blocks
                total_reload += res.reload_blocks

                # Pin parent prefix if this node spawns subagent branches
                if rid in subagent_remaining_for_parent:
                    cache.pin_prefix(node.session_id, node.hash_ids)
                    parent_hash_map[rid] = (node.session_id, node.hash_ids)

                prefill_ms = res.misses * cfg.prefill_ms_per_block + res.reload_blocks * cfg.l2_reload_ms_per_block
                decode_ms = node.output_tokens * cfg.decode_ms_per_token
                ttft_ms = queue_wait + prefill_ms
                finish_ms = start_exec + prefill_ms + decode_ms
                server_free_ms = finish_ms

                ttfts.append(ttft_ms)
                request_logs.append(
                    {
                        "request_id": rid,
                        "session_id": node.session_id,
                        "is_subagent": node.is_subagent,
                        "arrival_ms": round(now_ms, 2),
                        "ttft_ms": round(ttft_ms, 2),
                        "finish_ms": round(finish_ms, 2),
                        "l1_hits": res.l1_hits,
                        "l2_hits": res.l2_hits,
                        "misses": res.misses,
                    }
                )
                seq += 1
                heapq.heappush(heap, (finish_ms, seq, 1, rid))

            else:  # FINISH
                session_end[node.session_id] = max(session_end.get(node.session_id, 0.0), now_ms)
                session_remaining[node.session_id] -= 1
                if session_remaining[node.session_id] == 0:
                    cache.mark_session_done(node.session_id)

                if node.fork_parent_id and node.fork_parent_id in subagent_remaining_for_parent:
                    subagent_remaining_for_parent[node.fork_parent_id] -= 1
                    if subagent_remaining_for_parent[node.fork_parent_id] == 0:
                        psid, phashes = parent_hash_map.pop(node.fork_parent_id, (None, None))
                        if psid is not None and phashes is not None:
                            cache.unpin_prefix(psid, phashes)

                if cfg.closed_loop:
                    for child_id in dependents.get(rid, []):
                        remaining_deps[child_id] -= 1
                        if remaining_deps[child_id] == 0:
                            child = nodes[child_id]
                            seq += 1
                            heapq.heappush(heap, (now_ms + child.think_time_ms, seq, 0, child_id))

        ttfts_sorted = sorted(ttfts)
        p95_idx = min(len(ttfts_sorted) - 1, int(0.95 * len(ttfts_sorted)))
        jcts = [session_end[sid] - session_start[sid] for sid in session_start]

        metrics = ReplayMetrics(
            policy=cfg.policy.value,
            mode="closed_loop" if cfg.closed_loop else "open_loop",
            total_requests=len(request_logs),
            total_input_blocks=total_blocks,
            l1_hit_rate=round(total_l1_hits / max(1, total_blocks), 4),
            total_hit_rate=round((total_l1_hits + total_l2_hits) / max(1, total_blocks), 4),
            mean_ttft_ms=round(sum(ttfts) / max(1, len(ttfts)), 2),
            p95_ttft_ms=round(ttfts_sorted[p95_idx], 2) if ttfts_sorted else 0.0,
            mean_session_jct_ms=round(sum(jcts) / max(1, len(jcts)), 2),
            offload_gb=round(total_offload * cfg.kv_bytes_per_block / (1024**3), 3),
            reload_gb=round(total_reload * cfg.kv_bytes_per_block / (1024**3), 3),
        )

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "metrics.json").write_text(json.dumps(asdict(metrics), indent=2), encoding="utf-8")
            with (output_dir / "request.jsonl").open("w", encoding="utf-8") as f:
                for row in request_logs:
                    f.write(json.dumps(row) + "\n")

        return metrics

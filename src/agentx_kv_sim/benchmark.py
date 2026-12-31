from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from .radix_kv import EvictionPolicy
from .replayer import DiscreteEventReplayer, ReplayConfig, ReplayMetrics
from .weka_loader import generate_synthetic_weka_corpus, load_weka_jsonl


def run_benchmark_suite(sessions: int = 24, l1_blocks: int = 900, l2_blocks: int = 3600) -> List[ReplayMetrics]:
    corpus = generate_synthetic_weka_corpus(num_sessions=sessions, seed=42)
    results: List[ReplayMetrics] = []
    for closed_loop in (False, True):
        for pol in (
            EvictionPolicy.LRU,
            EvictionPolicy.LFU,
            EvictionPolicy.SESSION_TTL,
            EvictionPolicy.FORK_AWARE,
        ):
            cfg = ReplayConfig(
                closed_loop=closed_loop,
                l1_capacity_blocks=l1_blocks,
                l2_capacity_blocks=l2_blocks,
                policy=pol,
            )
            results.append(DiscreteEventReplayer(corpus, cfg).run())
    return results


def format_markdown_table(results: List[ReplayMetrics]) -> str:
    lines = [
        "| Mode | Policy | L1 Hit Rate | Total Hit (L1+L2) | Mean TTFT (ms) | P95 TTFT (ms) | Mean JCT (ms) | Offload (GB) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r.mode} | `{r.policy}` | {r.l1_hit_rate*100:.2f}% | {r.total_hit_rate*100:.2f}% | "
            f"{r.mean_ttft_ms:.1f} | {r.p95_ttft_ms:.1f} | {r.mean_session_jct_ms:.1f} | {r.offload_gb:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AgentX Weka KV cache simulation benchmark.")
    parser.add_argument("--sessions", type=int, default=24)
    parser.add_argument("--l1-blocks", type=int, default=900)
    parser.add_argument("--l2-blocks", type=int, default=3600)
    parser.add_argument("--trace-jsonl", type=str, default=None, help="Optional real Weka JSONL trace path.")
    parser.add_argument("--out-dir", type=str, default=None, help="Optional output dir for SGLang-style artifacts.")
    args = parser.parse_args()

    if args.trace_jsonl:
        corpus = load_weka_jsonl(args.trace_jsonl)
        cfg = ReplayConfig(closed_loop=True, l1_capacity_blocks=args.l1_blocks, l2_capacity_blocks=args.l2_blocks, policy=EvictionPolicy.FORK_AWARE)
        res = [DiscreteEventReplayer(corpus, cfg).run(Path(args.out_dir) if args.out_dir else None)]
    else:
        res = run_benchmark_suite(args.sessions, args.l1_blocks, args.l2_blocks)
    print(format_markdown_table(res))


if __name__ == "__main__":
    main()

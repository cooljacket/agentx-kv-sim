# agentx-kv-sim

> **ModelScope AI Hackathon Tour 2027 — Topic 3.2 (Primary Proposal Prototype)**  
> Standardized Agentic DAG Trace Loader, Closed-Loop Replayer & Pure-CPU Multi-Tier KV Cache Simulator for SGLang / AgentX Weka Workloads.

## Why This Exists

Multi-turn Agentic coding traces (such as SemiAnalysis AgentX `cc-traces-weka-062126`) exhibit two properties that break open-loop serving benchmarks and naive LRU caches:
1. **Closed-loop DAG dependencies**: Root agent turns spawn parallel subagents (Fork) and wait for their completion (Join) plus tool-execution think times.
2. **Cross-branch prefix sharing**: Subagents inherit their parent turn's 64-token `hash_id` prefix blocks; naive LRU evicts active parent prefixes during long tool waits.

## Architecture

- `src/agentx_kv_sim/schema.py`: Weka-compatible 64-token block & DAG schema (`SessionDAG`, `RequestNode`, `depends_on`, `fork_parent_id`).
- `src/agentx_kv_sim/weka_loader.py`: JSONL loader for AgentX Weka traces (256k-capped / full) + deterministic synthetic DAG generator.
- `src/agentx_kv_sim/radix_kv.py`: Pure-CPU **L1 (HBM) + L2 (DRAM)** RadixTree prefix KV cache with 4 pluggable eviction policies (`lru`, `lfu`, `session_ttl`, `fork_aware`).
- `src/agentx_kv_sim/replayer.py`: Discrete-event **Open-Loop vs. Closed-Loop DAG Replayer**, emitting SGLang-Simulator-compatible `metrics.json` & `request.jsonl`.

## Quickstart

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m agentx_kv_sim.benchmark
```

## Measured MVP Benchmark (Pure CPU, 24 Synthetic Weka DAG Sessions)

| Mode | Policy | L1 Hit Rate | Total Hit (L1+L2) | Mean TTFT (ms) | P95 TTFT (ms) | Mean JCT (ms) | Offload (GB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| open_loop | `lru` | 69.80% | 91.66% | 828117.8 | 1546202.3 | 1315692.4 | 189.12 |
| open_loop | `lfu` | 63.40% | 90.69% | 828345.2 | 1547865.2 | 1316553.9 | 230.64 |
| open_loop | `session_ttl` | 69.80% | 91.66% | 828117.8 | 1546202.3 | 1315692.4 | 189.12 |
| open_loop | `fork_aware` | 75.35% | 91.66% | 827578.4 | 1545180.7 | 1314780.5 | 153.09 |
| closed_loop | `lru` | 57.36% | 91.66% | 84906.9 | 126583.2 | 1339303.4 | 269.89 |
| closed_loop | `lfu` | 68.00% | 90.66% | 84845.4 | 126518.9 | 1338374.7 | 200.80 |
| closed_loop | `session_ttl` | 57.36% | 91.66% | 84906.9 | 126583.2 | 1339303.4 | 269.89 |
| closed_loop | `fork_aware` | 59.78% | 91.66% | 84896.4 | 126583.2 | 1339116.5 | 254.19 |

## Roadmap (Jan – Mar 2027)

- [x] **MVP**: Standardized Weka DAG schema, closed-loop vs. open-loop replayer, 4-policy L1/L2 RadixKV simulator, unit tests.
- [ ] **Phase 1**: Full ingestion & statistical profiling of official `semianalysisai/cc-traces-weka-062126-256k` corpus.
- [ ] **Phase 2**: Live SGLang (Qwen3-8B on L4 24GB) hardware calibration to report exact TTFT / Prefix Hit Rate error bounds.
- [ ] **Phase 3**: L3 Disk offload modeling & SGLang KV Orchestrator integration PR.

## AI Tooling Disclosure

Built with AI-assisted engineering (Gemini) for rapid prototyping, discrete-event verification, and test authoring, following open-source disclosure etiquette.

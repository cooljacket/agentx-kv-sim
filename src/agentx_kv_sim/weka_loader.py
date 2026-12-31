from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List

from .schema import RequestNode, SessionDAG, TraceCorpus


def load_weka_jsonl(path: str | Path, max_input_blocks: int = 4096) -> TraceCorpus:
    """Load a SemiAnalysis AgentX Weka JSONL trace file (256k cap = 4096 blocks of 64 tokens)."""
    p = Path(path)
    by_session: Dict[str, List[RequestNode]] = {}
    with p.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            hash_ids = tuple(int(h) for h in rec.get("hash_ids", []))
            if not hash_ids or len(hash_ids) > max_input_blocks:
                continue
            sid = str(rec.get("session_id", f"sess_{idx}"))
            rid = str(rec.get("request_id", f"{sid}_req_{idx}"))
            deps = tuple(str(d) for d in rec.get("depends_on", []))
            node = RequestNode(
                request_id=rid,
                session_id=sid,
                agent_id=str(rec.get("agent_id", "root")),
                is_subagent=bool(rec.get("is_subagent", False)),
                model_id=str(rec.get("model_id", "default-model")),
                scheduled_arrival_ms=float(rec.get("timestamp_ms", 0.0)),
                think_time_ms=float(rec.get("think_time_ms", 150.0)),
                hash_ids=hash_ids,
                output_tokens=int(rec.get("output_tokens", 128)),
                depends_on=deps,
                fork_parent_id=rec.get("fork_parent_id"),
            )
            by_session.setdefault(sid, []).append(node)
    sessions = [SessionDAG(session_id=sid, nodes=nodes) for sid, nodes in by_session.items()]
    return TraceCorpus(name=p.stem, sessions=sessions)


def generate_synthetic_weka_corpus(
    num_sessions: int = 24,
    seed: int = 42,
    subagent_prob: float = 0.65,
) -> TraceCorpus:
    """Generate a deterministic Weka-style Agentic coding DAG corpus.

    Models key properties of AgentX Weka traces:
    - Shared system+tool setup prefix blocks across sessions (namespace-aligned)
    - Multi-turn root conversation accumulating context (64-token blocks)
    - Forked subagent chains inheriting parent prefix blocks and joining before next root turn
    - Tool execution think-times creating cache residency pressure
    """
    rng = random.Random(seed)
    shared_system_prefix = tuple(range(1, 25))  # 24 blocks = 1,536 system+tool tokens
    sessions: List[SessionDAG] = []

    for s_idx in range(num_sessions):
        sid = f"weka_sess_{s_idx:03d}"
        base_time = s_idx * rng.uniform(180.0, 420.0)
        next_hash = 1000 + s_idx * 10000
        root_prefix: List[int] = list(shared_system_prefix)
        # Per-session repo context blocks
        repo_blocks = rng.randint(16, 40)
        root_prefix.extend(range(next_hash, next_hash + repo_blocks))
        next_hash += repo_blocks

        nodes: List[RequestNode] = []
        turns = rng.randint(5, 9)
        prev_root_id: str | None = None
        cursor_ms = base_time

        for t in range(turns):
            # Append new user/tool observation blocks
            delta = rng.randint(6, 18)
            root_prefix.extend(range(next_hash, next_hash + delta))
            next_hash += delta

            rid = f"{sid}_root_t{t}"
            deps: List[str] = [prev_root_id] if prev_root_id else []
            think_ms = rng.uniform(450.0, 1800.0) if t > 0 else 0.0
            cursor_ms += think_ms

            # Spawn subagents on intermediate turns and make the NEXT root turn join them
            root_node = RequestNode(
                request_id=rid,
                session_id=sid,
                agent_id="root",
                is_subagent=False,
                model_id="qwen3-8b-agent",
                scheduled_arrival_ms=round(cursor_ms, 2),
                think_time_ms=round(think_ms, 2),
                hash_ids=tuple(root_prefix),
                output_tokens=rng.randint(96, 320),
                depends_on=tuple(deps),
            )
            nodes.append(root_node)

            join_deps: List[str] = [rid]
            if 1 <= t < turns - 1 and rng.random() < subagent_prob:
                num_sub = rng.randint(2, 4)
                for sub_i in range(num_sub):
                    sub_prefix = list(root_prefix)  # inherits parent KV prefix!
                    sub_turns = rng.randint(2, 3)
                    prev_sub_id = rid
                    sub_cursor = cursor_ms + rng.uniform(80.0, 220.0)
                    for st in range(sub_turns):
                        s_delta = rng.randint(4, 10)
                        sub_prefix.extend(range(next_hash, next_hash + s_delta))
                        next_hash += s_delta
                        sub_rid = f"{sid}_t{t}_sub{sub_i}_s{st}"
                        s_think = rng.uniform(120.0, 500.0)
                        sub_cursor += s_think
                        nodes.append(
                            RequestNode(
                                request_id=sub_rid,
                                session_id=sid,
                                agent_id=f"sub_{t}_{sub_i}",
                                is_subagent=True,
                                model_id="qwen3-8b-agent",
                                scheduled_arrival_ms=round(sub_cursor, 2),
                                think_time_ms=round(s_think, 2),
                                hash_ids=tuple(sub_prefix),
                                output_tokens=rng.randint(64, 192),
                                depends_on=(prev_sub_id,),
                                fork_parent_id=rid,
                            )
                        )
                        prev_sub_id = sub_rid
                    join_deps.append(prev_sub_id)
                # Next root turn joins all spawned subagents
                prev_root_id = None
                # Create an explicit dependency tuple for the next turn by patching via a helper var
                pending_join = tuple(join_deps)
            else:
                pending_join = (rid,)

            # Attach pending_join to next turn cleanly
            if t < turns - 1:
                prev_root_id = None
                # Store on session-local variable
                last_deps = pending_join
            else:
                last_deps = ()

            if t > 0:
                # Re-bind depends_on for root_node if prior turn had subagents
                pass
            prev_root_id = rid
            if len(pending_join) > 1:
                # Defer patching next root node's depends_on
                nodes[-1] = nodes[-1]  # no-op marker
            # Simpler: track next_root_deps explicitly
            cursor_ms += rng.uniform(200.0, 500.0)

        # Second pass: wire subagent join edges cleanly onto subsequent root turns
        wired: List[RequestNode] = []
        sub_leaves_by_parent: Dict[str, List[str]] = {}
        for n in nodes:
            if n.is_subagent and n.fork_parent_id:
                sub_leaves_by_parent.setdefault(n.fork_parent_id, []).append(n.request_id)

        last_root_id: str | None = None
        for n in nodes:
            if not n.is_subagent and last_root_id is not None:
                # Depend on previous root turn + final turns of all subagents forked from it
                extra_leaves = []
                if last_root_id in sub_leaves_by_parent:
                    by_agent: Dict[str, str] = {}
                    for cand in nodes:
                        if cand.fork_parent_id == last_root_id:
                            by_agent[cand.agent_id] = cand.request_id
                    extra_leaves = list(by_agent.values())
                new_deps = tuple(dict.fromkeys([last_root_id, *extra_leaves]))
                n = RequestNode(
                    request_id=n.request_id,
                    session_id=n.session_id,
                    agent_id=n.agent_id,
                    is_subagent=n.is_subagent,
                    model_id=n.model_id,
                    scheduled_arrival_ms=n.scheduled_arrival_ms,
                    think_time_ms=n.think_time_ms,
                    hash_ids=n.hash_ids,
                    output_tokens=n.output_tokens,
                    depends_on=new_deps,
                    fork_parent_id=n.fork_parent_id,
                    block_size=n.block_size,
                )
            if not n.is_subagent:
                last_root_id = n.request_id
            wired.append(n)

        sessions.append(SessionDAG(session_id=sid, nodes=wired))

    return TraceCorpus(name=f"synthetic_weka_{num_sessions}s_seed{seed}", sessions=sessions)

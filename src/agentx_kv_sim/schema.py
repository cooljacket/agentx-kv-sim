from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class RequestNode:
    """Single LLM request inside an Agentic session DAG.

    Compatible with SemiAnalysis AgentX Weka trace semantics:
    - 64 tokens per hash block (`hash_ids`)
    - Local hash namespace per session (`hash_id_scope = "local"`)
    - Explicit parent/child DAG dependencies (`depends_on`) for closed-loop replay
    """

    request_id: str
    session_id: str
    agent_id: str
    is_subagent: bool
    model_id: str
    scheduled_arrival_ms: float
    think_time_ms: float
    hash_ids: tuple[int, ...]
    output_tokens: int
    depends_on: tuple[str, ...] = ()
    fork_parent_id: Optional[str] = None
    block_size: int = 64

    @property
    def input_tokens(self) -> int:
        return len(self.hash_ids) * self.block_size


@dataclass
class SessionDAG:
    """A multi-turn agentic session containing a root chain and forked/joined subagents."""

    session_id: str
    nodes: List[RequestNode] = field(default_factory=list)

    def node_map(self) -> Dict[str, RequestNode]:
        return {n.request_id: n for n in self.nodes}

    def active_subagent_parents(self) -> Dict[str, List[str]]:
        """Map each parent request_id to all subagent request_ids forked from it."""
        mapping: Dict[str, List[str]] = {}
        for n in self.nodes:
            if n.fork_parent_id is not None:
                mapping.setdefault(n.fork_parent_id, []).append(n.request_id)
        return mapping


@dataclass
class TraceCorpus:
    name: str
    sessions: List[SessionDAG]

    @property
    def total_requests(self) -> int:
        return sum(len(s.nodes) for s in self.sessions)

    @property
    def total_subagent_requests(self) -> int:
        return sum(1 for s in self.sessions for n in s.nodes if n.is_subagent)

"""A tiny graph runtime: nodes over a shared store, action-labelled edges.

Shape borrowed from PocketFlow (prep/exec/post purity, edges as data) and
ChatDev 2.0 (typed nodes, nestable subgraphs, explicit cycle bounds).
"""

from __future__ import annotations

from typing import Awaitable, Callable, Iterable


class GraphError(RuntimeError):
    pass


class Node:
    """A vertex. `run` reads/writes the shared store and returns an action label."""

    id: str = "node"

    def __init__(self, id: str | None = None):
        if id:
            self.id = id

    async def run(self, shared: dict) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} {self.id}>"


class FuncNode(Node):
    def __init__(self, id: str, fn: Callable[[dict], Awaitable[str]]):
        super().__init__(id)
        self.fn = fn

    async def run(self, shared: dict) -> str:
        return await self.fn(shared)


class SubgraphNode(Node):
    """A node whose body is another flow. Same shared store, same budgets."""

    def __init__(self, id: str, flow: "Flow"):
        super().__init__(id)
        self.flow = flow

    async def run(self, shared: dict) -> str:
        return await self.flow.run(shared)


class HumanNode(Node):
    """Suspends the turn: the caller is responsible for resuming after input."""

    def __init__(self, id: str, prompt: str = ""):
        super().__init__(id)
        self.prompt = prompt

    async def run(self, shared: dict) -> str:
        shared.setdefault("human_requests", []).append(self.prompt)
        return "waiting"


class Flow:
    """Deterministic control flow. Loops are edges with a hard iteration bound."""

    def __init__(self, entry: str):
        self.entry = entry
        self.nodes: dict[str, Node] = {}
        self.edges: dict[tuple[str, str], str] = {}
        self.limits: dict[tuple[str, str], int] = {}

    def add(self, *nodes: Node) -> "Flow":
        for node in nodes:
            if node.id in self.nodes and self.nodes[node.id] is not node:
                raise GraphError(f"duplicate node id {node.id!r}")
            self.nodes[node.id] = node
        return self

    def edge(
        self,
        src: str,
        action: str,
        dst: str,
        max_iterations: int | None = None,
    ) -> "Flow":
        if src not in self.nodes:
            raise GraphError(f"edge from unknown node {src!r}")
        if dst not in self.nodes:
            raise GraphError(f"edge to unknown node {dst!r}")
        key = (src, action)
        self.edges[key] = dst
        if max_iterations is not None:
            self.limits[key] = max_iterations
        return self

    def always(self, src: str, dst: str) -> "Flow":
        return self.edge(src, "*", dst)

    def validate(self) -> list[str]:
        problems = []
        if self.entry not in self.nodes:
            problems.append(f"entry {self.entry!r} is not a node")
        for (src, action), dst in self.edges.items():
            if src not in self.nodes:
                problems.append(f"edge source {src!r} missing")
            if dst not in self.nodes:
                problems.append(f"edge target {dst!r} missing")
            if (src, action) in self.limits and self.limits[(src, action)] < 0:
                problems.append(f"negative iteration bound on {src}->{action}")
        return problems

    async def run(self, shared: dict, max_steps: int = 128) -> str:
        problems = self.validate()
        if problems:
            raise GraphError("; ".join(problems))

        trail: list[str] = shared.setdefault("_trail", [])
        visits: dict[tuple[str, str], int] = {}
        current = self.entry
        action = ""

        for _ in range(max_steps):
            node = self.nodes.get(current)
            if node is None:
                raise GraphError(f"no node {current!r}")
            trail.append(current)
            action = await node.run(shared)

            key = (current, action)
            visits[key] = visits.get(key, 0) + 1
            limit = self.limits.get(key)
            if limit is not None and visits[key] > limit:
                return "loop_limit"

            nxt = self.edges.get(key) or self.edges.get((current, "*"))
            if nxt is None:
                return action
            current = nxt

        return "max_steps"


def chain(*nodes: Node, actions: Iterable[str] | None = None) -> Flow:
    """Linear convenience: node_i --ok--> node_{i+1}."""
    if not nodes:
        raise GraphError("chain needs at least one node")
    flow = Flow(nodes[0].id).add(*nodes)
    labels = list(actions or [])
    for index, (src, dst) in enumerate(zip(nodes, nodes[1:])):
        label = labels[index] if index < len(labels) else "ok"
        flow.edge(src.id, label, dst.id)
    return flow

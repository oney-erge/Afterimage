"""Draft tree used by every planner.

The committed context is the implicit root and is not a node. Node depth
starts at 1 for the root's children. ``parent == -1`` marks a child of the
root. Nodes are append-only and a parent always precedes its children, so
node order is a valid topological order for tree attention.
"""
from __future__ import annotations

import dataclasses
import math

from afterimage.runtime.spec_tree import SpecNode, SpecTree

ROOT = -1


@dataclasses.dataclass
class DraftTree:
    tokens: list[int] = dataclasses.field(default_factory=list)
    parents: list[int] = dataclasses.field(default_factory=list)
    depths: list[int] = dataclasses.field(default_factory=list)
    # Proposal probability of the node's token given its parent path, and the
    # product of those along the path (the draft's own path probability).
    probs: list[float] = dataclasses.field(default_factory=list)
    path_probs: list[float] = dataclasses.field(default_factory=list)
    # Free-form per-node labels ("primary", "scout", "probe", ...).
    sources: list[str] = dataclasses.field(default_factory=list)
    _children: dict[int, dict[int, int]] = dataclasses.field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.tokens)

    def add(self, parent: int, token: int, prob: float = 1.0,
            source: str = "primary") -> int:
        """Add ``token`` under ``parent``; returns the existing node if present."""
        siblings = self._children.setdefault(parent, {})
        if token in siblings:
            return siblings[token]
        if parent != ROOT and not 0 <= parent < len(self.tokens):
            raise ValueError("unknown parent %d" % parent)
        idx = len(self.tokens)
        depth = 1 if parent == ROOT else self.depths[parent] + 1
        parent_path = 1.0 if parent == ROOT else self.path_probs[parent]
        self.tokens.append(int(token))
        self.parents.append(int(parent))
        self.depths.append(depth)
        self.probs.append(float(prob))
        self.path_probs.append(parent_path * float(prob))
        self.sources.append(source)
        siblings[token] = idx
        return idx

    def add_path(self, path: tuple[int, ...] | list[int], probs=None,
                 source: str = "primary") -> int:
        """Add every prefix of ``path``; returns the node of its last token."""
        node = ROOT
        for i, token in enumerate(path):
            node = self.add(node, token, 1.0 if probs is None else probs[i], source)
        return node

    def child(self, parent: int, token: int) -> int | None:
        return self._children.get(parent, {}).get(token)

    def children(self, parent: int) -> list[int]:
        return list(self._children.get(parent, {}).values())

    def path(self, node: int) -> tuple[int, ...]:
        out = []
        while node != ROOT:
            out.append(self.tokens[node])
            node = self.parents[node]
        return tuple(reversed(out))

    def node_for_path(self, path) -> int | None:
        node = ROOT
        for token in path:
            node = self.child(node, token)
            if node is None:
                return None
        return node

    @property
    def max_depth(self) -> int:
        return max(self.depths, default=0)

    def width_at(self, depth: int) -> int:
        return sum(1 for d in self.depths if d == depth)

    def accepted_length(self, target: list[int] | tuple[int, ...]) -> int:
        """Length of the longest root path equal to a prefix of ``target``."""
        node = ROOT
        n = 0
        for token in target:
            node = self.child(node, token)
            if node is None:
                break
            n += 1
        return n

    def ancestors_or_self(self, node: int) -> list[int]:
        out = []
        while node != ROOT:
            out.append(node)
            node = self.parents[node]
        return out

    def expected_tokens(self) -> float:
        """1 + sum of path probabilities: expected tokens per pass if the draft's
        own probabilities were the target's (the OPT-Tree/SpecExec objective)."""
        return 1.0 + math.fsum(self.path_probs)

    def to_spec_tree(self) -> SpecTree:
        """Convert to the repo's validated structural type (depth starts at 0)."""
        nodes = [
            SpecNode(node_id=i, parent_id=None if p == ROOT else p, token_id=t,
                     depth=d - 1, source=s, source_prob=q)
            for i, (t, p, d, s, q) in enumerate(
                zip(self.tokens, self.parents, self.depths, self.sources, self.probs))
        ]
        return SpecTree(nodes=nodes)

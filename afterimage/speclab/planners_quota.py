"""Confidence-conditioned allocation of a fixed number of draft paths."""
from __future__ import annotations

from bisect import bisect_left

import numpy as np

from .planners import Calibration, PlanContext, Planner
from .tree import ROOT, DraftTree


class QuotaTree(Planner):
    """Divide a path quota among children once, without borrowing from siblings.

    At most width paths can survive at any depth. Allocation depends only on the
    parent, so reference-path ranks suffice to replay accepted lengths. Generating
    all siblings and measuring their time still requires an actual draft model.
    """

    family = "quota"

    def __init__(self, depth: int = 48, width: int = 10, mode: str = "confidence"):
        if depth < 1 or width < 1:
            raise ValueError("quota depth and width must be positive")
        if mode not in ("confidence", "pooled", "threshold", "single"):
            raise ValueError("quota mode must be confidence, pooled, threshold or single")
        super().__init__(depth=depth, width=width, mode=mode)
        self.depth = depth
        self.width = width
        self.mode = mode
        self.edges = (0.50, 0.70, 0.85, 0.95, 0.99) if mode == "confidence" else ()
        self.allocations = None

    @property
    def budget(self) -> int:
        return self.depth * self.width

    def fit(self, calib: Calibration):
        if self.mode in ("threshold", "single"):
            return
        if not calib.ranks or len(calib.ranks) != len(calib.top1_probs) or calib.topk < 1:
            raise ValueError("quota needs matching calibration ranks and probabilities")
        ranks = min(6, calib.topk, self.width)
        counts = np.zeros((len(self.edges) + 1, ranks))
        samples = np.zeros(len(counts))
        for rank, prob in zip(calib.ranks, calib.top1_probs, strict=True):
            group = bisect_left(self.edges, prob)
            samples[group] += 1
            # A rank outside the retained set contributes to the miss probability.
            if rank is not None and 1 <= rank <= ranks:
                counts[group, rank - 1] += 1
        prior = counts.sum(axis=0) / samples.sum()
        probabilities = (counts + 8 * prior) / (samples[:, None] + 8)
        weights = samples / samples.sum()

        policy = np.zeros((self.depth + 1, len(counts), self.width + 1, ranks), dtype=int)
        value = np.zeros(self.width + 1)
        for remaining in range(1, self.depth + 1):
            # One slot opens a child (one accepted token plus its continuation).
            # Later slots improve only its continuation. The gains are nonincreasing
            # by induction: each row merges sorted gains, then we average the rows.
            gains = np.diff(value)
            gains[0] += 1.0
            updated = np.zeros_like(value)
            for group, prob in enumerate(probabilities):
                slots = np.zeros(ranks, dtype=int)
                expected = 0.0
                for quota in range(1, self.width + 1):
                    marginal = prob * gains[slots]
                    best = int(marginal.argmax())
                    expected += marginal[best]
                    slots[best] += 1
                    policy[remaining, group, quota] = slots
                    updated[quota] += weights[group] * expected
            value = updated
        self.allocations = policy

    def split(self, remaining: int, quota: int, confidence: float) -> np.ndarray:
        if self.mode in ("threshold", "single"):
            # Either halve the quota or give the runner-up a single greedy path.
            second = 0
            if confidence <= 0.70 and quota > 1:
                second = 1 if self.mode == "single" else quota // 2
            return np.array([quota - second, second])
        if self.allocations is None:
            raise RuntimeError("fit quota on separate calibration prompts before use")
        return self.allocations[remaining, bisect_left(self.edges, confidence), quota]

    def accepted_from_ranks(self, positions: list[tuple[int | None, float]], start: int) -> int:
        """Replay one reference path with recorded (target rank, top-1 probability)."""
        quota = self.width
        for offset, (rank, prob) in enumerate(positions[start:start + self.depth]):
            slots = self.split(self.depth - offset, quota, prob)
            if rank is None or rank < 1 or rank > len(slots) or not slots[rank - 1]:
                return offset
            quota = int(slots[rank - 1])
        return min(self.depth, len(positions) - start)

    def plan(self, ctx: PlanContext) -> DraftTree:
        tree = DraftTree()
        frontier = [(ROOT, (), self.width)]
        for remaining in range(self.depth, 0, -1):
            rows = ctx.expand([path for _, path, _ in frontier])
            children = []
            for (parent, path, quota), row in zip(frontier, rows, strict=True):
                if not len(row.tokens):
                    continue
                allocation = self.split(remaining, quota, float(row.probs[0]))
                for index, slots in enumerate(allocation[:len(row.tokens)]):
                    if slots:
                        token = int(row.tokens[index])
                        node = tree.add(parent, token, float(row.probs[index]))
                        children.append((node, path + (token,), int(slots)))
            if not children:
                break
            frontier = children
        return tree

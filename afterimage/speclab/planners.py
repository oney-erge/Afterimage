"""Planners decide which draft tree one target pass verifies.

Every planner gets a :class:`PlanContext` (oracle access plus cost accounting)
and returns a :class:`DraftTree`. Planners never see the reference text; the
only feedback they get is the history of earlier passes, as a live system
would.

Baselines implemented here follow the published methods' tree-building rules
on top of a generic autoregressive draft model:

* ``ar``          no draft (autoregressive decoding)
* ``chain``       fixed chain of k draft tokens (Leviathan et al. 2023)
* ``chain-conf``  chain that stops when draft confidence drops (AdaEDL /
                  max-confidence family)
* ``kary``        static per-depth top-b tree (SpecInfer / Medusa-style)
* ``sequoia``     static tree from the Sequoia optimisation over a positional
                  acceptance vector fitted on calibration prompts; ``sequoia-hw``
                  also picks size and depth from a cost profile
* ``opt-tree``    OPT-Tree: per layer keep the n candidates with the highest
                  cumulative draft probability; stop when the expected gain is small
* ``specexec``    SpecExec: best-first by cumulative draft probability up to K
                  nodes, B expansions per draft call
* ``quota``       divide a fixed path budget among children using calibrated
                  rank probabilities conditional on draft confidence
* ``cost-aware``  best-first that keeps the tree size with the best expected
                  tokens per second under a cost profile (CAST / Sequoia-hw idea)
"""
from __future__ import annotations

import dataclasses
import heapq
import math
import time

import numpy as np

from .cost import CostProfile
from .models import TopK
from .tree import ROOT, DraftTree

Path = tuple[int, ...]


class PlanContext:
    """Oracle access for one pass, recording what the draft work would cost.

    ``oracle`` is one oracle or a dict ``{source name: oracle}``; the first
    source is the primary drafter used by single-source planners. Each source's
    root call is charged once per pass with the tokens it must catch up on.
    """

    def __init__(self, oracle, pos: int, history: list, catchup: int = 1,
                 case_id: str = ""):
        self.oracles = dict(oracle) if isinstance(oracle, dict) else {"primary": oracle}
        self.primary = next(iter(self.oracles))
        self.oracle = self.oracles[self.primary]
        self.pos = pos
        self.history = history
        self.case_id = case_id
        self.catchup = max(1, catchup)
        self.draft_calls: list[int] = []
        self.draft_sources: list[str] = []
        self.oracle_seconds = 0.0
        self.notes: dict = {}
        self._root_charged: set[str] = set()
        # "full": after the pass the planner sees the target's choice at every tree
        # node (a real tree pass computes them all); "path": only along the
        # reference path (replay without a resident target)
        self.feedback_mode = "path"

    @property
    def sources(self) -> list[str]:
        return list(self.oracles)

    def expand(self, paths: list[Path], source: str | None = None) -> list[TopK]:
        """One draft call of ``source``: next-token candidates after each path."""
        src = source or self.primary
        paths = [tuple(p) for p in paths]
        m = sum(1 for p in paths if p)
        if any(not p for p in paths) and src not in self._root_charged:
            m += self.catchup
            self._root_charged.add(src)
        if m:
            self.draft_calls.append(m)
            self.draft_sources.append(src)
        t0 = time.perf_counter()
        rows = self.oracles[src].expand(self.pos, paths)
        self.oracle_seconds += time.perf_counter() - t0
        return rows

    def root(self, source: str | None = None) -> TopK:
        return self.expand([()], source)[0]

    def committed(self, start: int, end: int) -> list[int]:
        """Tokens already committed (observable output), e.g. to learn from."""
        return self.oracle.ref[start:end]

    def source_root(self, source: str, pos: int) -> TopK:
        """A source's distribution at an already-committed position. Free: every
        drafter processes committed tokens during catch-up anyway."""
        return self.oracles[source].root(pos)


@dataclasses.dataclass
class Calibration:
    """Statistics from calibration prompts only (never the evaluation split)."""
    ranks: list[int | None]  # 1-based rank of the target token in the draft top-k
    top1_probs: list[float]
    topk: int

    def positional_acceptance(self) -> np.ndarray:
        """p_r = P(target token is the draft's r-th candidate), r = 1..topk."""
        counts = np.zeros(self.topk)
        for r in self.ranks:
            if r is not None and r <= self.topk:
                counts[r - 1] += 1
        return counts / max(1, len(self.ranks))


class Planner:
    family = "base"

    def __init__(self, **params):
        self.params = params

    @property
    def name(self) -> str:
        if not self.params:
            return self.family
        inner = ",".join("%s=%s" % (k, v) for k, v in self.params.items())
        return "%s:%s" % (self.family, inner)

    @property
    def budget(self) -> int | None:
        """Nominal node budget, used to group methods in budget sweeps."""
        return None

    # True: the planner learns from the target's choices at off-path tree nodes,
    # so replay computes them when a resident target is available
    uses_feedback = False

    def fit(self, calib: Calibration) -> None:
        pass

    def reset(self, case_id: str) -> None:
        """Called before the first pass of every prompt."""

    def observe(self, ctx: PlanContext, feedback) -> None:
        """Called after every pass with what verification revealed (replay.Feedback)."""

    def plan(self, ctx: PlanContext) -> DraftTree:
        raise NotImplementedError


class Autoregressive(Planner):
    family = "ar"

    @property
    def budget(self):
        return 0

    def plan(self, ctx):
        return DraftTree()


class Chain(Planner):
    family = "chain"

    def __init__(self, k: int = 8):
        super().__init__(k=k)
        self.k = k

    @property
    def budget(self):
        return self.k

    def plan(self, ctx):
        tree, node, path = DraftTree(), ROOT, ()
        for _ in range(self.k):
            row = ctx.expand([path])[0]
            token = int(row.tokens[0])
            node = tree.add(node, token, float(row.probs[0]))
            path = path + (token,)
        return tree


class ChainConfidence(Planner):
    """Chain that stops before a token whose draft probability is below ``t``."""
    family = "chain-conf"

    def __init__(self, t: float = 0.4, kmax: int = 16):
        super().__init__(t=t, kmax=kmax)
        self.t, self.kmax = t, kmax

    @property
    def budget(self):
        return self.kmax

    def plan(self, ctx):
        tree, node, path = DraftTree(), ROOT, ()
        for i in range(self.kmax):
            row = ctx.expand([path])[0]
            q = float(row.probs[0])
            if i > 0 and q < self.t:
                break
            token = int(row.tokens[0])
            node = tree.add(node, token, q)
            path = path + (token,)
        return tree


class KAry(Planner):
    """Static tree: every node at depth d gets the draft's top ``w[d]`` children."""
    family = "kary"

    def __init__(self, w: str = "4-2-2-1-1-1-1-1", nmax: int = 1024):
        super().__init__(w=w)
        self.widths = [int(x) for x in str(w).split("-")]
        self.nmax = nmax

    @property
    def budget(self):
        total, level = 0, 1
        for w in self.widths:
            level *= w
            total += level
        return total

    def plan(self, ctx):
        tree = DraftTree()
        frontier: list[tuple[int, Path]] = [(ROOT, ())]
        for w in self.widths:
            rows = ctx.expand([p for _, p in frontier])
            nxt = []
            for (node, path), row in zip(frontier, rows):
                for j in range(min(w, len(row.tokens))):
                    if len(tree) >= self.nmax:
                        return tree
                    tok = int(row.tokens[j])
                    nxt.append((tree.add(node, tok, float(row.probs[j])), path + (tok,)))
            frontier = nxt
            if not frontier:
                break
        return tree


def sequoia_shape(p: np.ndarray, n: int, d: int) -> tuple[list[tuple[int, ...]], float]:
    """The n rank-paths with the largest acceptance f = prod p_r, depth <= d.

    Under the positional acceptance assumption f decreases along every path, so
    the top-n set is closed under ancestors and best-first selection gives the
    maximum of sum f for a tree of n nodes (Sequoia's objective). Returns the
    rank-paths (1-based ranks) in selection order and G = 1 + sum f.
    """
    heap = [(-float(p[r]), (r + 1,)) for r in range(len(p)) if p[r] > 0]
    heapq.heapify(heap)
    shape, total = [], 0.0
    while heap and len(shape) < n:
        neg_f, rp = heapq.heappop(heap)
        f = -neg_f
        shape.append(rp)
        total += f
        if len(rp) < d:
            for r in range(len(p)):
                if p[r] > 0:
                    heapq.heappush(heap, (-(f * float(p[r])), rp + (r + 1,)))
    return shape, 1.0 + total


class Sequoia(Planner):
    """Static Sequoia tree; with ``profile`` it also chooses n and d (Sequoia-hw)."""
    family = "sequoia"

    def __init__(self, n: int = 64, d: int = 8, profile: CostProfile | None = None,
                 n_grid=(4, 8, 16, 32, 64, 128, 256, 512), d_max: int = 24):
        params = {"n": n, "d": d} if profile is None else {"hw": profile.name}
        super().__init__(**params)
        self.n, self.d, self.profile = n, d, profile
        self.n_grid, self.d_max = n_grid, d_max
        self.shape: list[tuple[int, ...]] = []
        self.expected = 1.0

    @property
    def family_name(self):
        return "sequoia-hw" if self.profile else "sequoia"

    @property
    def name(self):
        if self.profile is None:
            return "sequoia:n=%d,d=%d" % (self.n, self.d)
        return "sequoia-hw@%s" % self.profile.name

    @property
    def budget(self):
        return self.n

    def fit(self, calib):
        p = calib.positional_acceptance()
        if self.profile is not None:
            best = None
            for n in self.n_grid:
                for d in range(1, self.d_max + 1):
                    _, g = sequoia_shape(p, n, d)
                    t = self.profile.target_pass(n + 1) + d * self.profile.draft_call(
                        max(1, n // d))
                    if best is None or g / t > best[0]:
                        best = (g / t, n, d)
            _, self.n, self.d = best
        self.shape, self.expected = sequoia_shape(p, self.n, self.d)

    def plan(self, ctx):
        if not self.shape:
            raise RuntimeError("sequoia planner used before fit()")
        tree = DraftTree()
        by_depth: dict[int, list[tuple[int, ...]]] = {}
        for rp in self.shape:
            by_depth.setdefault(len(rp), []).append(rp)
        node_of: dict[tuple[int, ...], tuple[int, Path]] = {(): (ROOT, ())}
        for depth in sorted(by_depth):
            parents = list(dict.fromkeys(rp[:-1] for rp in by_depth[depth]))
            parents = [rp for rp in parents if rp in node_of]
            rows = dict(zip(parents, ctx.expand([node_of[rp][1] for rp in parents])))
            for rp in by_depth[depth]:
                if rp[:-1] not in rows:
                    continue
                row = rows[rp[:-1]]
                r = rp[-1] - 1
                if r >= len(row.tokens):
                    continue
                pnode, ppath = node_of[rp[:-1]]
                tok = int(row.tokens[r])
                node_of[rp] = (tree.add(pnode, tok, float(row.probs[r])), ppath + (tok,))
        return tree


@dataclasses.dataclass(order=True)
class _Cand:
    neg_path_prob: float
    path: Path = dataclasses.field(compare=False)
    prob: float = dataclasses.field(compare=False)


def _materialise(cands: list[_Cand]) -> DraftTree:
    """Build a tree from candidates sorted best-first (parents before children)."""
    tree = DraftTree()
    for c in sorted(cands, key=lambda c: (len(c.path), c.neg_path_prob)):
        parent = tree.node_for_path(c.path[:-1]) if len(c.path) > 1 else ROOT
        if parent is None:
            continue
        tree.add(parent, c.path[-1], c.prob)
    return tree


def _children(path: Path, path_prob: float, row: TopK, limit: int) -> list[_Cand]:
    out = []
    for j in range(min(limit, len(row.tokens))):
        q = float(row.probs[j])
        out.append(_Cand(-(path_prob * q), path + (int(row.tokens[j]),), q))
    return out


class OptTree(Planner):
    """OPT-Tree: grow layer by layer, keep the top-n nodes by cumulative draft
    probability, stop when the expected acceptance gain is below ``delta``."""
    family = "opt-tree"

    def __init__(self, n: int = 64, delta: float = 0.01, dmax: int = 24):
        super().__init__(**({"n": n} if delta == 0.01 else {"n": n, "delta": delta}))
        self.n, self.delta, self.dmax = n, delta, dmax

    @property
    def budget(self):
        return self.n

    def plan(self, ctx):
        pool: list[_Cand] = []
        frontier: list[tuple[Path, float]] = [((), 1.0)]
        selected: list[_Cand] = []
        prev = 0.0
        for depth in range(1, self.dmax + 1):
            rows = ctx.expand([p for p, _ in frontier])
            for (path, pp), row in zip(frontier, rows):
                pool.extend(_children(path, pp, row, self.n))
            selected = heapq.nsmallest(self.n, pool)
            expected = sum(-c.neg_path_prob for c in selected)
            frontier = [(c.path, -c.neg_path_prob) for c in selected if len(c.path) == depth]
            if not frontier or expected - prev < self.delta:
                break
            prev = expected
        return _materialise(selected)


class SpecExec(Planner):
    """SpecExec: best-first by cumulative draft probability; each draft call
    expands the B best unexpanded nodes among the current top-K."""
    family = "specexec"

    def __init__(self, k: int = 128, b: int = 16, dmax: int = 32, calls: int = 0):
        if dmax < 1:
            raise ValueError("specexec dmax must be positive")
        params = {"k": k, "b": b}
        if dmax != 32:
            params["dmax"] = dmax
        if calls:
            params["calls"] = calls
        super().__init__(**params)
        self.k, self.b, self.dmax, self.calls = k, b, dmax, calls

    @property
    def budget(self):
        return self.k

    def plan(self, ctx):
        cands = _children((), 1.0, ctx.root(), self.k)
        expanded: set[Path] = set()
        while not (self.calls and len(ctx.draft_calls) >= self.calls):
            top = heapq.nsmallest(self.k, cands)
            todo = [c for c in top if c.path not in expanded and len(c.path) < self.dmax]
            todo = todo[: self.b]
            if not todo:
                break
            rows = ctx.expand([c.path for c in todo])
            # a candidate outside the current top-k never returns to it (candidates are
            # only added, children never outrank their parent): keep the top-k only.
            # Same trees, ties included (nsmallest keeps insertion order).
            cands = top
            for c, row in zip(todo, rows):
                expanded.add(c.path)
                cands.extend(_children(c.path, -c.neg_path_prob, row, self.k))
        return _materialise(heapq.nsmallest(self.k, cands))


class Funnel(SpecExec):
    """Funnel verification (M28): draft a SpecExec tree of ``k`` nodes, and during the
    target pass keep only the ``keep`` nodes the target itself ranks best at decoder
    layer ``layer`` (a fraction of the depth; logit lens), so the remaining layers
    process fewer tokens. Only nodes that pass through every layer are verified, so
    the output is unchanged. Needs the target: runs in emulation (replay.py,
    ``emulate_funnel_case``) and is skipped by replay."""
    family = "funnel"
    needs_target = True

    def __init__(self, k: int = 256, b: int = 32, keep: int = 64, layer: float = 0.5):
        super().__init__(k=k, b=b)
        self.params = {"k": k, "keep": keep, "layer": layer}
        if not 0 < layer < 1 or not 0 < keep <= k:
            raise ValueError("funnel needs 0 < layer < 1 and 0 < keep <= k")
        self.funnel = (keep, layer)


class CostAware(Planner):
    """Best-first growth; after each draft call keep the tree size n* that
    maximises expected tokens / (T(n*+1) + draft time so far). Stop when an
    extra call no longer improves that ratio."""
    family = "cost-aware"

    def __init__(self, profile: CostProfile, b: int = 16, kmax: int = 1024,
                 dmax: int = 32):
        super().__init__(b=b)
        self.profile, self.b, self.kmax, self.dmax = profile, b, kmax, dmax

    @property
    def name(self):
        return "cost-aware:b=%d@%s" % (self.b, self.profile.name)

    @property
    def budget(self):
        return self.kmax

    def _best(self, cands: list[_Cand], draft_seconds: float) -> tuple[float, int]:
        probs = sorted((-c.neg_path_prob for c in cands), reverse=True)[: self.kmax]
        best, best_n, acc = 1.0 / (self.profile.target_pass(1) + draft_seconds), 0, 1.0
        for n, q in enumerate(probs, start=1):
            acc += q
            ratio = acc / (self.profile.target_pass(n + 1) + draft_seconds)
            if ratio > best:
                best, best_n = ratio, n
        return best, best_n

    def plan(self, ctx):
        cands = _children((), 1.0, ctx.root(), self.kmax)
        draft_s = sum(self.profile.draft_call(m) for m in ctx.draft_calls)
        best, n_star = self._best(cands, draft_s)
        expanded: set[Path] = set()
        while True:
            top = heapq.nsmallest(max(n_star, self.b), cands)
            todo = [c for c in top if c.path not in expanded and len(c.path) < self.dmax]
            todo = todo[: self.b]
            if not todo:
                break
            rows = ctx.expand([c.path for c in todo])
            for c, row in zip(todo, rows):
                expanded.add(c.path)
                cands.extend(_children(c.path, -c.neg_path_prob, row, self.kmax))
            cands = heapq.nsmallest(self.kmax, cands)   # only the top kmax can matter
            draft_s = sum(self.profile.draft_call(m) for m in ctx.draft_calls)
            ratio, n = self._best(cands, draft_s)
            if ratio <= best * (1 + 1e-9):
                break
            best, n_star = ratio, n
        ctx.notes["n_star"] = n_star
        return _materialise(heapq.nsmallest(n_star, cands)) if n_star else DraftTree()


def _best_first(ctx: PlanContext, k: int, b: int, dmax: int, source: str | None = None,
                rows_fn=None, score_fn=None, kids_fn=None) -> list[_Cand]:
    """SpecExec-style growth: repeatedly expand the ``b`` best unexpanded nodes among
    the current top-``k``. ``rows_fn(paths) -> rows`` overrides where children
    come from (default: one source); ``score_fn(parent_score, row, j, path)``
    overrides the child priority (default: parent path probability x q);
    ``kids_fn(path, parent_score, row) -> [_Cand]`` replaces child generation."""
    rows_fn = rows_fn or (lambda paths: ctx.expand(paths, source))
    root = rows_fn([()])[0]

    def default_kids(path, parent_score, row):
        out = []
        for j in range(min(k, len(row.tokens))):
            score = (parent_score * float(row.probs[j]) if score_fn is None
                     else score_fn(parent_score, row, j, path))
            out.append(_Cand(-score, path + (int(row.tokens[j]),), float(row.probs[j])))
        return out

    kids = kids_fn or default_kids
    cands = kids((), 1.0, root)
    expanded: set[Path] = set()
    while True:
        top = heapq.nsmallest(k, cands)
        todo = [c for c in top if c.path not in expanded and len(c.path) < dmax][:b]
        if not todo:
            break
        rows = rows_fn([c.path for c in todo])
        cands = top                 # the top-k only (see SpecExec.plan)
        for c, row in zip(todo, rows):
            expanded.add(c.path)
            cands.extend(kids(c.path, -c.neg_path_prob, row))
    return heapq.nsmallest(k, cands)


class Union(Planner):
    """Equal-budget union of every source's own best-first tree (multi-drafter
    baseline, SpecInfer-style merge): k // S nodes per source, prefixes shared."""
    family = "union"

    def __init__(self, k: int = 64, b: int = 8, dmax: int = 32):
        super().__init__(k=k, **({"b": b} if b != 8 else {}))
        self.k, self.b, self.dmax = k, b, dmax

    @property
    def budget(self):
        return self.k

    def plan(self, ctx):
        tree = DraftTree()
        per = max(1, self.k // len(ctx.sources))
        for src in ctx.sources:
            for c in sorted(_best_first(ctx, per, self.b, self.dmax, source=src),
                            key=lambda c: len(c.path)):
                parent = tree.node_for_path(c.path[:-1]) if len(c.path) > 1 else ROOT
                if parent is not None:
                    tree.add(parent, c.path[-1], c.prob, source=src)
        return tree


def _mix_rows(rows_by_source: dict[str, TopK], weights: dict[str, float], k: int) -> TopK:
    """Linear pool sum_s w_s p_s(t) over the union of the sources' candidates."""
    acc: dict[int, float] = {}
    for src, row in rows_by_source.items():
        w = weights[src]
        for t, q in zip(row.tokens.tolist(), row.probs.tolist()):
            acc[t] = acc.get(t, 0.0) + w * q
    items = sorted(acc.items(), key=lambda kv: -kv[1])[:k]
    return TopK(tokens=np.array([t for t, _ in items], dtype=np.int64),
                probs=np.array([q for _, q in items], dtype=np.float64))


class Mix(Planner):
    """Online Bayesian mixture of drafters with fixed share (new method, M19).

    Weather-forecast ensembles (Bayesian model averaging) and compression
    context mixing both combine several predictors with weights learned from
    how well each predicted what actually happened. Here every committed token
    is such an observation: each source's weight is multiplied by the
    probability it gave that token, then a fixed share alpha is spread back
    to all sources (Herbster & Warmuth's fixed-share), so the mixture can
    switch quickly when the text moves into a region another drafter handles
    better. The tree is grown best-first on the mixed distribution.
    """
    family = "mix"

    def __init__(self, k: int = 64, b: int = 8, alpha: float = 0.05, dmax: int = 32,
                 eps: float = 1e-4):
        super().__init__(**{"k": k, **({"b": b} if b != 8 else {}),
                            **({} if alpha == 0.05 else {"alpha": alpha})})
        self.k, self.b, self.alpha, self.dmax, self.eps = k, b, alpha, dmax, eps
        self._state: dict[str, tuple[dict[str, float], int]] = {}

    @property
    def budget(self):
        return self.k

    def _weights(self, ctx) -> dict[str, float]:
        srcs = ctx.sources
        logw, last = self._state.get(ctx.case_id, ({s: 0.0 for s in srcs}, 0))
        if ctx.pos == 0:
            logw, last = {s: 0.0 for s in srcs}, 0
        for j in range(last, ctx.pos):
            y = ctx.committed(j, j + 1)[0]
            for src in srcs:
                row = ctx.source_root(src, j)
                hit = np.nonzero(row.tokens == y)[0]
                q = float(row.probs[hit[0]]) if hit.size else 0.0
                logw[src] += math.log(max(q, self.eps))
            m = max(logw.values())
            w = {s: math.exp(v - m) for s, v in logw.items()}
            z = sum(w.values())
            logw = {s: math.log((1 - self.alpha) * w[s] / z + self.alpha / len(srcs))
                    for s in srcs}
        self._state[ctx.case_id] = (logw, ctx.pos)
        m = max(logw.values())
        w = {s: math.exp(v - m) for s, v in logw.items()}
        z = sum(w.values())
        return {s: w[s] / z for s in srcs}

    def plan(self, ctx):
        weights = self._weights(ctx)
        ctx.notes["weights"] = {s: round(w, 4) for s, w in weights.items()}

        def rows_fn(paths):
            per_src = {src: ctx.expand(paths, src) for src in ctx.sources}
            return [_mix_rows({s: per_src[s][i] for s in ctx.sources}, weights, self.k)
                    for i in range(len(paths))]

        return _materialise(_best_first(ctx, self.k, self.b, self.dmax, rows_fn=rows_fn))


def _row_stats(row: TopK) -> tuple[float, float]:
    if not len(row.tokens):
        return 0.0, 0.0
    p = row.probs / max(row.probs.sum(), 1e-12)
    return float(row.probs[0]), float(-(p * np.log(np.maximum(p, 1e-12))).sum())


def node_features(rows_by_source: dict[str, TopK], sources: list[str], token: int,
                  depth: int, parent_score: float) -> list[float]:
    """Features of one candidate token given every source's distribution at its parent."""
    feats, ps, top1s = [], [], []
    for src in sources:
        row = rows_by_source.get(src)
        if row is None or not len(row.tokens):
            feats += [0.0, 0.0, 0.0, 0.0]
            ps.append(0.0)
            continue
        hit = np.nonzero(row.tokens == token)[0]
        q = float(row.probs[hit[0]]) if hit.size else 0.0
        top1, ent = _row_stats(row)
        feats += [q, 1.0 / (hit[0] + 1) if hit.size else 0.0, top1, ent]
        ps.append(q)
        top1s.append(int(row.tokens[0]))
    agree = sum(1 for q in ps if q > 0) / len(sources)
    all_top1 = float(bool(top1s) and all(t == token for t in top1s))
    feats += [float(depth), math.log(max(parent_score, 1e-12)), agree, max(ps),
              sum(ps) / len(ps), all_top1]
    return feats


class Ranker(Planner):
    """Learned discriminator over candidates (M20 when given several sources).

    Two-stage idea from search and recommender systems: cheap generators
    propose candidates, a learned ranker decides which ones are worth the
    expensive check. The ranker predicts P(target accepts this node | parent
    accepted) from every source's view of it (probabilities, ranks, entropies,
    agreement); a node's value is the product along its path, and the tree is
    grown best-first on that value. Trained on calibration prompts only.
    With one source it is the learned-calibration baseline (C2T / TreeSpark
    class); with several it is the cross-drafter discriminator.
    """
    family = "ranker"
    needs_training = True

    def __init__(self, k: int = 64, b: int = 8, model: str = "logreg", src: str = "all",
                 dmax: int = 32, stride: int = 3, hidden: int = 32, iters: int = 400):
        super().__init__(**{"k": k, **({"b": b} if b != 8 else {}),
                            **({} if model == "logreg" else {"model": model}),
                            **({} if hidden == 32 else {"hidden": hidden}),
                            **({} if src == "all" else {"src": src})})
        self.k, self.b, self.model_kind, self.src, self.dmax = k, b, model, src, dmax
        self.stride, self.hidden, self.iters = stride, hidden, iters
        self.X: list[list[float]] = []
        self.y: list[int] = []
        self.model = None

    @property
    def budget(self):
        return self.k

    def _sources(self, ctx) -> list[str]:
        return ctx.sources if self.src == "all" else [ctx.primary]

    def _rows(self, ctx, paths):
        per_src = {s: ctx.expand(paths, s) for s in self._sources(ctx)}
        return [{s: per_src[s][i] for s in per_src} for i in range(len(paths))]

    def collect(self, ctx, ref_from_pos: list[int]) -> None:
        """Add training rows at this position: candidates from a max-probability
        pool; label = node is on the target's path, given its parent is."""
        if ctx.pos % self.stride:
            return
        srcs = self._sources(ctx)
        frontier = [((), 1.0)]
        for depth, target in enumerate(ref_from_pos[:8], start=1):
            per_path = self._rows(ctx, [p for p, _ in frontier])
            nxt = []
            for (path, pscore), rows in zip(frontier, per_path):
                on_path = tuple(ref_from_pos[:depth - 1]) == path
                if not on_path:
                    continue
                cands: dict[int, float] = {}
                for row in rows.values():
                    for t, q in zip(row.tokens[:8].tolist(), row.probs[:8].tolist()):
                        cands[t] = max(cands.get(t, 0.0), q)
                for t, q in cands.items():
                    self.X.append(node_features(rows, srcs, t, depth, pscore))
                    label = int(target == t)
                    self.y.append(label)
                    if label:
                        nxt.append((path + (t,), pscore * q))
            frontier = nxt
            if not frontier:
                break

    def train(self) -> dict:
        X = np.array(self.X, dtype=np.float64)
        y = np.array(self.y, dtype=np.int64)
        if len(X) < 20 or y.min() == y.max():
            raise RuntimeError("ranker: not enough calibration data (%d rows)" % len(X))
        if self.model_kind == "depth":
            from .belief import Calibrator, fit_logistic_prior, sigmoid

            def design(features):
                # Single-source node_features: proposal probability and tree depth.
                features = np.asarray(features, dtype=float)
                q = np.clip(features[:, 0], 1e-6, 1 - 1e-6)
                return Calibrator.phi(np.log(q / (1 - q)), features[:, -6])

            weights = fit_logistic_prior(design(X), y, [0., 1., 0.])
            self.model = lambda features: sigmoid(design(features) @ weights)
        elif self.model_kind == "mlp":
            import torch
            torch.manual_seed(0)
            mu, sd = X.mean(0), np.where(X.std(0) > 0, X.std(0), 1.0)
            H = self.hidden
            net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], H), torch.nn.ReLU(),
                                      torch.nn.Linear(H, H), torch.nn.ReLU(),
                                      torch.nn.Linear(H, 1))
            opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
            xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
            yt = torch.tensor(y, dtype=torch.float32)[:, None]
            for _ in range(self.iters + (H > 32) * 400):
                opt.zero_grad()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(xt), yt)
                loss.backward()
                opt.step()
            net.eval()

            def predict(F):
                with torch.no_grad():
                    z = net(torch.tensor((np.array(F) - mu) / sd, dtype=torch.float32))
                return torch.sigmoid(z)[:, 0].numpy()
            self.model = predict
        else:
            from afterimage.runtime.speculation_oracle import MultinomialLogisticRegression
            lr = MultinomialLogisticRegression.fit(X, y, 2, learning_rate=0.5,
                                                   max_iterations=800)
            self.model = lambda F: lr.predict_proba(np.array(F))[:, 1]
        p = np.clip(self.model(X), 1e-6, 1 - 1e-6)
        info = {"rows": int(len(y)), "positives": int(y.sum()),
                "train_brier": float(np.mean((p - y) ** 2)),
                "train_nll": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))}
        self.X, self.y = [], []
        return info

    def plan(self, ctx):
        if self.model is None:
            raise RuntimeError("ranker used before train()")
        srcs = self._sources(ctx)
        cache: dict[Path, dict[str, TopK]] = {}

        def rows_fn(paths):
            need = [p for p in paths if p not in cache]
            if need:
                for p, rows in zip(need, self._rows(ctx, need)):
                    cache[p] = rows
            return [None] * len(paths)  # children come from kids_fn

        draft_pp: dict[Path, float] = {(): 1.0}

        def draft_path_prob(path: Path) -> float:
            """Product of max-over-sources draft probabilities along the path: the
            same quantity ``collect`` used, so training and planning features match."""
            if path not in draft_pp:
                q = 0.0
                for row in cache[path[:-1]].values():
                    hit = np.nonzero(row.tokens[:8] == path[-1])[0]
                    if hit.size:
                        q = max(q, float(row.probs[hit[0]]))
                draft_pp[path] = draft_path_prob(path[:-1]) * q
            return draft_pp[path]

        def kids_fn(path, parent_score, _row):
            rows = cache[path]
            cands: dict[int, float] = {}
            for row in rows.values():
                for t, q in zip(row.tokens[:8].tolist(), row.probs[:8].tolist()):
                    cands[t] = max(cands.get(t, 0.0), q)
            if not cands:
                return []
            toks = list(cands)
            pdraft = draft_path_prob(path)
            feats = [node_features(rows, srcs, t, len(path) + 1, pdraft) for t in toks]
            acc = self.model(feats)
            return [_Cand(-(parent_score * float(a)), path + (int(t),), cands[t])
                    for t, a in zip(toks, acc)]

        return _materialise(_best_first(ctx, self.k, self.b, self.dmax, rows_fn=rows_fn,
                                        kids_fn=kids_fn))


class BanditBudget(Planner):
    """UCB1 over SpecExec budgets, reward = committed tokens per predicted second
    (adaptive baseline in the BanditSpec / TapOut class; prior art)."""
    family = "bandit-budget"

    def __init__(self, profile: CostProfile, arms=(8, 16, 32, 64, 128), b: int = 8,
                 c: float = 1.0):
        super().__init__()
        self.profile, self.arms, self.b, self.c = profile, tuple(arms), b, c

    @property
    def name(self):
        return "bandit-budget@%s" % self.profile.name

    @property
    def budget(self):
        return max(self.arms)

    def plan(self, ctx):
        stats = {a: [] for a in self.arms}
        for rec in ctx.history:
            arm = rec.notes.get("arm")
            if arm in stats:
                t = self.profile.target_pass(rec.nodes + 1) + sum(
                    self.profile.draft_call(m) for m in rec.draft_calls)
                stats[arm].append(rec.committed / t)
        untried = [a for a in self.arms if not stats[a]]
        if untried:
            arm = untried[0]
        else:
            n = sum(len(v) for v in stats.values())
            best = max(max(np.mean(v) for v in stats.values()), 1e-12)
            arm = max(self.arms, key=lambda a: np.mean(stats[a]) / best + self.c * math.sqrt(
                2 * math.log(n) / len(stats[a])))
        ctx.notes["arm"] = arm
        return _materialise(_best_first(ctx, arm, self.b, 32))


def _kv(spec: str) -> dict[str, str]:
    if ":" not in spec:
        return {}
    return dict(item.split("=", 1) for item in spec.split(":", 1)[1].split(",") if item)


def make_planner(spec: str, profiles: dict[str, CostProfile] | None = None) -> Planner:
    """Parse a method spec such as ``chain:k=8``, ``specexec:k=128,b=16``,
    ``sequoia:n=64,d=8``, ``sequoia-hw@stream-3080-qwen14b`` or
    ``cost-aware:b=16@stream-3080-qwen14b``."""
    profiles = profiles or {}
    full_spec = spec
    profile = None
    if "@" in spec:
        spec, pname = spec.split("@", 1)
        if pname not in profiles:
            raise ValueError("unknown cost profile %r for %s" % (pname, spec))
        profile = profiles[pname]
    family = spec.split(":", 1)[0]
    kv = _kv(spec)
    if family == "ar":
        return Autoregressive()
    if family == "chain":
        return Chain(k=int(kv.get("k", 8)))
    if family == "chain-conf":
        return ChainConfidence(t=float(kv.get("t", 0.4)), kmax=int(kv.get("kmax", 16)))
    if family == "kary":
        return KAry(w=kv.get("w", "4-2-2-1-1-1-1-1"))
    if family == "sequoia":
        return Sequoia(n=int(kv.get("n", 64)), d=int(kv.get("d", 8)))
    if family == "sequoia-hw":
        if profile is None:
            raise ValueError("sequoia-hw needs @profile")
        return Sequoia(profile=profile)
    if family == "opt-tree":
        return OptTree(n=int(kv.get("n", 64)), delta=float(kv.get("delta", 0.01)))
    if family == "specexec":
        return SpecExec(k=int(kv.get("k", 128)), b=int(kv.get("b", 16)),
                        dmax=int(kv.get("dmax", 32)), calls=int(kv.get("calls", 0)))
    if family == "quota":
        from .planners_quota import QuotaTree
        return QuotaTree(depth=int(kv.get("depth", 48)), width=int(kv.get("width", 10)),
                         mode=kv.get("mode", "confidence"))
    if family == "funnel":
        k = int(kv.get("k", 256))
        return Funnel(k=k, b=max(4, k // 8), keep=int(kv.get("keep", 64)),
                      layer=float(kv.get("layer", 0.5)))
    if family == "cost-aware":
        if profile is None:
            raise ValueError("cost-aware needs @profile")
        return CostAware(profile=profile, b=int(kv.get("b", 16)))
    if family == "union":
        return Union(k=int(kv.get("k", 64)), b=int(kv.get("b", 8)))
    if family == "mix":
        return Mix(k=int(kv.get("k", 64)), b=int(kv.get("b", 8)),
                   alpha=float(kv.get("alpha", 0.05)))
    if family == "ranker":
        return Ranker(k=int(kv.get("k", 64)), b=int(kv.get("b", 8)),
                      model=kv.get("model", "logreg"), src=kv.get("src", "all"),
                      hidden=int(kv.get("hidden", 32)))
    if family == "bandit-budget":
        if profile is None:
            raise ValueError("bandit-budget needs @profile")
        return BanditBudget(profile=profile)
    if family in ("belief", "beliefspec"):
        from .planners_belief import build_belief
        return build_belief(family, kv, profile, full_spec)
    from .planners_extra import EXTRA_FAMILIES, build_extra
    if family in EXTRA_FAMILIES:
        return build_extra(family, kv, profile, full_spec, profiles)
    raise ValueError("unknown planner family %r" % family)


def default_methods(profile_names: list[str], n_sources: int = 1) -> list[str]:
    methods = ["ar", "chain:k=4", "chain:k=8", "chain:k=16", "chain-conf:t=0.3,kmax=16",
               "kary:w=2-2-1-1-1-1-1-1", "kary:w=4-2-2-1-1-1-1-1"]
    for n in (16, 32, 64, 128, 256):
        methods += ["sequoia:n=%d,d=%d" % (n, max(4, int(round(2 * math.log2(n))))),
                    "opt-tree:n=%d" % n, "specexec:k=%d,b=%d" % (n, max(4, n // 8))]
    for p in profile_names:
        methods += ["sequoia-hw@%s" % p, "cost-aware:b=16@%s" % p, "bandit-budget@%s" % p]
    for k in (32, 64):
        methods += ["ranker:k=%d,src=primary" % k, "ranker:k=%d,model=mlp,src=primary" % k]
        if n_sources > 1:
            methods += ["union:k=%d" % k, "mix:k=%d" % k, "ranker:k=%d" % k,
                        "ranker:k=%d,model=mlp" % k]
    return methods

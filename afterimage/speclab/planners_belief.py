"""Belief-space planners: the new methods, as configurations of one planner.

    belief:online=0             prior only: the draft probability (= SpecExec's ranking)
    belief                      + per-prompt Kalman belief updated by verification (M05)
    belief:model=logreg|mlp     learned acceptance model as the prior instead
    belief:src=all              + every drafter (prior = learned, calibrated per source)
    belief:size=ratio@P         per-pass ratio sizing (CAST / TreeSpark style baseline)
    belief:size=avg@P           average-reward sizing across passes (M09)
    belief:probe=B              information probes: dual control (M08)
    belief:tree=scenario        DESPOT-style tree from belief-sampled futures (M06)
    belief:tree=mcts            lazily expanded Monte Carlo search (POMCP-style) (M10)
    belief:tree=astar,calls=C   value-guided expansion, learned value (M24);
                                value=mlp,hidden=H: a neural value model instead of ridge
    belief:model=mlp,hidden=H   a bigger neural acceptance prior
    belief:risk=log|chanceM     risk-averse node choice (M14, M13)
    beliefspec@P                belief + all drafters + probes + average-reward sizing (M18)

Two facts shape the design:

1. For one pass, the expected number of accepted draft tokens of a tree is the
   sum over its nodes of P(node is on the target's path). So with calibrated
   path probabilities the best tree of n nodes is simply the n most probable
   nodes (ancestor-closed, because P falls along every path). Everything a
   per-pass planner can add is in *estimating* P: that is the belief.
2. Over a whole answer the objective is the long-run rate, tokens / seconds.
   Maximising each pass's own ratio (what per-pass cost-aware methods do) is
   myopic. Renewal-reward theory (Dinkelbach) says the optimal pass maximises
   E[tokens] - rho * E[seconds] with rho the long-run rate: it spends more where
   speculation is going well and less where it is going badly. rho is estimated
   online. Information gathered now (probes) pays off in later passes through
   the belief.

Every variant only chooses which nodes the target verifies; verification, and so
exactness, is unchanged.
"""
from __future__ import annotations

import collections
import hashlib
import heapq
import math

import numpy as np

from .belief import Calibrator, sigmoid
from .cost import CostProfile
from .planners import Planner, Ranker, node_features
from .tree import ROOT, DraftTree

Path = tuple[int, ...]
MAX_SIBLING_MASS = 0.98


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def depth_weights(risk: str, dmax: int) -> np.ndarray:
    """du(d) for a utility u of the accepted length A, because
    E[u(A)] = sum over tree nodes of du(depth) * P(node on the target's path)
    (u(0) = 0). Non-increasing, so weighted scores stay ancestor-closed."""
    d = np.arange(1, dmax + 2, dtype=float)
    if risk == "none":
        return np.ones_like(d)
    if risk == "log":                       # u(a) = log(1 + a): concave, risk-averse
        return np.log1p(d) - np.log(d)
    if risk.startswith("chance"):          # Lagrangian of P(A >= m) >= 1 - delta
        m = int(risk[len("chance"):] or 2)
        return np.where(d <= m, 10.0, 1.0)
    raise ValueError("unknown risk %r (none, log, chanceM)" % risk)


class ValueModel:
    """Learned value of a node: expected further accepted tokens below it if it is on
    the target's path, as log1p of the primary drafter's agreement run after it.
    Ridge regression on the acceptance-model features. Calibration prompts only."""

    def __init__(self, src: str = "primary", stride: int = 3, cap: int = 16, l2: float = 1.0,
                 kind: str = "ridge", hidden: int = 64):
        if kind not in ("ridge", "mlp"):
            raise ValueError("value model must be ridge or mlp")
        self.src, self.stride, self.cap, self.l2 = src, stride, cap, l2
        self.kind, self.hidden = kind, hidden
        self.X: list[list[float]] = []
        self.y: list[float] = []
        self.w = None
        self.net = None

    def collect(self, ctx, ref) -> None:
        if ctx.pos % self.stride or not ref:
            return
        srcs = ctx.sources if self.src == "all" else [ctx.primary]
        rows = {s: ctx.source_root(s, ctx.pos) for s in srcs}
        run = 0
        for j in range(1, min(self.cap, len(ref))):
            row = ctx.source_root(ctx.primary, ctx.pos + j)
            if not len(row.tokens) or int(row.tokens[0]) != ref[j]:
                break
            run += 1
        self.X.append(node_features(rows, srcs, ref[0], 1, 1.0))
        self.y.append(math.log1p(run))

    def train(self) -> dict:
        X = np.array(self.X, dtype=float)
        y = np.array(self.y, dtype=float)
        if len(X) < 10:
            raise RuntimeError("value model: not enough calibration data (%d rows)" % len(X))
        self.mu = X.mean(0)
        self.sd = np.where(X.std(0) > 0, X.std(0), 1.0)
        Xs = np.hstack([(X - self.mu) / self.sd, np.ones((len(X), 1))])
        if self.kind == "mlp":
            import torch
            torch.manual_seed(0)
            H = self.hidden
            self.net = torch.nn.Sequential(
                torch.nn.Linear(X.shape[1], H), torch.nn.ReLU(), torch.nn.Linear(H, H),
                torch.nn.ReLU(), torch.nn.Linear(H, 1))
            opt = torch.optim.Adam(self.net.parameters(), lr=3e-3, weight_decay=1e-4)
            xt = torch.tensor(Xs[:, :-1], dtype=torch.float32)
            yt = torch.tensor(y, dtype=torch.float32)[:, None]
            for _ in range(800):
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(self.net(xt), yt)
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                pred = self.net(xt)[:, 0].numpy()
        else:
            A = Xs.T @ Xs + self.l2 * np.eye(Xs.shape[1])
            self.w = np.linalg.solve(A, Xs.T @ y)
            pred = Xs @ self.w
        info = {"kind": self.kind, "rows": int(len(y)),
                "r2": float(1 - np.var(y - pred) / max(np.var(y), 1e-12)),
                "mean_run": float(np.expm1(y).mean())}
        self.X, self.y = [], []
        return info

    def predict(self, F) -> np.ndarray:
        X = (np.atleast_2d(np.asarray(F, dtype=float)) - self.mu) / self.sd
        if self.net is not None:
            import torch
            with torch.no_grad():
                z = self.net(torch.tensor(X, dtype=torch.float32))[:, 0].numpy()
            return np.maximum(np.expm1(z), 0.0)
        return np.maximum(np.expm1(np.hstack([X, np.ones((len(X), 1))]) @ self.w), 0.0)


class Belief(Planner):
    family = "belief"
    uses_feedback = True

    def __init__(self, k: int = 64, b: int = 8, src: str = "primary", model: str = "draft",
                 online: int = 1, size: str = "fixed", probe: float = 0.0,
                 tree: str = "bestfirst", sims: int = 64, calls: int = 0, risk: str = "none",
                 q: float = 0.005, profile: CostProfile | None = None, dmax: int = 24,
                 kappa: float = 2.0, seed: int = 0, width: int = 16, learn: str = "full",
                 value: str = "ridge", hidden: int = 32, name: str = "belief",
                 update: str = "kalman"):
        super().__init__()
        self.value_kind, self.hidden = value, hidden
        if size not in ("fixed", "ratio", "avg"):
            raise ValueError("size must be fixed, ratio or avg")
        if tree not in ("bestfirst", "scenario", "mcts", "astar"):
            raise ValueError("tree must be bestfirst, scenario, mcts or astar")
        if size != "fixed" and profile is None:
            raise ValueError("size=%s needs @profile" % size)
        self.k, self.b, self.src, self.model = k, b, src, model
        self.online, self.size, self.probe, self.tree = bool(online), size, probe, tree
        self.sims, self.calls, self.risk = sims, calls, risk
        self.profile, self.dmax, self.kappa, self.seed = profile, dmax, kappa, seed
        self.width = width
        if learn not in ("full", "path"):
            raise ValueError("learn must be full or path")
        self.learn = learn
        if model not in ("draft", "logreg", "mlp", "depth"):
            raise ValueError("unknown acceptance prior")
        if model == "depth" and src != "primary":
            raise ValueError("the confidence-and-depth prior uses one drafter")
        if update not in ("kalman", "rolling"):
            raise ValueError("update must be kalman or rolling")
        if update == "rolling" and (not self.online or probe or tree != "bestfirst"):
            raise ValueError("rolling feedback requires an online best-first tree without probes")
        self.update = update
        self.depth_counts = np.zeros((dmax + 1, 3)) if update == "rolling" else None
        self.cal = Calibrator(q=q, online=self.online and update == "kalman")
        self._dw = depth_weights(risk, dmax)
        self.prior: Ranker | None = None
        self.value: ValueModel | None = None
        self._name = name
        self._rho_g: float | None = None
        self._n_prompts = 0
        self._tok = 0.0
        self._sec = 0.0

    @property
    def name(self) -> str:
        return self._name

    @property
    def budget(self):
        return self.k

    # -------------------------------------------------------------- training
    @property
    def needs_training(self) -> bool:
        return self.model != "draft" or self.tree == "astar"

    def training_parts(self):
        """Shared offline parts: trained once per configuration key by run.py.
        model=draft needs no acceptance model: the prior is the draft probability."""
        parts = []
        if self.model != "draft":
            parts.append((("ranker", self.model, self.src, self.hidden),
                          lambda: Ranker(k=self.k, model=self.model, src=self.src,
                                         hidden=self.hidden)))
        if self.tree == "astar":
            parts.append((("value", self.src, self.value_kind, self.hidden),
                          lambda: ValueModel(src=self.src, kind=self.value_kind,
                                             hidden=self.hidden)))
        return parts

    def attach(self, key, part) -> None:
        if key[0] == "ranker":
            self.prior = part
        else:
            self.value = part

    def collect(self, ctx, ref) -> None:  # standalone training (tests, single runs)
        if not hasattr(self, "_own"):
            self._own = [(key, factory()) for key, factory in self.training_parts()]
        for _, part in self._own:
            part.collect(ctx, ref)

    def train(self) -> dict:
        info = {}
        for key, part in self._own:
            info[key[0]] = part.train()
            self.attach(key, part)
        return info

    # -------------------------------------------------------------- per prompt
    def reset(self, case_id: str) -> None:
        if self._sec > 0:
            rate = self._tok / self._sec
            self._n_prompts += 1
            self._rho_g = rate if self._rho_g is None else \
                self._rho_g + (rate - self._rho_g) / self._n_prompts
        self._tok = self._sec = 0.0
        self.cal.reset()
        if self.depth_counts is not None:
            self.depth_counts.fill(0)

    def _rho(self) -> float | None:
        """Long-run rate estimate (tokens / second): this prompt so far, shrunk toward
        the mean over earlier prompts by ``kappa`` passes' worth of prior."""
        T1 = self.profile.target_pass(1)
        if self._rho_g is None:
            return self._tok / self._sec if self._sec > 0 else None
        return (self._tok + self.kappa * self._rho_g * T1) / (self._sec + self.kappa * T1)

    def observe(self, ctx, fb) -> None:
        if self.profile is not None:
            draft = sum(self.profile.draft_call(m, s)
                        for m, s in zip(ctx.draft_calls, ctx.draft_sources))
            self._tok += len(fb.committed)
            self._sec += self.profile.target_pass(len(fb.tree) + 1) + draft
        self.cal.predict_step()
        idx = [i for i, label in enumerate(fb.labels) if label is not None]
        if self.learn == "path":
            # learn only where the target actually went: nodes whose parent is the
            # root or on the accepted path (off-path contexts, after the drafter has
            # already diverged, are harder than the ones planning is about)
            tree = fb.tree
            on, node = set(), ROOT
            for t in fb.committed[: fb.accepted]:
                node = tree.child(node, t)
                if node is None:
                    break
                on.add(node)
            idx = [i for i in idx if tree.parents[i] == ROOT or tree.parents[i] in on]
        if idx:
            Phi = np.array([self._phi[fb.tree.path(i)] for i in idx])
            y = np.array([float(fb.labels[i]) for i in idx])
            if self.depth_counts is None:
                self.cal.update(Phi, y)
            else:
                # Decay once per round. Correct the prior odds by the ratio of
                # observed to expected odds at this depth, with four prior hits/misses.
                self.depth_counts *= 0.875
                depths = [fb.tree.depths[i] for i in idx]
                np.add.at(self.depth_counts, depths,
                          np.column_stack((y, self.cal.prob(Phi), np.ones(len(y)))))

    # -------------------------------------------------------------- planning
    def plan(self, ctx):
        if self.model != "draft" and (self.prior is None or self.prior.model is None):
            raise RuntimeError("%s used before training" % self.name)
        if self.tree == "astar" and self.value is None:
            raise RuntimeError("%s needs a trained value model" % self.name)
        self._srcs = ctx.sources if self.src == "all" else [ctx.primary]
        self._rows: dict[Path, dict] = {}
        self._cands: dict[Path, tuple[float, float]] = {}  # path -> (acceptance, path prob)
        self._phi: dict[Path, np.ndarray] = {}
        self._feat: dict[Path, list[float]] = {}
        self._kids: dict[Path, tuple[list[int], np.ndarray]] = {}
        self._dpp: dict[Path, float] = {(): 1.0}
        self._vcache: dict[Path, float] = {}
        self._calls_used = 0
        digest = hashlib.sha256(repr((self.seed, ctx.case_id, ctx.pos)).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        if self.tree in ("scenario", "mcts"):
            est = self._grow_sampled(ctx, rng)
        else:
            self._grow_bestfirst(ctx)
            est = {p: P for p, (_, P) in self._cands.items()}
        order = self._order(ctx, est)
        n, _ = self._size(ctx, order, est)
        tree = DraftTree()
        for path in sorted(order[:n], key=len):
            parent = tree.node_for_path(path[:-1]) if len(path) > 1 else ROOT
            tree.add(parent, path[-1], self._cands[path][0], source="belief")
        rho = self._rho() if self.profile is not None else None
        ctx.notes["belief"] = {"theta": [round(float(x), 4) for x in self.cal.m],
                               "rho": None if rho is None else round(rho, 6),
                               "n": n, "calls": self._calls_used,
                               "predicted_tokens": round(1.0 + sum(est[p] for p in order[:n]), 4)}
        return tree

    def _expand(self, ctx, paths) -> None:
        need = [p for p in dict.fromkeys(paths) if p not in self._rows]
        if not need:
            return
        per_src = {s: ctx.expand(need, s) for s in self._srcs}
        self._calls_used += 1
        for i, p in enumerate(need):
            rows = {s: per_src[s][i] for s in self._srcs}
            self._rows[p] = rows
            self._add_children(p, rows)

    def _add_children(self, parent: Path, rows: dict) -> None:
        cands: dict[int, float] = {}
        for row in rows.values():
            w = self.width
            for t, q in zip(row.tokens[:w].tolist(), row.probs[:w].tolist()):
                cands[t] = max(cands.get(t, 0.0), q)
        if not cands:
            return
        toks = list(cands)
        depth = len(parent) + 1
        pd = self._dpp[parent]
        feats = [node_features(rows, self._srcs, t, depth, pd) for t in toks]
        p0 = (np.array([cands[t] for t in toks]) if self.model == "draft"
              else self.prior.model(feats))
        Phi = Calibrator.phi(_logit(p0), depth)
        a = self.cal.prob(Phi)
        if self.depth_counts is not None:
            hits, expected, total = self.depth_counts[depth]
            odds_ratio = ((hits + 4) * (total - expected + 4)
                          / ((total - hits + 4) * (expected + 4)))
            a = sigmoid(Phi[:, 1] + math.log(odds_ratio))
        total = a.sum()
        if total > MAX_SIBLING_MASS:
            a = a * (MAX_SIBLING_MASS / total)
        P_parent = 1.0 if not parent else self._cands[parent][1]
        self._kids[parent] = (toks, Phi)
        for t, ai, phi, f in zip(toks, a, Phi, feats):
            path = parent + (t,)
            self._cands[path] = (float(ai), P_parent * float(ai))
            self._phi[path] = phi
            self._feat[path] = f
            self._dpp[path] = pd * cands[t]

    def _value(self, path: Path) -> float:
        if path not in self._vcache:
            self._vcache[path] = float(self.value.predict([self._feat[path]])[0])
        return self._vcache[path]

    def _capped(self) -> bool:
        return bool(self.calls) and self._calls_used >= self.calls

    def _grow_bestfirst(self, ctx) -> None:
        """Expand candidates that could still enter the top-k (P >= k-th largest P;
        a child's P is below its parent's). best-first orders them by P; astar by
        P x (1 + learned value of what lies below), which matters when draft calls
        are limited."""
        self._expand(ctx, [()])
        last = None
        while not self._capped():
            Ps = [P for _, P in self._cands.values()]
            thr = heapq.nlargest(self.k, Ps)[-1] if len(Ps) >= self.k else 0.0
            elig = [p for p, (_, P) in self._cands.items()
                    if p not in self._rows and len(p) < self.dmax and P >= thr and P > 1e-7]
            if not elig:
                break
            if self.tree == "astar":
                pick = heapq.nlargest(self.b, elig,
                                      key=lambda p: self._cands[p][1] * (1.0 + self._value(p)))
            else:
                pick = heapq.nlargest(self.b, elig, key=lambda p: self._cands[p][1])
            self._expand(ctx, pick)
            if self.size != "fixed":
                est = {p: P for p, (_, P) in self._cands.items()}
                obj = self._size(ctx, self._plain_order(est), est)[1]
                if last is not None and obj <= last + 1e-12:
                    break
                last = obj

    def _grow_sampled(self, ctx, rng) -> dict:
        """Belief-sampled futures. Each of ``sims`` scenarios draws theta from the belief
        (epistemic uncertainty) and walks down the drafted space, choosing the
        target's next token with the belief's acceptance probabilities (the rest of
        the mass = the target leaves the drafted set: the scenario ends). Nodes are
        drafted level by level where scenarios arrive. scenario: every reached node
        is expanded (DESPOT-style determinized scenarios); mcts: only nodes reached
        at least twice (progressive expansion, POMCP-style particles), so draft
        calls go where the simulations concentrate. Returns visit frequencies,
        shrunk toward the belief mean (pseudo-count 4)."""
        self._expand(ctx, [()])
        S = self.sims
        thetas = self.cal.sample(rng, S)
        counts: collections.Counter = collections.Counter()
        states = [((), i) for i in range(S)]
        tau = 2 if self.tree == "mcts" else 1
        depth = 0
        while states and depth < self.dmax:
            if not self._capped():
                need = [p for p, _ in states if p not in self._rows and counts[p] >= tau]
                if need:
                    self._expand(ctx, need)
            nxt = []
            for p, i in states:
                if p not in self._kids:
                    continue
                toks, Phi = self._kids[p]
                a = sigmoid(Phi @ thetas[i])
                total = a.sum()
                if total > MAX_SIBLING_MASS:
                    a = a * (MAX_SIBLING_MASS / total)
                c = int(np.searchsorted(np.cumsum(a), rng.random(), side="right"))
                if c >= len(toks):
                    continue
                child = p + (toks[c],)
                counts[child] += 1
                nxt.append((child, i))
            states = nxt
            depth += 1
        m = 4.0
        return {p: (counts.get(p, 0) + m * P) / (S + m) for p, (_, P) in self._cands.items()}

    def _plain_order(self, est: dict) -> list[Path]:
        w = self._dw
        score = {p: v * w[min(len(p), len(w)) - 1] for p, v in est.items()}
        return sorted(score, key=lambda p: (-score[p], len(p)))[: self.k]

    def _order(self, ctx, est: dict) -> list[Path]:
        """Ancestor-closed order of nodes to verify. Without probes: by (risk-weighted)
        probability. With probes (dual control): greedy selection of
        score + probe x information gain, where information gain is the expected
        entropy reduction of the belief from seeing that node's verdict (counted
        only when it will be observed), and the covariance is updated after each
        pick so redundant probes are not double-counted (greedy D-optimal design)."""
        if self.probe <= 0:
            return self._plain_order(est)
        w = self._dw
        score = {p: v * w[min(len(p), len(w)) - 1] for p, v in est.items()}
        children: dict[Path, list[Path]] = collections.defaultdict(list)
        for p in score:
            children[p[:-1]].append(p)
        frontier = list(children[()])
        P = self.cal.P.copy()
        order: list[Path] = []
        full = ctx.feedback_mode == "full"
        cap = min(self.k, len(score))
        while frontier and len(order) < cap:
            Phi = np.array([self._phi[p] for p in frontier])
            ig = self.cal.info_gain(Phi, P)
            if not full:  # verdict observed only if its parent turns out to be on the path
                ig = ig * np.array([est.get(p[:-1], 1.0) if len(p) > 1 else 1.0
                                    for p in frontier])
            val = np.array([score[p] for p in frontier]) + self.probe * ig
            pick = frontier.pop(int(np.argmax(val)))
            order.append(pick)
            P = self.cal.fisher(P, self._phi[pick])
            frontier.extend(children.get(pick, ()))
        return order

    def _size(self, ctx, order: list[Path], est: dict) -> tuple[int, float | None]:
        """How many of the ordered nodes to verify. fixed: up to k. ratio: max
        E[tokens] / E[seconds] of this pass. avg: max E[tokens] - rho E[seconds]
        (rho = long-run rate; falls back to ratio before any pass has been seen)."""
        if self.size == "fixed":
            return min(self.k, len(order)), None
        prof = self.profile
        draft_s = sum(prof.draft_call(m, s) for m, s in zip(ctx.draft_calls, ctx.draft_sources))
        E = 1.0 + np.concatenate([[0.0], np.cumsum([est[p] for p in order])])
        T = np.array([prof.target_pass(n + 1) for n in range(len(E))]) + draft_s
        rho = self._rho() if self.size == "avg" else None
        obj = E - rho * T if rho else E / T
        i = int(np.argmax(obj))
        return i, float(obj[i])


def build_belief(family: str, kv: dict, profile: CostProfile | None, name: str) -> Belief:
    cfg = dict(k=64, b=8, src="primary", model="draft", online=1, size="fixed", probe=0.0,
               tree="bestfirst", sims=64, calls=0, risk="none", q=0.005, width=16,
               learn="full", value="ridge", hidden=32, dmax=24, update="kalman")
    if family == "beliefspec":
        # best-first growth on the belief: the scenario tree's sampling noise cost
        # 10-15 % on the development run (DECISION_RULES.md section 6)
        cfg.update(k=256, src="all", size="avg", probe=0.5, tree="bestfirst")
    if kv.get("size", cfg["size"]) != "fixed" and "k" not in kv:
        cfg["k"] = 256
    casts = {"k": int, "b": int, "online": int, "sims": int, "calls": int,
             "probe": float, "q": float, "width": int, "hidden": int, "dmax": int}
    for key, val in kv.items():
        if key not in cfg:
            raise ValueError("unknown %s parameter %r" % (family, key))
        cfg[key] = casts.get(key, str)(val)
    if cfg["src"] == "all" and "model" not in kv:
        # several sources: the max of their raw probabilities is not a probability (an
        # n-gram source's confidences are not calibrated), so learn the prior
        cfg["model"] = "logreg"
    return Belief(profile=profile, name=name, **cfg)

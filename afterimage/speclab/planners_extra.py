"""The other new methods and baselines, ordered as in registry.py.

    rl@P              recurrent policy over budgets, trained by RL on the multi-pass
                      return in the replay simulator (M23)
    bpred@P           branch-predictor tables over the global verification history
                      choose the budget (M21)
    critic:k=K        learned per-node width from the predicted rank of the
                      target's token (structured critic, M07)
    contingency:k=K   predicts the verification outcome and pre-drafts the next pass
                      during the current one (SSD / HeadStart idea, M25)
    recycle:k=K       candidates recycled from earlier trees and the committed text
                      (Token Recycling idea, M12)
    phrase:k=K        leaves extended with n-gram phrases (Ouroboros idea, M15)
    meta@P            UCB over whole strategies per prompt (BanditSpec idea, M11)
"""
from __future__ import annotations

import collections
import math

import numpy as np

from .cost import CostProfile
from .env import observation, observation_size
from .models import TopK
from .planners import (Planner, PlanContext, SpecExec, _best_first, _Cand, _materialise,
                       make_planner)
from .tree import ROOT

EXTRA_FAMILIES = ("rl", "bpred", "critic", "contingency", "recycle", "phrase", "meta")
ARMS = (8, 16, 32, 64, 128)


def _spec_arms(arms) -> list[SpecExec]:
    return [SpecExec(k=a, b=max(4, a // 8)) for a in arms]


def _pass_seconds(profile: CostProfile, ctx: PlanContext, nodes: int) -> float:
    draft = sum(profile.draft_call(m, s) for m, s in zip(ctx.draft_calls, ctx.draft_sources))
    return profile.target_pass(nodes + 1) + draft


class _Named(Planner):
    def __init__(self, name: str):
        super().__init__()
        self._name = name

    @property
    def name(self) -> str:
        return self._name


# ------------------------------------------------------------------ M23

class RLPolicy(_Named):
    """Recurrent policy (GRU) that picks the next pass's budget from the history of
    verification outcomes. Its hidden state is a learned belief. Trained with
    REINFORCE on calibration prompts in the replay simulator, on the multi-pass
    return sum_t (committed_t - rho * seconds_t) with rho the running rate
    (average-reward shaping: maximising it maximises tokens per second over the
    whole answer, not per pass). The target never runs during training."""
    family = "rl"
    needs_rl = True

    def __init__(self, profile: CostProfile, name: str, arms=ARMS, hidden: int = 32,
                 history: int = 4, epochs: int = 3, episodes: int = 4, seed: int = 0):
        super().__init__(name)
        import torch
        self.profile, self.arms, self.history = profile, tuple(arms), history
        self.epochs, self.episodes = epochs, episodes
        self.actions = _spec_arms(self.arms)
        torch.manual_seed(seed)
        self.gru = torch.nn.GRUCell(observation_size(history), hidden)
        self.head = torch.nn.Linear(hidden, len(self.arms))
        self.hidden = hidden
        self.h = None
        self.trained = False

    @property
    def budget(self):
        return max(self.arms)

    def reset(self, case_id: str) -> None:
        import torch
        self.h = torch.zeros(1, self.hidden)

    def _obs(self, history, oracles, pos):
        import torch
        primary = next(iter(oracles.values())) if isinstance(oracles, dict) else oracles
        # root(pos) is defined up to the end of the known text (live runs that follow
        # the target's own text rebuild the oracle so it ends exactly at pos)
        row = primary.root(pos) if pos <= len(primary.ref) else None
        return torch.tensor(observation(history, row, pos, self.history),
                            dtype=torch.float32)[None]

    def plan(self, ctx):
        import torch
        if not self.trained:
            raise RuntimeError("%s used before train_rl()" % self.name)
        with torch.no_grad():
            self.h = self.gru(self._obs(ctx.history, ctx.oracles, ctx.pos), self.h)
            a = int(self.head(self.h).argmax())
        ctx.notes["arm"] = self.arms[a]
        return self.actions[a].plan(ctx)

    def train_rl(self, oracle_factory, cases, log=print) -> dict:
        import torch

        from .replay import _plan, _record
        opt = torch.optim.Adam(list(self.gru.parameters()) + list(self.head.parameters()),
                               lr=3e-3)
        rho = None
        rates = []
        for epoch in range(self.epochs):
            epoch_rates = []
            for case in cases:
                oracles = oracle_factory(case)
                primary = next(iter(oracles.values()))
                ref = primary.ref
                logps, ents, returns = [], [], []
                for _ in range(self.episodes):
                    h = torch.zeros(1, self.hidden)
                    history, pos, catchup = [], 0, 1
                    ep_logp, ep_ent, steps = [], [], []
                    while pos < len(ref):
                        h = self.gru(self._obs(history, oracles, pos), h)
                        dist = torch.distributions.Categorical(logits=self.head(h)[0])
                        a = dist.sample()
                        ep_logp.append(dist.log_prob(a))
                        ep_ent.append(dist.entropy())
                        planner = self.actions[int(a)]
                        tree, ctx, ps = _plan(planner, oracles, pos, history, catchup,
                                              case.case_id, "path")
                        acc = tree.accepted_length(ref[pos:])
                        com = min(acc + 1, len(ref) - pos)
                        history.append(_record(planner, case.case_id, "", pos, tree, ctx, ps,
                                               acc, com))
                        steps.append((com, _pass_seconds(self.profile, ctx, len(tree))))
                        pos += com
                        catchup = com
                    tok = sum(c for c, _ in steps)
                    sec = sum(s for _, s in steps)
                    rate = tok / sec
                    epoch_rates.append(rate)
                    rho = rate if rho is None else 0.95 * rho + 0.05 * rate
                    r = [c - rho * s for c, s in steps]
                    G = list(np.cumsum(r[::-1])[::-1])
                    logps += ep_logp
                    ents += ep_ent
                    returns += G
                for o in oracles.values():
                    o.release()
                Gt = torch.tensor(returns, dtype=torch.float32)
                adv = (Gt - Gt.mean()) / (Gt.std() + 1e-6) if len(Gt) > 1 else Gt * 0
                loss = -(adv * torch.stack(logps)).mean() - 0.01 * torch.stack(ents).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            rates.append(float(np.mean(epoch_rates)))
            log("rl %s epoch %d: mean rate %.4f tokens/s (rho %.4f)"
                % (self.name, epoch + 1, rates[-1], rho))
        self.trained = True
        return {"epochs": self.epochs, "episodes_per_case": self.episodes,
                "rate_by_epoch": rates, "rho": rho}


# ------------------------------------------------------------------ M21

def _bucket(accepted: int) -> int:
    return 0 if accepted == 0 else 1 if accepted <= 2 else 2 if accepted <= 4 \
        else 3 if accepted <= 8 else 4


class BranchPredictor(_Named):
    """CPU branch-predictor idea (TAGE-like): tables indexed by the recent global
    history of verification outcomes (accepted-length buckets, history lengths 0,
    1, 2, 4, 8) and the drafter's confidence predict each budget's rate; the
    longest history with enough evidence wins. Tables persist across prompts, as
    a predictor warms up over a program run."""
    family = "bpred"

    def __init__(self, profile: CostProfile, name: str, arms=ARMS,
                 lengths=(0, 1, 2, 4, 8), min_count: int = 2):
        super().__init__(name)
        self.profile, self.arms, self.lengths, self.min_count = profile, arms, lengths, min_count
        self.actions = dict(zip(arms, _spec_arms(arms)))
        self.tables: dict[int, dict] = {L: {} for L in lengths}
        self.hist: list[int] = []
        self._pending = None

    @property
    def budget(self):
        return max(self.arms)

    def reset(self, case_id: str) -> None:
        self.hist = []

    def _key(self, L: int, conf: int):
        return (tuple(self.hist[-L:]) if L else (), conf)

    def plan(self, ctx):
        row = ctx.source_root(ctx.primary, ctx.pos)
        conf = min(3, int(float(row.probs[0]) * 4)) if len(row.probs) else 0
        est = {}
        for arm in self.arms:
            for L in sorted(self.lengths, reverse=True):
                entry = self.tables[L].get(self._key(L, conf), {}).get(arm)
                if entry and entry[0] >= self.min_count:
                    est[arm] = entry[1]
                    break
        untried = [a for a in self.arms if a not in est]
        arm = untried[0] if untried else max(est, key=est.get)
        self._pending = (conf, arm)
        ctx.notes["arm"] = arm
        return self.actions[arm].plan(ctx)

    def observe(self, ctx, fb) -> None:
        conf, arm = self._pending
        rate = len(fb.committed) / _pass_seconds(self.profile, ctx, len(fb.tree))
        for L in self.lengths:
            entry = self.tables[L].setdefault(self._key(L, conf), {})
            n, mean = entry.get(arm, (0, 0.0))
            entry[arm] = (n + 1, mean + (rate - mean) / min(n + 1, 16))
        self.hist.append(_bucket(fb.accepted))


# ------------------------------------------------------------------ M07

class Critic(_Named):
    """Structured critic: predicts the distribution of the target token's rank in the
    primary drafter's list (1, 2, 3-4, 5-8, deeper) from cheap features, and gives
    each expanded node only as many children as needed to cover the target with
    probability ``gamma``. Best-first by draft path probability otherwise."""
    family = "critic"
    needs_training = True
    WIDTHS = (1, 2, 4, 8, 16)

    def __init__(self, name: str, k: int = 64, b: int = 8, gamma: float = 0.9,
                 stride: int = 3):
        super().__init__(name)
        self.k, self.b, self.gamma, self.stride = k, b, gamma, stride
        self.X: list[list[float]] = []
        self.y: list[int] = []
        self.model = None

    @property
    def budget(self):
        return self.k

    @staticmethod
    def features(row: TopK, ngram_row: TopK | None, depth: int) -> list[float]:
        if not len(row.probs):
            return [0.0, 0.0, 0.0, float(depth), 0.0]
        p = row.probs / max(row.probs.sum(), 1e-12)
        ent = float(-(p * np.log(np.maximum(p, 1e-12))).sum())
        gap = float(row.probs[0] - (row.probs[1] if len(row.probs) > 1 else 0.0))
        agree = float(ngram_row is not None and len(ngram_row.tokens) > 0
                      and int(ngram_row.tokens[0]) == int(row.tokens[0]))
        return [float(row.probs[0]), ent, gap, float(depth), agree]

    def collect(self, ctx, ref) -> None:
        if ctx.pos % self.stride or not ref:
            return
        row = ctx.source_root(ctx.primary, ctx.pos)
        ng = ctx.source_root("ngram", ctx.pos) if "ngram" in ctx.sources else None
        rank = row.rank_of(ref[0])
        label = next((i for i, w in enumerate(self.WIDTHS) if rank is not None and rank <= w),
                     len(self.WIDTHS) - 1)
        self.X.append(self.features(row, ng, 1))
        self.y.append(label)

    def train(self) -> dict:
        from afterimage.runtime.speculation_oracle import MultinomialLogisticRegression
        X = np.array(self.X, dtype=float)
        y = np.array(self.y, dtype=np.int64)
        if len(X) < 10 or len(set(self.y)) < 2:
            raise RuntimeError("critic: not enough calibration data (%d rows)" % len(X))
        self.model = MultinomialLogisticRegression.fit(X, y, len(self.WIDTHS),
                                                       learning_rate=0.3, max_iterations=600)
        info = {"rows": int(len(y)),
                "class_freq": np.bincount(y, minlength=len(self.WIDTHS)).tolist()}
        self.X, self.y = [], []
        return info

    def width(self, feats: list[float]) -> int:
        cum = np.cumsum(self.model.predict_proba(np.array([feats]))[0])
        i = int(np.searchsorted(cum, self.gamma))
        return self.WIDTHS[min(i, len(self.WIDTHS) - 1)]

    def plan(self, ctx):
        if self.model is None:
            raise RuntimeError("%s used before training" % self.name)
        use_ngram = "ngram" in ctx.sources
        rows_cache = {}

        def rows_fn(paths):
            prim = ctx.expand(paths)
            ngr = ctx.expand(paths, "ngram") if use_ngram else [None] * len(paths)
            for p, r, g in zip(paths, prim, ngr):
                rows_cache[p] = (r, g)
            return prim

        def kids_fn(path, parent_score, row):
            r, g = rows_cache[path]
            w = self.width(self.features(r, g, len(path) + 1))
            return [_Cand(-(parent_score * float(r.probs[j])), path + (int(r.tokens[j]),),
                          float(r.probs[j])) for j in range(min(w, len(r.tokens)))]

        return _materialise(_best_first(ctx, self.k, self.b, 32, rows_fn=rows_fn,
                                        kids_fn=kids_fn))


# ------------------------------------------------------------------ M25

class Contingency(_Named):
    """While the target verifies this pass, predict its likely outcomes (where the
    accepted path stops and which token the target adds) and pre-draft the next
    pass for each. If the real outcome is among them, the next pass's drafting is
    hidden behind this pass. Prediction uses drafter rows computed during the
    target pass (not charged); a hit sets ``draft_hidden`` on the next pass."""
    family = "contingency"

    def __init__(self, name: str, k: int = 64, b: int = 8, outcomes: int = 8):
        super().__init__(name)
        self.k, self.outcomes = k, outcomes
        self.inner = SpecExec(k=k, b=b)

    @property
    def budget(self):
        return self.k

    def plan(self, ctx):
        if ctx.history:
            prev = ctx.history[-1]
            pred = prev.notes.get("predicted_outcomes") or []
            actual = list(ctx.committed(prev.pos, prev.pos + prev.committed))
            if actual in pred:
                ctx.notes["draft_hidden"] = True
        tree = self.inner.plan(ctx)
        primary = ctx.oracles[ctx.primary]
        nodes = [ROOT] + list(range(len(tree)))
        paths = [() if v == ROOT else tree.path(v) for v in nodes]
        rows = primary.expand(ctx.pos, paths)  # overlapped with the target pass
        outcomes = []
        for v, path, row in zip(nodes, paths, rows):
            pv = 1.0 if v == ROOT else tree.path_probs[v]
            kids = {tree.tokens[c] for c in tree.children(v)}
            for t, q in zip(row.tokens[:4].tolist(), row.probs[:4].tolist()):
                if t not in kids:
                    outcomes.append((pv * q, list(path) + [int(t)]))
        outcomes.sort(key=lambda o: -o[0])
        ctx.notes["predicted_outcomes"] = [o for _, o in outcomes[: self.outcomes]]
        ctx.notes["overlapped_draft_positions"] = len(paths)
        return tree


# ------------------------------------------------------------------ M12

class Recycle(_Named):
    """Candidates recycled from this prompt's earlier trees and committed text: an
    adjacency table token -> tokens that followed it, merged into the drafter's
    rows at no draft cost (Token Recycling idea)."""
    family = "recycle"

    def __init__(self, name: str, k: int = 64, b: int = 8, conf: float = 0.3, top: int = 4):
        super().__init__(name)
        self.k, self.b, self.conf, self.top = k, b, conf, top
        self.adj: dict[int, collections.Counter] = {}

    @property
    def budget(self):
        return self.k

    def reset(self, case_id: str) -> None:
        self.adj = collections.defaultdict(collections.Counter)

    def _recycled(self, last: int | None):
        c = self.adj.get(last)
        if not c:
            return []
        total = sum(c.values())
        return [(t, self.conf * n / total) for t, n in c.most_common(self.top)]

    def plan(self, ctx):
        prev = ctx.committed(ctx.pos - 1, ctx.pos) if ctx.pos > 0 else []
        last_committed = prev[0] if prev else None

        def rows_fn(paths):
            out = []
            for p, row in zip(paths, ctx.expand(paths)):
                merged = dict(zip(row.tokens.tolist(), row.probs.tolist()))
                for t, q in self._recycled(p[-1] if p else last_committed):
                    merged[t] = max(merged.get(t, 0.0), q)
                items = sorted(merged.items(), key=lambda kv: -kv[1])
                out.append(TopK(tokens=np.array([t for t, _ in items], dtype=np.int64),
                                probs=np.array([q for _, q in items])))
            return out

        return _materialise(_best_first(ctx, self.k, self.b, 32, rows_fn=rows_fn))

    def observe(self, ctx, fb) -> None:
        tree = fb.tree
        prev = ctx.committed(fb.pos - 1, fb.pos) if fb.pos > 0 else []
        for i, (tok, par) in enumerate(zip(tree.tokens, tree.parents)):
            parent_tok = tree.tokens[par] if par != ROOT else (prev[0] if prev else None)
            if parent_tok is not None:
                self.adj[parent_tok][tok] += 1
        seq = list(prev) + list(fb.committed)
        for a, b in zip(seq, seq[1:]):
            self.adj[a][b] += 2


# ------------------------------------------------------------------ M15

class Phrase(_Named):
    """Ouroboros idea: a SpecExec tree of k - m*L nodes whose m most probable leaves
    are extended by up to L-token n-gram phrases (no draft-model calls). Falls back
    to plain SpecExec when no n-gram source is configured."""
    family = "phrase"

    def __init__(self, name: str, k: int = 64, b: int = 8, L: int = 6, m: int = 4):
        super().__init__(name)
        self.k, self.b, self.L, self.m = k, b, L, m

    @property
    def budget(self):
        return self.k

    def plan(self, ctx):
        if "ngram" not in ctx.sources:
            return SpecExec(k=self.k, b=self.b).plan(ctx)
        tree = SpecExec(k=self.k - self.L * self.m, b=self.b).plan(ctx)
        leaves = [i for i in range(len(tree)) if not tree.children(i)]
        leaves.sort(key=lambda i: -tree.path_probs[i])
        for leaf in leaves[: self.m]:
            node, path = leaf, tree.path(leaf)
            for _ in range(self.L):
                row = ctx.expand([path], "ngram")[0]
                if not len(row.tokens):
                    break
                tok = int(row.tokens[0])
                node = tree.add(node, tok, float(row.probs[0]), source="ngram")
                path = path + (tok,)
        return tree


# ------------------------------------------------------------------ M11

class Meta(_Named):
    """UCB1 over whole strategies, per prompt, reward = tokens per predicted second."""
    family = "meta"
    ARMS = ("chain:k=8", "specexec:k=32,b=4", "specexec:k=128,b=16",
            "kary:w=2-2-1-1-1-1-1-1")

    def __init__(self, profile: CostProfile, name: str, arms=ARMS, c: float = 1.0):
        super().__init__(name)
        self.profile, self.c = profile, c
        self.arm_specs = list(arms)
        self.subs = [make_planner(a) for a in arms]

    @property
    def budget(self):
        return max((p.budget or 0) for p in self.subs)

    def fit(self, calib) -> None:
        for p in self.subs:
            p.fit(calib)

    def plan(self, ctx):
        stats = collections.defaultdict(list)
        for rec in ctx.history:
            i = rec.notes.get("meta_arm")
            if i is not None:
                t = self.profile.target_pass(rec.nodes + 1) + sum(
                    self.profile.draft_call(m) for m in rec.draft_calls)
                stats[i].append(rec.committed / t)
        untried = [i for i in range(len(self.subs)) if not stats[i]]
        if untried:
            i = untried[0]
        else:
            n = sum(len(v) for v in stats.values())
            best = max(max(np.mean(v) for v in stats.values()), 1e-12)
            i = max(range(len(self.subs)), key=lambda j: np.mean(stats[j]) / best
                    + self.c * math.sqrt(2 * math.log(n) / len(stats[j])))
        ctx.notes["meta_arm"] = i
        return self.subs[i].plan(ctx)


def build_extra(family: str, kv: dict, profile: CostProfile | None, name: str,
                profiles: dict | None = None) -> Planner:
    def need_profile():
        if profile is None:
            raise ValueError("%s needs @profile" % family)
        return profile

    if family == "rl":
        return RLPolicy(need_profile(), name, epochs=int(kv.get("epochs", 3)),
                        episodes=int(kv.get("episodes", 4)),
                        hidden=int(kv.get("hidden", 32)), history=int(kv.get("history", 4)))
    if family == "bpred":
        return BranchPredictor(need_profile(), name)
    if family == "meta":
        return Meta(need_profile(), name)
    k = int(kv.get("k", 64))
    if family == "critic":
        return Critic(name, k=k, b=int(kv.get("b", 8)), gamma=float(kv.get("gamma", 0.9)))
    if family == "contingency":
        return Contingency(name, k=k, b=int(kv.get("b", 8)), outcomes=int(kv.get("o", 8)))
    if family == "recycle":
        return Recycle(name, k=k, b=int(kv.get("b", 8)))
    if family == "phrase":
        return Phrase(name, k=k, b=int(kv.get("b", 8)), L=int(kv.get("L", 6)),
                      m=int(kv.get("m", 4)))
    raise ValueError("unknown planner family %r" % family)

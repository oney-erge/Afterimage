"""Mode R (replay) and mode E (emulate).

Replay: the committed text of any exact method equals the target's reference
text (its greedy text at T = 0, or its noise-coupled sample at T > 0, see
``models.gumbel_noise``), so a pass that starts at ``pos`` commits the longest
tree path equal to ``ref[pos:]`` plus one token from the target. No target
model runs.

Emulate: a resident target verifies the same tree with tree attention. Its
choice at every node (argmax, or noise-coupled sample) decides acceptance,
exactly as a live verifier would; the result is checked against the
reference and against replay.
"""
from __future__ import annotations

import dataclasses
import time

import numpy as np

from .models import choose, topk_rows
from .planners import Calibration, PlanContext, Planner
from .tree import ROOT, DraftTree


@dataclasses.dataclass
class Feedback:
    """What verification revealed after one pass, handed to ``Planner.observe``.

    ``labels[i]``: did tree node i carry the target's choice after its parent
    (True / False), or unknown (None). On the accepted path and at its children
    this follows from the reference; elsewhere it needs the target's choice at
    off-path nodes, which a real tree pass computes ("full" mode) and replay
    without a resident target does not ("path" mode)."""
    pos: int
    tree: DraftTree
    accepted: int
    committed: list[int]
    labels: list
    mode: str


class TargetFeedback:
    """Target choices at off-path nodes, from a resident target oracle."""

    def __init__(self, oracle, temperature: float = 0.0, seed: int = 0):
        self.oracle, self.temperature, self.seed = oracle, temperature, seed

    def choices(self, pos: int, paths: list) -> list[int]:
        return self.oracle.choices(pos, paths, self.temperature, self.seed)


def node_labels(tree: DraftTree, ref_from_pos, accepted: int, provider=None,
                pos: int = 0) -> tuple[list, str]:
    on_path, node = set(), ROOT
    for t in ref_from_pos[:accepted]:
        node = tree.child(node, t)
        on_path.add(node)
    labels: list = [None] * len(tree)
    need = []
    for i, (tok, par, d) in enumerate(zip(tree.tokens, tree.parents, tree.depths)):
        if par == ROOT or par in on_path:
            labels[i] = bool(d - 1 < len(ref_from_pos) and tok == ref_from_pos[d - 1]) \
                if d - 1 < len(ref_from_pos) else None
        elif provider is not None:
            need.append(par)
    if provider is not None and need:
        parents = list(dict.fromkeys(need))
        chosen = dict(zip(parents, provider.choices(pos, [tree.path(u) for u in parents])))
        for i, par in enumerate(tree.parents):
            if labels[i] is None and par in chosen and tree.depths[i] - 1 < len(ref_from_pos):
                labels[i] = tree.tokens[i] == chosen[par]
    return labels, ("full" if provider is not None else "path")


@dataclasses.dataclass
class PassRecord:
    method: str
    case_id: str
    task: str
    pos: int
    nodes: int
    depth: int
    max_width: int
    accepted: int
    committed: int
    draft_calls: list[int]
    planner_seconds: float
    oracle_seconds: float
    expected_tokens: float
    mode: str = "R"
    split: str = "eval"
    family: str = ""
    budget: int | None = None
    draft_sources: list[str] = dataclasses.field(default_factory=list)
    target_seconds: float | None = None  # measured (mode E) target pass time
    replay_accepted: int | None = None   # mode E: what replay predicts for this tree
    exact: bool | None = None            # mode E: committed == reference
    notes: dict = dataclasses.field(default_factory=dict)

    def to_json(self) -> dict:
        return dataclasses.asdict(self)


def _plan(planner: Planner, oracles, pos: int, history, catchup: int, case_id: str,
          feedback_mode: str = "path"):
    ctx = PlanContext(oracles, pos, history, catchup, case_id=case_id)
    ctx.feedback_mode = feedback_mode
    t0 = time.perf_counter()
    tree = planner.plan(ctx)
    wall = time.perf_counter() - t0
    return tree, ctx, max(0.0, wall - ctx.oracle_seconds)


def _record(planner, case_id, task, pos, tree, ctx, planner_s, accepted, committed,
            **extra) -> PassRecord:
    return PassRecord(
        method=planner.name, family=planner.name.split(":")[0].split("@")[0],
        budget=planner.budget, case_id=case_id, task=task, pos=pos, nodes=len(tree),
        depth=tree.max_depth,
        max_width=max((tree.width_at(d) for d in range(1, tree.max_depth + 1)), default=0),
        accepted=accepted, committed=committed, draft_calls=list(ctx.draft_calls),
        draft_sources=list(ctx.draft_sources), planner_seconds=planner_s,
        oracle_seconds=ctx.oracle_seconds, expected_tokens=tree.expected_tokens(),
        notes=dict(ctx.notes), **extra)


def _primary(oracles):
    return next(iter(oracles.values())) if isinstance(oracles, dict) else oracles


def replay_case(planner: Planner, oracles, case_id: str, task: str = "",
                max_tokens: int | None = None, split: str = "eval",
                feedback: TargetFeedback | None = None) -> list[PassRecord]:
    """``oracles``: one oracle or ``{source: oracle}`` (first = primary drafter).
    ``feedback``: resident target, for planners that learn from off-path verdicts."""
    ref = _primary(oracles).ref
    ref = ref if max_tokens is None else ref[:max_tokens]
    provider = feedback if planner.uses_feedback else None
    mode = "full" if provider is not None else "path"
    planner.reset(case_id)
    records: list[PassRecord] = []
    pos, catchup = 0, 1
    while pos < len(ref):
        tree, ctx, planner_s = _plan(planner, oracles, pos, records, catchup, case_id, mode)
        accepted = tree.accepted_length(ref[pos:])
        committed = min(accepted + 1, len(ref) - pos)
        records.append(_record(planner, case_id, task, pos, tree, ctx, planner_s,
                               accepted, committed, split=split))
        labels, _ = node_labels(tree, ref[pos:], accepted, provider, pos)
        planner.observe(ctx, Feedback(pos, tree, accepted, list(ref[pos:pos + committed]),
                                      labels, mode))
        pos += committed
        catchup = committed
    return records


def emulate_case(planner: Planner, oracles, target_oracle, case_id: str,
                 task: str = "", max_tokens: int | None = None,
                 temperature: float = 0.0, seed: int = 0) -> list[PassRecord]:
    """Speculative decoding with real tree verification by a resident target.

    ``target_oracle`` is a ModelOracle over the target model and the same prompt
    and reference, built with ``choice=(temperature, seed)`` when T > 0. Stops at
    the first pass whose committed tokens leave the reference (a numerical tie or
    a bug); that pass is recorded with ``exact=False`` and the logit gap.
    """
    if getattr(planner, "funnel", None):
        return emulate_funnel_case(planner, oracles, target_oracle, case_id, task,
                                   max_tokens, temperature, seed)
    ref = _primary(oracles).ref
    ref = ref if max_tokens is None else ref[:max_tokens]
    lm = target_oracle.lm
    planner.reset(case_id)
    records: list[PassRecord] = []
    pos, catchup = 0, 1
    while pos < len(ref):
        tree, ctx, planner_s = _plan(planner, oracles, pos, records, catchup, case_id, "full")
        t0 = time.perf_counter()
        rows, choice = [], []
        if len(tree):
            logits = lm.tree_logits(target_oracle.ctx, target_oracle.prompt_len + pos,
                                    tree.tokens, tree.parents, tree.depths)
            rows = topk_rows(logits, 4)
            # the token the target commits after node i is generation step pos + depth_i
            choice = [choose(logits[i], temperature, seed, pos + tree.depths[i])
                      for i in range(len(tree))]
        target_s = time.perf_counter() - t0
        root_row = target_oracle.root(pos)
        first = target_oracle.choice_at(pos) if temperature > 0 else root_row.argmax
        committed_tokens = [first]
        used_rows = [root_row]  # the target distribution behind each committed token
        node, accepted = ROOT, 0
        while True:
            child = tree.child(node, committed_tokens[-1])
            if child is None:
                break
            node, accepted = child, accepted + 1
            committed_tokens.append(choice[node])
            used_rows.append(rows[node])
        committed_tokens = committed_tokens[: len(ref) - pos]
        accepted = min(accepted, len(ref) - pos)
        exact = committed_tokens == list(ref[pos: pos + len(committed_tokens)])
        notes = {}
        if not exact:
            # How close was the reference token to the target's own choice? A gap of a
            # few BF16 ulps is a numerical tie between two computation orders (tree
            # pass vs incremental generation), not a verifier error.
            i = next(k for k, (a, b) in enumerate(zip(committed_tokens, ref[pos:])) if a != b)
            row = used_rows[i]
            hit = row.rank_of(ref[pos + i])
            notes["mismatch_offset"] = i
            notes["mismatch_logit_gap"] = (
                float(np.log(row.probs[0]) - np.log(row.probs[hit - 1])) if hit else None)
        records.append(_record(
            planner, case_id, task, pos, tree, ctx, planner_s,
            accepted=accepted, committed=len(committed_tokens), mode="E",
            target_seconds=target_s,
            replay_accepted=tree.accepted_length(ref[pos:]), exact=exact))
        records[-1].notes.update(notes)
        # every node's verdict is known: the target's choice after its parent (within
        # the answer; beyond its end nothing is recorded, as in replay)
        labels = [tree.tokens[i] == (first if par == ROOT else choice[par])
                  if tree.depths[i] - 1 < len(ref) - pos else None
                  for i, par in enumerate(tree.parents)]
        planner.observe(ctx, Feedback(pos, tree, accepted, committed_tokens, labels, "full"))
        if not exact:
            break
        pos += len(committed_tokens)
        catchup = len(committed_tokens)
    return records


def funnel_keep(tree: DraftTree, early_logp: list[float], keep: int) -> set[int]:
    """The ``keep`` nodes with the highest early path log-probability, ancestor-closed
    (a path's log-probability only falls along it, so parents sort first)."""
    lp = [0.0] * len(tree)
    for i, par in enumerate(tree.parents):
        lp[i] = early_logp[i] + (lp[par] if par != ROOT else 0.0)
    kept: set[int] = set()
    for i in sorted(range(len(tree)), key=lambda j: (-lp[j], tree.depths[j], j)):
        if len(kept) >= keep:
            break
        par = tree.parents[i]
        if par == ROOT or par in kept:
            kept.add(i)
    return kept


def emulate_funnel_case(planner: Planner, oracles, target_oracle, case_id: str,
                        task: str = "", max_tokens: int | None = None,
                        temperature: float = 0.0, seed: int = 0) -> list[PassRecord]:
    """Funnel verification (M28) with a resident target. The last committed token is
    fed again as the tree's root so that the target's own early view of the next token
    is available too. At decoder layer L (``planner.funnel`` = (keep, fraction)) the
    logit lens scores every node; only the best ``keep`` (ancestor-closed) continue,
    and acceptance is decided by the full-depth logits of those nodes alone. The other
    nodes' final logits are computed here but never used, exactly as if they had been
    dropped (kept nodes never attend to dropped ones). The pass is charged
    ``effective_nodes = (n * L + keep * (layers - L)) / layers``."""
    keep, frac = planner.funnel
    ref = _primary(oracles).ref
    ref = ref if max_tokens is None else ref[:max_tokens]
    lm = target_oracle.lm
    n_layers = lm.n_layers
    L = min(n_layers - 1, max(1, int(round(frac * n_layers))))
    full = target_oracle.prompt_ids + list(target_oracle.ref)
    planner.reset(case_id)
    records: list[PassRecord] = []
    pos, catchup = 0, 1
    while pos < len(ref):
        tree, ctx, planner_s = _plan(planner, oracles, pos, records, catchup, case_id, "full")
        P = target_oracle.prompt_len + pos
        tokens = [full[P - 1]] + list(tree.tokens)
        parents = [ROOT] + [0 if p == ROOT else p + 1 for p in tree.parents]
        depths = [1] + [d + 1 for d in tree.depths]
        t0 = time.perf_counter()
        final, lens = lm.tree_logits_lens(target_oracle.ctx, P - 1, tokens, parents,
                                          depths, L)
        target_s = time.perf_counter() - t0
        logp = lens.float().log_softmax(-1)
        early = [float(logp[parents[i + 1], tok]) for i, tok in enumerate(tree.tokens)]
        kept = funnel_keep(tree, early, keep) if len(tree) else set()
        first = choose(final[0], temperature, seed, pos)
        choice = {i: choose(final[i + 1], temperature, seed, pos + tree.depths[i])
                  for i in kept}
        committed, node, accepted = [first], ROOT, 0
        rows = [topk_rows(final[:1], 4)[0]]
        while True:
            child = tree.child(node, committed[-1])
            if child is None or child not in kept:
                break
            node, accepted = child, accepted + 1
            committed.append(choice[node])
            rows.append(topk_rows(final[node + 1:node + 2], 4)[0])
        committed = committed[: len(ref) - pos]
        accepted = min(accepted, len(ref) - pos)
        exact = committed == list(ref[pos: pos + len(committed)])
        notes = {"kept": len(kept), "funnel_layer": L, "layers": n_layers,
                 "effective_nodes": (len(tree) * L + len(kept) * (n_layers - L)) / n_layers}
        if not exact:
            i = next(k for k, (a, b) in enumerate(zip(committed, ref[pos:])) if a != b)
            hit = rows[i].rank_of(ref[pos + i])
            notes["mismatch_offset"] = i
            notes["mismatch_logit_gap"] = (
                float(np.log(rows[i].probs[0]) - np.log(rows[i].probs[hit - 1]))
                if hit else None)
        rec = _record(planner, case_id, task, pos, tree, ctx, planner_s, accepted=accepted,
                      committed=len(committed), mode="E", target_seconds=target_s,
                      replay_accepted=tree.accepted_length(ref[pos:]), exact=exact)
        rec.notes.update(notes)
        records.append(rec)
        labels = [(tree.tokens[i] == (first if par == ROOT else choice[par]))
                  if i in kept and (par == ROOT or par in kept)
                  and tree.depths[i] - 1 < len(ref) - pos else None
                  for i, par in enumerate(tree.parents)]
        planner.observe(ctx, Feedback(pos, tree, accepted, committed, labels, "full"))
        if not exact:
            break
        pos += len(committed)
        catchup = len(committed)
    return records


def calibration_from_oracles(oracles, topk: int) -> Calibration:
    """Positional acceptance statistics along the reference path (root nodes)."""
    ranks, top1 = [], []
    for oracle in oracles:
        oracle = _primary(oracle)
        for pos in range(len(oracle.ref)):
            row = oracle.root(pos)
            ranks.append(row.rank_of(oracle.ref[pos]))
            top1.append(float(row.probs[0]) if len(row.probs) else 0.0)
    return Calibration(ranks=ranks, top1_probs=top1, topk=topk)

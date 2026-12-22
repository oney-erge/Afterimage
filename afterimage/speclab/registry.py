"""Every method the bench runs, in priority order (most important first).

Priority = importance as a contribution, using the novelty tiers fixed before
any result (A: headline candidate, B: supporting, C: baseline / support only)
and what each method needs to be worth testing. Baselines from the
literature run in every campaign regardless of priority; they are what the
methods must beat.

``specs(profiles, n_sources, smoke)`` returns the method strings a campaign
runs for that row. ``profiles`` are the cost profiles that profile-specific
methods are tuned for (``name@profile``).
"""
from __future__ import annotations

import dataclasses
from typing import Callable


@dataclasses.dataclass(frozen=True)
class Entry:
    rank: int
    mid: str
    tier: str
    title: str
    specs: Callable[[list[str], int, bool], list[str]]
    needs: str = ""
    analysis: str = ""
    # bigger learned variants, run when the plan has a training-only prompt set
    big: Callable[[list[str], int], list[str]] | None = None


# The paper's core (PLAN.md): not tree planners, so they have no replay specs. M26 is
# the co-design optimizer (codesign.py), M27 the bit-split residency drafter inside it
# (hibits.py; quick-check cells q8b-hi*).
CORE: list[Entry] = [
    Entry(0, "M26", "A", "Co-design: drafter, tree budget and weight placement chosen together "
          "under one GPU-memory budget, placement re-planned for the tree pass",
          lambda P, n, smoke: [], needs="H19 sweep(s) + quick-check cells",
          analysis="scripts/speclab.py codesign"),
    Entry(0, "M27", "B", "Bit-split residency: the target's own high bits stay on the GPU and "
          "draft; the pass streams only the low bits (part of M26)",
          lambda P, n, smoke: [], needs="drafter source hibits:MODEL,m=M",
          analysis="quick-check cells q8b-hi2/q8b-hi3; scripts/speclab.py codesign"),
]


def _each(fmt: str) -> Callable:
    return lambda P, n, smoke: [fmt % p for p in P]


def _belief(*variants: str, sm: tuple[str, ...] | None = None) -> Callable:
    def build(P, n, smoke):
        out = []
        for v in (sm if smoke and sm else variants):
            out += [v % p for p in P] if "%s" in v else [v]
        return out
    return build


METHODS: list[Entry] = [
    Entry(1, "M18", "A", "BeliefSpec: Kalman belief + scenario tree + information probes + "
          "average-reward sizing, all drafters fused (the full closed-loop planner)",
          _belief("beliefspec@%s", sm=("beliefspec:k=48,sims=16@%s",)),
          needs="training; target feedback (full) when the target is resident"),
    Entry(2, "M09", "A", "Average-reward (Dinkelbach) sizing across passes; per-pass ratio "
          "sizing (CAST / TreeSpark style) as its control",
          _belief("belief:size=avg@%s", "belief:size=ratio@%s"), needs="training"),
    Entry(3, "M08", "A", "Information probes (dual control / active sensing): verify some "
          "nodes for what their verdict teaches the belief",
          _belief("belief:probe=0.5", "belief:probe=2", sm=("belief:k=32,probe=1",)),
          needs="training; full feedback strongly preferred"),
    Entry(4, "M24", "A", "Value-guided search (A* / AlphaZero-style learned value) under a "
          "draft-call budget; SpecExec with the same budget as its control",
          _belief("belief:tree=astar,calls=4", "specexec:k=64,b=8,calls=4",
                  sm=("belief:k=32,tree=astar,calls=3", "specexec:k=32,b=4,calls=3")),
          needs="training (acceptance + value models)",
          big=lambda P, n: ["belief:tree=astar,calls=4,value=mlp,hidden=128"]),
    Entry(5, "M10", "A", "Belief-sampled Monte Carlo search, lazily expanded (POMCP-style "
          "particles)", _belief("belief:tree=mcts", sm=("belief:k=32,tree=mcts,sims=16",)),
          needs="training"),
    Entry(6, "M05", "B", "Posterior tree from an online Kalman belief (the sensor layer of "
          "1-5); ablation rungs: draft prior only (= SpecExec ranking), + online belief, "
          "learned prior, all drafters",
          _belief("belief:online=0", "belief", "belief:learn=path", "belief:model=logreg",
                  "belief:src=all",
                  sm=("belief:k=32,online=0", "belief:k=32", "belief:k=32,learn=path",
                      "belief:k=32,model=logreg", "belief:k=32,src=all")),
          big=lambda P, n: ["belief:model=mlp,hidden=128"]),
    Entry(7, "M23", "B", "Recurrent RL policy (GRU) over budgets, multi-pass average-reward "
          "return, trained in the replay simulator",
          lambda P, n, smoke: [("rl:epochs=1,episodes=2@%s" if smoke else "rl@%s") % p
                               for p in P], needs="RL training on calibration prompts",
          big=lambda P, n: ["rl:hidden=128,history=8,epochs=8,episodes=6@%s" % p
                            for p in P]),
    Entry(8, "M06", "B", "DESPOT-style scenario tree from belief-sampled futures",
          _belief("belief:tree=scenario", sm=("belief:k=32,tree=scenario,sims=16",)),
          needs="training"),
    Entry(9, "M04", "B", "Persistent hidden disagreement regimes (gate G4a/G4b: HMM vs "
          "memoryless vs cheap features), plus the Kalman process noise in the belief",
          lambda P, n, smoke: [], analysis="scripts/speclab_analyze.py regimes"),
    Entry(10, "M13", "B", "Chance-constrained tree: protect P(accepted >= 2)",
          _belief("belief:risk=chance2", sm=("belief:k=32,risk=chance2",)), needs="training"),
    Entry(11, "M14", "A", "Risk-averse tree (log utility of accepted length); low value at "
          "batch 1, so ranked after the B methods it builds on",
          _belief("belief:risk=log", sm=("belief:k=32,risk=log",)), needs="training"),
    Entry(12, "M19", "B", "Online fixed-share mixture of drafters (weather-ensemble / "
          "context-mixing idea)",
          lambda P, n, smoke: ["mix:k=64"] if n > 1 else []),
    Entry(13, "M21", "B", "Branch-predictor (TAGE-like) history tables choose the budget",
          _each("bpred@%s")),
    Entry(14, "M20", "C", "Learned ranker (C2T / TreeSpark class): one source, and across "
          "drafters", lambda P, n, smoke: ["ranker:k=64,src=primary",
                                           "ranker:k=64,model=mlp,src=primary"]
          + (["ranker:k=64", "ranker:k=64,model=mlp"] if n > 1 else []), needs="training",
          big=lambda P, n: ["ranker:k=64,model=mlp,hidden=128,src=primary"]
          + (["ranker:k=64,model=mlp,hidden=128"] if n > 1 else [])),
    Entry(15, "M07", "C", "Structured critic: learned per-node width from the predicted rank "
          "of the target token", lambda P, n, smoke: ["critic:k=64"], needs="training"),
    Entry(16, "M25", "C", "Contingency pre-drafting of the next pass during this one (SSD / "
          "HeadStart idea)", lambda P, n, smoke: ["contingency:k=64"]),
    Entry(17, "M16", "C", "Planner cost from measured pass time (cost-aware, Sequoia-hw)",
          _belief("cost-aware:b=16@%s", "sequoia-hw@%s")),
    Entry(18, "M12", "C", "Tree recycling across passes (Token Recycling idea)",
          lambda P, n, smoke: ["recycle:k=64"]),
    Entry(19, "M15", "C", "Phrase extension of leaves (Ouroboros idea)",
          lambda P, n, smoke: ["phrase:k=64"]),
    Entry(20, "M03", "C", "Complementary scout: union of drafters at equal budget, and "
          "conditional rescue recall (H21)",
          lambda P, n, smoke: ["union:k=64"] if n > 1 else [],
          analysis="scripts/speclab_analyze.py rescue"),
    Entry(21, "M01", "C", "Verification-cost knee (gate G1, H19)", lambda P, n, smoke: [],
          analysis="scripts/speclab_analyze.py knee; scripts/run_h19_candidate_sweep.py"),
    Entry(22, "M11", "C", "Meta-controller: UCB over whole strategies (BanditSpec idea)",
          _each("meta@%s")),
    Entry(23, "M28", "B", "Funnel verification: the target's own middle-layer view (logit "
          "lens) drops weak tree nodes mid-pass, so a pass can start wider; pays only past "
          "the knee (park until gate G1)", lambda P, n, smoke: [],
          needs="resident target (emulation) or live engine support",
          analysis="requested for resident-target emulation: funnel:k=256,keep=64,"
                   "layer=0.5 against specexec:k=256,b=32 and specexec:k=64,b=8"),
]

FUNNEL_EMULATE = ["funnel:k=256,keep=64,layer=0.5", "funnel:k=256,keep=64,layer=0.25",
                  "specexec:k=256,b=32"]

BASELINES_SMOKE = ["ar", "chain:k=8", "kary:w=2-2-1-1-1-1-1-1", "sequoia:n=32,d=10",
                   "specexec:k=32,b=4", "opt-tree:n=32"]


def baselines(P: list[str], smoke: bool = False) -> list[str]:
    """Published methods every campaign compares against (M02: tree vs chain)."""
    if smoke:
        return BASELINES_SMOKE + ["bandit-budget@%s" % p for p in P]
    out = ["ar", "chain:k=4", "chain:k=8", "chain:k=16", "chain-conf:t=0.3,kmax=16",
           "kary:w=2-2-1-1-1-1-1-1", "kary:w=4-2-2-1-1-1-1-1", "opt-tree:n=64"]
    for n, d in ((16, 8), (32, 10), (64, 12), (128, 14)):
        out += ["sequoia:n=%d,d=%d" % (n, d), "specexec:k=%d,b=%d" % (n, max(4, n // 8))]
    return out + ["bandit-budget@%s" % p for p in P]


def campaign_methods(P: list[str], n_sources: int, smoke: bool = False,
                     big: bool = False) -> list[str]:
    """``big``: add the bigger learned variants (when the plan trains on a separate,
    larger prompt set)."""
    out = baselines(P, smoke)
    for e in METHODS:
        out += e.specs(P, n_sources, smoke)
        if big and e.big is not None:
            out += e.big(P, n_sources)
    return list(dict.fromkeys(out))


BUDGETS = (256, 512, 1024)


def budget_methods(P: list[str], n_sources: int, budgets=BUDGETS) -> list[str]:
    """Quick-check follow-up 0g (DECISION_RULES.md section 11): every method that picks
    the tree's nodes, at larger node budgets, each with SpecExec at the same budget as its
    control. On the streamed 14B a pass costs the same up to 1024 tokens, so comparing a
    64-node method with an 846-node baseline measured the budget, not the method."""
    out = ["ar", "chain:k=8"] + ["cost-aware:b=16@%s" % p for p in P] + \
        ["sequoia-hw@%s" % p for p in P]
    for k in budgets:
        b = k // 8
        out += ["specexec:k=%d,b=%d" % (k, b),
                "belief:k=%d,b=%d,online=0" % (k, b), "belief:k=%d,b=%d" % (k, b),
                "belief:k=%d,b=%d,learn=path" % (k, b), "belief:k=%d,b=%d,probe=2" % (k, b),
                "belief:k=%d,b=%d,risk=log" % (k, b),
                "ranker:k=%d,b=%d,src=primary" % (k, b),
                "ranker:k=%d,b=%d,model=mlp,src=primary" % (k, b),
                "critic:k=%d,b=%d" % (k, b), "recycle:k=%d,b=%d" % (k, b),
                "phrase:k=%d,b=%d" % (k, b), "contingency:k=%d,b=%d" % (k, b)]
        out += ["belief:k=%d,b=%d,size=avg@%s" % (k, b, p) for p in P]
        out += ["beliefspec:k=%d@%s" % (k, p) for p in P]
        if n_sources > 1:
            out += ["belief:k=%d,b=%d,src=all" % (k, b), "mix:k=%d,b=%d" % (k, b),
                    "ranker:k=%d,b=%d" % (k, b), "ranker:k=%d,b=%d,model=mlp" % (k, b),
                    "union:k=%d,b=%d" % (k, b)]
    return list(dict.fromkeys(out))


def long_methods(P: list[str], n_sources: int) -> list[str]:
    """Quick-check follow-up 0h: answers up to 512 tokens. The published baselines at every
    budget, and the methods 0g left promising or unclear on the 1.7B drafter, each at the
    budget 0g chose for it (POC_VERDICTS.md, 2026-12-06 19:46). With more than one source,
    also the multi-drafter methods 0g left unclear."""
    out = ["ar", "chain:k=8", "specexec:k=64,b=8", "specexec:k=256,b=32",
           "specexec:k=512,b=64", "specexec:k=1024,b=128"] + \
        ["cost-aware:b=16@%s" % p for p in P] + ["sequoia-hw@%s" % p for p in P]
    out += ["belief:k=512,b=64", "belief:k=1024,b=128,learn=path",
            "belief:k=512,b=64,probe=2", "belief:k=512,b=64,risk=log",
            "ranker:k=512,b=64,model=mlp,src=primary", "contingency:k=512,b=64",
            "phrase:k=512,b=64"]
    out += ["belief:k=512,b=64,size=avg@%s" % p for p in P]
    if n_sources > 1:
        out += ["ranker:k=1024,b=128,model=mlp", "ranker:k=1024,b=128", "union:k=1024,b=128"]
    return list(dict.fromkeys(out))


def decisive_methods(P: list[str], n_sources: int, core: bool = False) -> list[str]:
    """The decisive test (PLAN.md, 2026-12-07): each drafter's acceptance curve (SpecExec
    at every budget from 32 to 1024 nodes, the curve co-design needs), the published
    cost-aware choice, all on one drafter.

    ``core`` keeps only the planners that can be chosen: on the calibration prompts of the
    strongest drafter (the 14B's own 3 high bits) and the weakest (the 1.7B), chain:k=8 and
    SpecExec at 32-128 nodes lose to the large trees by 15-185 %, and a weaker drafter
    favours larger trees still (DECISION_RULES.md section 12, addendum 2)."""
    ks = (256, 512, 1024) if core else (32, 64, 128, 256, 512, 1024)
    out = ["ar"] + ([] if core else ["chain:k=8"]) + ["specexec:k=%d,b=%d" % (k, k // 8)
                                                      for k in ks]
    out += ["cost-aware:b=16@%s" % p for p in P]
    # (the belief planners are not part of the decisive rule, which compares published
    # planners; they were dropped 2026-12-07 to halve the cells' time)
    return list(dict.fromkeys(out))


def _kv(method: str) -> tuple[str, dict]:
    base = method.split("@", 1)[0]
    family = base.split(":", 1)[0]
    kv = dict(x.split("=", 1) for x in base.split(":", 1)[1].split(",")) if ":" in base else {}
    return family, kv


def classify(method: str) -> tuple[int, str, str]:
    """(priority rank, method id, tier) of a method string; baselines rank 0."""
    family, kv = _kv(method)
    if family == "beliefspec":
        return 1, "M18", "A"
    if family == "belief":
        if kv.get("size") in ("avg", "ratio"):
            return 2, "M09", "A"
        if float(kv.get("probe", 0)) > 0:
            return 3, "M08", "A"
        tree = kv.get("tree", "bestfirst")
        if tree == "astar":
            return 4, "M24", "A"
        if tree == "mcts":
            return 5, "M10", "A"
        if tree == "scenario":
            return 8, "M06", "B"
        if kv.get("risk", "").startswith("chance"):
            return 10, "M13", "B"
        if kv.get("risk") == "log":
            return 11, "M14", "A"
        return 6, "M05", "B"
    if family == "specexec" and "calls" in kv:
        return 4, "M24", "A"
    table = {"rl": (7, "M23", "B"), "mix": (12, "M19", "B"), "bpred": (13, "M21", "B"),
             "ranker": (14, "M20", "C"), "critic": (15, "M07", "C"),
             "contingency": (16, "M25", "C"), "cost-aware": (17, "M16", "C"),
             "sequoia-hw": (17, "M16", "C"), "recycle": (18, "M12", "C"),
             "phrase": (19, "M15", "C"), "union": (20, "M03", "C"), "meta": (22, "M11", "C"),
             "funnel": (23, "M28", "B")}
    return table.get(family, (0, "base", "-"))


# ------------------------------------------------------------------ screen -> confirm

def core_baselines(P: list[str]) -> list[str]:
    """The literature methods a confirmation always includes (the strongest from the
    screen: SpecExec at three budgets, Sequoia, cost-aware, Sequoia-hw)."""
    out = ["ar", "chain:k=8", "chain:k=16", "kary:w=2-2-1-1-1-1-1-1", "sequoia:n=64,d=12",
           "specexec:k=32,b=4", "specexec:k=64,b=8", "specexec:k=128,b=16"]
    for p in P:
        out += ["cost-aware:b=16@%s" % p, "sequoia-hw@%s" % p]
    return out


LADDER = ["belief:online=0", "belief", "belief:learn=path", "belief:model=logreg",
          "belief:src=all"]


def confirm_methods(P: list[str], n_sources: int, selected: list[str]) -> list[str]:
    """Core baselines + the belief ablation ladder (publish gate P5) + the methods the
    screen selected. Methods tied to a profile this cell lacks are dropped later."""
    ladder = [m for m in LADDER if n_sources > 1 or "src=all" not in m]
    return list(dict.fromkeys(core_baselines(P) + ladder + list(selected)))


def is_prior_art(method: str) -> bool:
    """Published methods (and their direct reproductions) the new ones must beat."""
    rank, mid, _ = classify(method)
    family = method.split(":", 1)[0].split("@", 1)[0]
    # SpecExec with a draft-call cap is the published method under M24's budget
    return rank == 0 or mid == "M16" or family == "specexec"

"""Gym-style environment over the replay simulator, for learned (RL) speculation policies.

One step = one target pass. The agent picks an action (an index into a list of
planners, e.g. SpecExec at several budgets, or any parameterised tree builder);
the environment builds that tree for the current position, scores it exactly
against the reference text, advances, and returns:

* observation: see ``observation`` (no information about the future text);
* reward: committed tokens per predicted second under a cost profile (default),
  or committed tokens minus ``lam`` x seconds.

Because replay is exact and the target never runs, a policy can be trained on
thousands of prompts using only draft-model work: the expensive part of RL for
speculation (environment interaction) becomes cheap. Policies whose state is
a recurrent summary of this history are the "belief" policies of M23.
"""
from __future__ import annotations

import math

import numpy as np

from .cost import CostProfile
from .metrics import pass_seconds
from .replay import _plan, _record


def observation_size(history: int) -> int:
    return 3 * history + 3


def observation(records: list, root_row, pos: int, history: int = 4) -> np.ndarray:
    """What a policy may see before a pass: the last ``history`` passes (accepted,
    committed, tree size), the primary drafter's view of the next token (top-1
    probability, entropy) and how far into the answer it is (capped; the answer's
    total length is not observable)."""
    obs = np.zeros(observation_size(history))
    for i, rec in enumerate(records[-history:][::-1]):
        obs[3 * i: 3 * i + 3] = [rec.accepted / 16.0, rec.committed / 16.0,
                                 math.log1p(rec.nodes) / math.log(1025)]
    if root_row is not None and len(root_row.probs):
        p = root_row.probs / max(root_row.probs.sum(), 1e-12)
        obs[-3] = float(root_row.probs[0])
        obs[-2] = float(-(p * np.log(np.maximum(p, 1e-12))).sum())
    obs[-1] = min(pos, 512) / 512.0
    return obs


class SpecEnv:
    def __init__(self, oracle_factory, cases: list, actions: list, profile: CostProfile,
                 history: int = 4, reward: str = "rate", lam: float = 1.0, seed: int = 0):
        """``oracle_factory(case) -> oracle or {source: oracle}``; ``cases`` are any
        objects with ``case_id``; ``actions`` are fitted planners."""
        self.factory = oracle_factory
        self.cases = list(cases)
        self.actions = list(actions)
        self.profile = profile
        self.history = history
        self.reward_kind = reward
        self.lam = lam
        self.rng = np.random.default_rng(seed)
        self.oracles = None
        self.case = None

    @property
    def observation_size(self) -> int:
        return observation_size(self.history)

    def _primary(self):
        return next(iter(self.oracles.values())) if isinstance(self.oracles, dict)             else self.oracles

    def _observe(self) -> np.ndarray:
        ref = self._primary().ref
        row = self._primary().root(self.pos) if self.pos < len(ref) else None
        return observation(self.records, row, self.pos, self.history)

    def reset(self, case_index: int | None = None) -> np.ndarray:
        if self.oracles is not None:
            self._release()
        idx = int(self.rng.integers(len(self.cases))) if case_index is None else case_index
        self.case = self.cases[idx]
        self.oracles = self.factory(self.case)
        self.pos, self.catchup, self.records = 0, 1, []
        return self._observe()

    def step(self, action: int):
        planner = self.actions[action]
        ref = self._primary().ref
        tree, ctx, planner_s = _plan(planner, self.oracles, self.pos, self.records,
                                     self.catchup, self.case.case_id, "path")
        accepted = tree.accepted_length(ref[self.pos:])
        committed = min(accepted + 1, len(ref) - self.pos)
        rec = _record(planner, self.case.case_id, "", self.pos, tree, ctx, planner_s,
                      accepted, committed)
        self.records.append(rec)
        seconds = sum(pass_seconds(rec.to_json(), self.profile))
        reward = (committed / seconds if self.reward_kind == "rate"
                  else committed - self.lam * seconds)
        self.pos += committed
        self.catchup = committed
        done = self.pos >= len(ref)
        info = {"committed": committed, "accepted": accepted, "nodes": len(tree),
                "seconds": seconds, "action": planner.name}
        return self._observe(), reward, done, info

    def _release(self):
        olist = self.oracles.values() if isinstance(self.oracles, dict) else [self.oracles]
        for o in olist:
            o.release()
        self.oracles = None

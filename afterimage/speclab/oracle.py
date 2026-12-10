"""Memoised next-token oracles over one prompt and its reference continuation.

A planner never calls a model directly. It asks an oracle for the top-k
next-token candidates after a path of tree tokens, where the context is
``prompt + reference[:pos]``. ``ModelOracle`` answers with a real model via
tree attention and memoises answers by ``(pos, path)``, so methods replayed
on the same prompt share the model work. Cost accounting is separate: what a
method *would* have paid for its draft calls is recorded by the planning
context, not by how much the memo saved.

Every oracle has the same interface (``ref``, ``root``, ``expand``,
``release``), so a planner can mix several sources: draft models of
different sizes, an n-gram (prompt-lookup) source, or synthetic ones.
"""
from __future__ import annotations

import collections
import hashlib
import time

import numpy as np

from .models import CausalLM, TopK, choose
from .tree import DraftTree

Path = tuple[int, ...]
EMPTY = TopK(tokens=np.zeros(0, dtype=np.int64), probs=np.zeros(0, dtype=np.float64))


class ModelOracle:
    def __init__(self, lm: CausalLM, prompt_ids: list[int], ref_ids: list[int],
                 choice: tuple[float, int] | None = None):
        self.lm = lm
        self.prompt_ids = list(prompt_ids)
        self.prompt_len = len(prompt_ids)
        self.ref = list(ref_ids)
        self.ctx = lm.prefill(list(prompt_ids) + self.ref, self.prompt_len, choice=choice)
        self.memo: dict[tuple[int, Path], TopK] = {}
        self.choice_memo: dict[tuple[int, Path], int] = {}
        self.seconds = 0.0

    def root(self, pos: int) -> TopK:
        """Distribution of the token after ``prompt + ref[:pos]``."""
        return self.ctx.position_topk[self.prompt_len + pos - 1]

    def choice_at(self, pos: int) -> int:
        """The token this model commits after ``prompt + ref[:pos]`` (needs ``choice``)."""
        return self.ctx.position_choice[self.prompt_len + pos - 1]

    def expand(self, pos: int, paths: list[Path]) -> list[TopK]:
        need = [p for p in dict.fromkeys(paths) if p and (pos, p) not in self.memo]
        if need:
            t0 = time.perf_counter()
            tree = DraftTree()
            for p in need:
                tree.add_path(p)
            rows = self.lm.tree_topk(self.ctx, self.prompt_len + pos,
                                     tree.tokens, tree.parents, tree.depths)
            for i, row in enumerate(rows):
                self.memo[(pos, tree.path(i))] = row
            self.seconds += time.perf_counter() - t0
        return [self.root(pos) if not p else self.memo[(pos, p)] for p in paths]

    def choices(self, pos: int, paths: list[Path], temperature: float = 0.0,
                seed: int = 0) -> list[int]:
        """The token this model commits after ``prompt + ref[:pos] + path`` for each path
        (argmax, or the noise-coupled sample of ``models.choose``), one tree pass for
        the paths not seen yet."""
        need = [p for p in dict.fromkeys(paths) if p and (pos, p) not in self.choice_memo]
        if need:
            t0 = time.perf_counter()
            tree = DraftTree()
            for p in need:
                tree.add_path(p)
            logits = self.lm.tree_logits(self.ctx, self.prompt_len + pos,
                                         tree.tokens, tree.parents, tree.depths)
            for i in range(len(tree)):
                self.choice_memo[(pos, tree.path(i))] = choose(
                    logits[i], temperature, seed, pos + tree.depths[i])
            self.seconds += time.perf_counter() - t0
        out = []
        for p in paths:
            if p:
                out.append(self.choice_memo[(pos, p)])
            elif temperature > 0:
                out.append(self.choice_at(pos))
            else:
                out.append(self.root(pos).argmax)
        return out

    def release(self) -> None:
        self.ctx = None
        self.memo.clear()
        self.choice_memo.clear()


class LiveModelOracle(ModelOracle):
    """Draft from the prompt and only the tokens the verifier has committed."""

    def __init__(self, lm: CausalLM, prompt_ids: list[int]):
        self.lm = lm
        self.prompt_ids = list(prompt_ids)
        self.prompt_len = len(prompt_ids)
        self.ref: list[int] = []
        self.ctx = None
        self.memo = {}
        self.choice_memo = {}
        self.seconds = 0.0

    def commit(self, tokens: list[int]) -> None:
        self.ref.extend(tokens)
        self.memo.clear()
        self.choice_memo.clear()

    def _advance(self, pos: int) -> None:
        if not 0 <= pos <= len(self.ref):
            raise ValueError("requested draft position beyond the committed prefix")
        if self.ctx is None:
            self.ctx = self.lm.prefill(self.prompt_ids, self.prompt_len)
        cached = self.ctx.length - self.prompt_len
        if cached < pos:
            self.end_tree()
            self.lm.extend_prefill(self.ctx, self.ref[cached:pos])

    def root(self, pos: int) -> TopK:
        self._advance(pos)
        return super().root(pos)

    def expand(self, pos: int, paths: list[Path]) -> list[TopK]:
        """As ModelOracle.expand, but the tree's KV is kept between draft steps
        (CausalLM.tree_topk_cached): each step feeds only its new nodes."""
        self._advance(pos)
        cached = getattr(self.lm, "tree_topk_cached", None)
        if cached is None:
            return super().expand(pos, paths)
        need = [p for p in dict.fromkeys(paths) if p and (pos, p) not in self.memo]
        if need:
            t0 = time.perf_counter()
            for q, row in cached(self.ctx, self.prompt_len + pos, need).items():
                self.memo[(pos, q)] = row
            self.seconds += time.perf_counter() - t0
        return [self.root(pos) if not p else self.memo[(pos, p)] for p in paths]

    def end_tree(self) -> None:
        """Free the drafted tree's KV (call once the tree is planned)."""
        if self.ctx is not None and hasattr(self.lm, "end_tree"):
            self.lm.end_tree(self.ctx)

    def release(self) -> None:
        self.end_tree()
        super().release()


class NgramOracle:
    """Model-free source: continue the longest suffix seen earlier in the context.

    Prompt-lookup / n-gram drafting (Saxena 2023; REST-style). For the context
    ``prompt + ref[:pos] + path`` it finds the longest suffix (n_max down to 1
    tokens) that occurred earlier and proposes the tokens that followed it,
    with probability proportional to their counts, scaled by a confidence that
    grows with the matched length. Empty when nothing matches. Costs no GPU time.
    """

    def __init__(self, prompt_ids: list[int], ref_ids: list[int], n_max: int = 4, k: int = 8):
        self.prompt = list(prompt_ids)
        self.ref = list(ref_ids)
        self.full = self.prompt + self.ref
        self.n_max = n_max
        self.k = k
        # n -> suffix -> sorted start indexes in prompt + ref (built once per prompt)
        self.index: dict[int, dict[tuple, list[int]]] = {n: collections.defaultdict(list)
                                                         for n in range(1, n_max + 1)}
        for n in range(1, n_max + 1):
            for i in range(len(self.full) - n):
                self.index[n][tuple(self.full[i:i + n])].append(i)

    def _row(self, L: int, path: tuple) -> TopK:
        """Context = full[:L] + path."""
        ctx_tail = self.full[max(0, L - self.n_max):L] + list(path)
        for n in range(min(self.n_max, L + len(path) - 1), 0, -1):
            suffix = tuple(ctx_tail[-n:])
            follows: collections.Counter = collections.Counter()
            # occurrences fully inside full[:L] whose next token is also inside it
            for i in self.index[n].get(suffix, ()):
                if i + n >= L:
                    break
                follows[self.full[i + n]] += 1
            # occurrences overlapping the path (short tail, brute force)
            tail_start = len(ctx_tail) - len(path) - n
            for j in range(max(0, tail_start), len(ctx_tail) - n):
                if tuple(ctx_tail[j:j + n]) == suffix and j + n < len(ctx_tail):
                    if j + n >= len(ctx_tail) - len(path):
                        follows[ctx_tail[j + n]] += 1
            if follows:
                total = sum(follows.values())
                conf = n / (n + 1.0)
                items = follows.most_common(self.k)
                return TopK(tokens=np.array([t for t, _ in items], dtype=np.int64),
                            probs=np.array([conf * c / total for _, c in items]))
        return EMPTY

    def root(self, pos: int) -> TopK:
        return self._row(len(self.prompt) + pos, ())

    def expand(self, pos: int, paths: list[Path]) -> list[TopK]:
        return [self._row(len(self.prompt) + pos, tuple(p)) for p in paths]

    def release(self) -> None:
        pass


class LiveNgramOracle(NgramOracle):
    def __init__(self, prompt_ids: list[int]):
        super().__init__(prompt_ids, [])

    def commit(self, tokens: list[int]) -> None:
        previous = len(self.full)
        self.full.extend(tokens)
        self.ref.extend(tokens)
        for n, index in self.index.items():
            for i in range(max(0, previous - n + 1), len(self.full) - n + 1):
                index[tuple(self.full[i:i + n])].append(i)


class SyntheticOracle:
    """Deterministic fake distributions for planner tests and dry runs.

    On the reference path the next reference token sits at rank 1 with
    probability ``p_top1``, otherwise at a lower rank or outside the top-k.
    Off the reference path all candidates are arbitrary.
    """

    def __init__(self, ref: list[int], vocab: int = 64, k: int = 8,
                 p_top1: float = 0.7, seed: int = 0):
        self.ref = list(ref)
        self.vocab = vocab
        self.k = k
        self.p_top1 = p_top1
        self.seed = seed
        self.calls = 0

    def _rng(self, pos: int, path: Path) -> np.random.Generator:
        key = repr((self.seed, pos, path)).encode()
        return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))

    def _row(self, pos: int, path: Path) -> TopK:
        rng = self._rng(pos, path)
        probs = np.sort(rng.dirichlet(np.full(self.k + 1, 0.6)))[::-1][: self.k]
        tokens = rng.choice(self.vocab, size=self.k, replace=False)
        at = pos + len(path)
        on_ref = tuple(self.ref[pos:at]) == tuple(path) and at < len(self.ref)
        if on_ref:
            target = self.ref[at]
            tokens = np.array([t for t in tokens if t != target][: self.k - 1])
            u = rng.random()
            if u < self.p_top1:
                rank = 0
            elif u < self.p_top1 + (1 - self.p_top1) * 0.6:
                rank = int(rng.integers(1, self.k))
            else:
                rank = None
            if rank is not None:
                tokens = np.insert(tokens, rank, target)
            else:
                filler = next(t for t in range(self.vocab) if t != target and t not in tokens)
                tokens = np.append(tokens, filler)
        return TopK(tokens=tokens.astype(np.int64), probs=probs.astype(np.float64))

    def root(self, pos: int) -> TopK:
        return self._row(pos, ())

    def expand(self, pos: int, paths: list[Path]) -> list[TopK]:
        self.calls += 1
        return [self._row(pos, p) for p in paths]

    def release(self) -> None:
        pass

"""Hugging Face causal LM wrapper with tree-attention evaluation.

One primitive, :meth:`CausalLM.tree_topk`, serves both sides of the bench:
the draft model expanding candidate nodes and the target model verifying a
tree. It runs a set of tree nodes against a KV cache built once over
``prompt + reference`` and makes only the first ``prefix_len`` cached
positions visible, so any committed prefix of the reference can be used as
the context without copying or recomputing the cache. Tree tokens get
position ids ``prefix_len + depth - 1``, see only the visible prefix and their
own ancestors, and are cropped from the cache afterwards.

Correctness of this masking is not assumed: tests/test_speclab_models.py
compares every tree node's logits with a plain sequential forward of that
node's path.
"""
from __future__ import annotations

import dataclasses
import functools
import time

import numpy as np
import torch

from .tree import ROOT


@dataclasses.dataclass
class TopK:
    """Top-k next-token candidates of one distribution, probabilities descending."""
    tokens: np.ndarray  # int64 [k]
    probs: np.ndarray   # float64 [k]

    @property
    def argmax(self) -> int:
        return int(self.tokens[0])

    def rank_of(self, token: int) -> int | None:
        """1-based rank of ``token`` among the stored candidates, else None."""
        hits = np.nonzero(self.tokens == token)[0]
        return int(hits[0]) + 1 if hits.size else None


def topk_rows(logits: torch.Tensor, k: int, temperature: float = 1.0) -> list[TopK]:
    """Softmax each row in float32 and keep its top-k."""
    x = logits.float()
    if temperature != 1.0:
        x = x / temperature
    probs = torch.softmax(x, dim=-1)
    k = min(k, probs.shape[-1])
    values, ids = torch.topk(probs, k, dim=-1)
    values = values.double().cpu().numpy()
    ids = ids.cpu().numpy()
    return [TopK(tokens=ids[i], probs=values[i]) for i in range(ids.shape[0])]


@functools.lru_cache(maxsize=64)
def gumbel_noise(seed: int, step: int, vocab: int) -> torch.Tensor:
    """Gumbel(0, 1) noise for generation step ``step`` (0-based) of one prompt.

    Sampling with temperature T is done as argmax(logits / T + g_step). Fixing
    g per step makes the target's sampled continuation deterministic, so
    replay works at T > 0 exactly as at T = 0, and verification "sample the
    target, then match a tree node" (SpecExec, SpecInfer's naive sampler) is
    lossless: along the realised path every step uses fresh noise once.
    Generated on the CPU so the draws do not depend on the device.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed((int(seed) * 1_000_003 + int(step)) % (2 ** 63 - 1))
    u = torch.rand(vocab, generator=gen, dtype=torch.float64).clamp_(1e-12, 1 - 1e-12)
    return (-torch.log(-torch.log(u))).float()


def choose(logits_row: torch.Tensor, temperature: float, seed: int, step: int) -> int:
    """The target's committed token: argmax at T = 0, noise-coupled sample at T > 0."""
    if temperature <= 0:
        return int(logits_row.argmax())
    g = gumbel_noise(seed, step, logits_row.shape[-1]).to(logits_row.device)
    return int((logits_row.float() / temperature + g).argmax())


def tree_ancestor_mask(parents: list[int]) -> torch.Tensor:
    """CPU boolean mask of each tree node's ancestors and the node itself."""
    n = len(parents)
    tree = np.zeros((n, n), dtype=bool)
    for i, p in enumerate(parents):
        if p >= i:
            raise ValueError("tree nodes must follow their parents")
        if p != ROOT:
            tree[i] = tree[p]
        tree[i, i] = True
    return torch.from_numpy(tree)


def tree_attention_mask(parents: list[int], prefix_len: int, cache_len: int,
                        device, dtype: torch.dtype) -> torch.Tensor:
    """Additive 4D mask [1, 1, n, cache_len + n] for tree tokens appended after
    a cache of ``cache_len`` positions, of which only the first ``prefix_len``
    are visible. 0 = attend, dtype-min = masked."""
    n = len(parents)
    # Build only the tree block on the host. The wide mask stays on the device.
    tree = tree_ancestor_mask(parents)
    mask = torch.full((n, cache_len + n), torch.finfo(dtype).min, dtype=dtype, device=device)
    mask[:, :prefix_len] = 0
    mask[:, cache_len:].masked_fill_(tree.to(device), 0)
    return mask[None, None]


def crop_cache(cache, length: int) -> None:
    """Cut a KV cache back to its first ``length`` positions.

    The cut is passed as a count to remove (a negative number), which every
    Transformers release accepts; newer releases reject an absolute length.
    """
    extra = cache.get_seq_length() - length
    if extra > 0:
        cache.crop(-extra)


@dataclasses.dataclass
class PrefilledContext:
    """KV cache and per-position top-k over one ``prompt + reference`` sequence."""
    cache: object
    length: int
    prompt_len: int
    position_topk: list[TopK]  # entry j: distribution of the token after position j
    # entry j: the token the target commits after position j (only when requested)
    position_choice: list[int] | None = None
    # live drafting keeps the current tree's KV after ``length`` (tree_topk_cached):
    # path -> cache index, and the prefix length the tree hangs from
    tree_slots: dict = dataclasses.field(default_factory=dict)
    tree_prefix: int = -1


def device_map(model) -> dict:
    """Where a bounded reference's modules sit. transformers records ``hf_device_map`` only
    when a model spans more than one device; a model that fits on one GPU has none."""
    dmap = getattr(model, "hf_device_map", None)
    if dmap:
        return dict(dmap)
    devices = {str(t.device) for t in [*model.parameters(), *model.buffers()]}
    if len(devices) != 1:
        raise ValueError("model spans %s without a device map" % sorted(devices))
    return {"": devices.pop()}


class CausalLM:
    """A resident HF causal LM with call counters and wall-clock accounting."""

    def __init__(self, model, name: str = "model", topk: int = 32):
        self.model = model.eval()
        self.name = name
        self.topk = topk
        self.calls = 0
        self.positions = 0
        self.seconds = 0.0

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    @classmethod
    def reference(cls, name: str, gpu_gib: int):
        """Use the same bounded, incremental BF16 target for generation and audits."""
        from transformers import AutoModelForCausalLM

        if not 1 <= gpu_gib <= 18:
            raise ValueError("reference weights must fit in 1 to 18 GiB on device")
        model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
            device_map="auto", max_memory={0: gpu_gib << 30, "cpu": 20 << 30})
        devices = {str(d) for d in device_map(model).values()}
        if "disk" in devices or "meta" in devices or next(model.parameters()).device.type != "cuda":
            raise ValueError("bounded reference requires CUDA inputs and no disk-offloaded modules")
        return cls(model, name=name)

    @classmethod
    def load(cls, name_or_path: str, device: str = "auto", dtype: str = "auto",
             topk: int = 32) -> "CausalLM":
        from transformers import AutoModelForCausalLM

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype == "auto":
            torch_dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        else:
            torch_dtype = getattr(torch, dtype)
        model = AutoModelForCausalLM.from_pretrained(
            name_or_path, dtype=torch_dtype, attn_implementation="sdpa")
        return cls(model.to(device), name=name_or_path, topk=topk)

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def prefill(self, ids: list[int], prompt_len: int,
                choice: tuple[float, int] | None = None) -> PrefilledContext:
        """One causal pass over ``ids`` keeping the cache and each position's top-k.

        ``choice=(temperature, seed)`` also records the token the target would
        commit after every generated position (step k = j - prompt_len + 1)."""
        t0 = time.perf_counter()
        x = torch.tensor([ids], device=self.device)
        out = self.model(input_ids=x, use_cache=True)
        rows = topk_rows(out.logits[0], self.topk)
        chosen = None
        if choice is not None:
            temp, seed = choice
            chosen = [None] * len(ids)
            for j in range(prompt_len - 1, len(ids)):
                chosen[j] = choose(out.logits[0, j], temp, seed, j - prompt_len + 1)
        self._sync()
        self.seconds += time.perf_counter() - t0
        return PrefilledContext(cache=out.past_key_values, length=len(ids),
                                prompt_len=prompt_len, position_topk=rows,
                                position_choice=chosen)

    @torch.no_grad()
    def extend_prefill(self, ctx: PrefilledContext, tokens: list[int]) -> None:
        """Advance a live draft cache with newly committed tokens."""
        x = torch.tensor([tokens], device=self.device)
        out = self.model(input_ids=x, past_key_values=ctx.cache, use_cache=True)
        rows = topk_rows(out.logits[0], self.topk)
        ctx.cache = out.past_key_values
        ctx.length += len(tokens)
        ctx.position_topk.extend(rows)

    @torch.no_grad()
    def tree_logits(self, ctx: PrefilledContext, prefix_len: int,
                    tokens: list[int], parents: list[int],
                    depths: list[int]) -> torch.Tensor:
        """Logits [n, vocab] for tree nodes whose context is ``ids[:prefix_len]``."""
        if not 1 <= prefix_len <= ctx.length:
            raise ValueError("prefix_len %d outside 1..%d" % (prefix_len, ctx.length))
        t0 = time.perf_counter()
        n = len(tokens)
        mask = tree_attention_mask(parents, prefix_len, ctx.length, self.device, self.dtype)
        pos = torch.tensor([[prefix_len + d - 1 for d in depths]], device=self.device)
        x = torch.tensor([tokens], device=self.device)
        try:
            out = self.model(input_ids=x, attention_mask=mask, position_ids=pos,
                             past_key_values=ctx.cache, use_cache=True)
        finally:
            crop_cache(ctx.cache, ctx.length)
        logits = out.logits[0]
        self._sync()
        self.calls += 1
        self.positions += n
        self.seconds += time.perf_counter() - t0
        return logits

    @property
    def n_layers(self) -> int:
        return int(self.model.config.num_hidden_layers)

    @torch.no_grad()
    def tree_logits_lens(self, ctx: PrefilledContext, prefix_len: int, tokens: list[int],
                         parents: list[int], depths: list[int],
                         layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(final logits, logit-lens logits after decoder layer ``layer``) for tree nodes:
        the lens applies the model's final norm and output head to that layer's hidden
        state, i.e. what the target 'thinks' partway through the pass."""
        if not 1 <= layer < self.n_layers:
            raise ValueError("lens layer must be in 1..%d" % (self.n_layers - 1))
        t0 = time.perf_counter()
        mask = tree_attention_mask(parents, prefix_len, ctx.length, self.device, self.dtype)
        pos = torch.tensor([[prefix_len + d - 1 for d in depths]], device=self.device)
        x = torch.tensor([tokens], device=self.device)
        try:
            out = self.model(input_ids=x, attention_mask=mask, position_ids=pos,
                             past_key_values=ctx.cache, use_cache=True,
                             output_hidden_states=True)
        finally:
            crop_cache(ctx.cache, ctx.length)
        h = out.hidden_states[layer][0]
        lens = self.model.get_output_embeddings()(self.model.model.norm(h))
        self._sync()
        self.calls += 1
        self.positions += len(tokens)
        self.seconds += time.perf_counter() - t0
        return out.logits[0], lens

    def tree_topk(self, ctx: PrefilledContext, prefix_len: int, tokens: list[int],
                  parents: list[int], depths: list[int]) -> list[TopK]:
        logits = self.tree_logits(ctx, prefix_len, tokens, parents, depths)
        return topk_rows(logits, self.topk)

    @torch.no_grad()
    def tree_topk_cached(self, ctx: PrefilledContext, prefix_len: int,
                         paths: list[tuple]) -> dict:
        """Top-k after each path (a tuple of tokens after ``ids[:prefix_len]``), feeding
        only the tree nodes not fed before: the KV of every node fed since the tree began
        stays in the cache, so a deeper draft step computes its new nodes only, not their
        ancestors again. ``end_tree`` drops the tree. Returns {path: TopK} for every node
        fed, the requested paths included."""
        if not 1 <= prefix_len <= ctx.length:
            raise ValueError("prefix_len %d outside 1..%d" % (prefix_len, ctx.length))
        if ctx.tree_prefix != prefix_len:
            self.end_tree(ctx)
            ctx.tree_prefix = prefix_len
        slots = ctx.tree_slots
        feed: list[tuple] = []
        seen = set()
        for p in paths:
            for d in range(1, len(p) + 1):
                q = tuple(p[:d])
                if q not in slots and q not in seen:
                    seen.add(q)
                    feed.append(q)
        if not feed:
            return {}
        t0 = time.perf_counter()
        feed.sort(key=len)                      # parents before children
        base = ctx.length + len(slots)          # cache length now
        col = dict(slots)
        for i, q in enumerate(feed):
            col[q] = base + i
        rows, cols = [], []
        for i, q in enumerate(feed):           # each node sees its ancestors and itself
            for d in range(1, len(q) + 1):
                rows.append(i)
                cols.append(col[q[:d]])
        n = len(feed)
        mask = torch.full((n, base + n), torch.finfo(self.dtype).min, dtype=self.dtype,
                          device=self.device)
        mask[:, :prefix_len] = 0
        mask[torch.tensor(rows, device=self.device), torch.tensor(cols, device=self.device)] = 0
        pos = torch.tensor([[prefix_len + len(q) - 1 for q in feed]], device=self.device)
        x = torch.tensor([[q[-1] for q in feed]], device=self.device)
        try:
            out = self.model(input_ids=x, attention_mask=mask[None, None], position_ids=pos,
                             past_key_values=ctx.cache, use_cache=True)
        except BaseException:
            self.end_tree(ctx)
            raise
        for i, q in enumerate(feed):
            slots[q] = base + i
        result = dict(zip(feed, topk_rows(out.logits[0], self.topk)))
        self._sync()
        self.calls += 1
        self.positions += n
        self.seconds += time.perf_counter() - t0
        return result

    def end_tree(self, ctx: PrefilledContext) -> None:
        """Drop the current tree's KV: the cache holds the committed text again, in
        freshly allocated tensors (a cropped view would keep the tree's memory alive)."""
        if ctx.tree_slots and ctx.cache is not None:
            crop_cache(ctx.cache, ctx.length)
            for layer in getattr(ctx.cache, "layers", ()):
                if getattr(layer, "keys", None) is not None and layer.keys.numel():
                    layer.keys = layer.keys.clone()
                    layer.values = layer.values.clone()
        ctx.tree_slots = {}
        ctx.tree_prefix = -1

    @torch.no_grad()
    def sequential_logits(self, ids: list[int]) -> torch.Tensor:
        """Plain causal forward with no cache tricks: the reference for tests."""
        x = torch.tensor([ids], device=self.device)
        return self.model(input_ids=x, use_cache=False).logits[0]

    @torch.no_grad()
    def greedy(self, prompt_ids: list[int], max_new_tokens: int,
               eos_ids: set[int] | None = None, temperature: float = 0.0,
               seed: int = 0) -> list[int]:
        """Reference continuation with an incremental KV cache (one token per step):
        greedy at temperature 0, noise-coupled sampling (see ``gumbel_noise``) above."""
        eos_ids = eos_ids or set()
        x = torch.tensor([prompt_ids], device=self.device)
        out = self.model(input_ids=x, use_cache=True)
        cache = out.past_key_values
        generated: list[int] = []
        for step in range(max_new_tokens):
            token = choose(out.logits[0, -1], temperature, seed, step)
            generated.append(token)
            if token in eos_ids:
                break
            out = self.model(input_ids=torch.tensor([[token]], device=self.device),
                             past_key_values=cache, use_cache=True)
            cache = out.past_key_values
        return generated

    @torch.no_grad()
    def greedy_batch(self, prompts: list[list[int]], max_new_tokens: int,
                     eos_ids: set[int] | None = None) -> list[list[int]]:
        """Greedy continuations of several prompts at once: the same incremental decoding
        as ``greedy``, one step for the whole batch (left padding, an attention mask and
        explicit positions). A streamed or offloaded reference moves its weights once per
        step for every prompt in the batch instead of once per prompt."""
        eos_ids = eos_ids or set()
        n = len(prompts)
        width = max(len(p) for p in prompts)
        pad = next(iter(eos_ids), 0)
        ids = torch.full((n, width), pad, dtype=torch.long)
        mask = torch.zeros((n, width), dtype=torch.long)
        for i, p in enumerate(prompts):
            ids[i, width - len(p):] = torch.tensor(p)
            mask[i, width - len(p):] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True,
                         logits_to_keep=1)
        cache = out.past_key_values
        generated: list[list[int]] = [[] for _ in prompts]
        done = [False] * n
        last = pos[:, -1]
        for _ in range(max_new_tokens):
            tokens = out.logits[:, -1].float().argmax(-1).tolist()
            for i, t in enumerate(tokens):
                if not done[i]:
                    generated[i].append(int(t))
                    done[i] = t in eos_ids or len(generated[i]) >= max_new_tokens
            if all(done):
                break
            step = torch.tensor([[t] for t in tokens], device=self.device)
            mask = torch.cat([mask, torch.ones((n, 1), dtype=mask.dtype, device=self.device)], 1)
            last = last + 1
            out = self.model(input_ids=step, attention_mask=mask, position_ids=last[:, None],
                             past_key_values=cache, use_cache=True)
            cache = out.past_key_values
        return generated

    @torch.no_grad()
    def time_pass(self, ctx: PrefilledContext, n: int, repeats: int = 7,
                  warmup: int = 2) -> float:
        """Fastest of ``repeats`` timed tree passes with ``n`` chain-shaped nodes,
        after ``warmup`` untimed ones (the minimum is the least noisy latency
        estimate for a short kernel-launch-bound pass)."""
        tokens = [int(t) for t in np.resize(np.arange(1, 11), n)]
        parents = [ROOT] + list(range(n - 1))
        depths = list(range(1, n + 1))
        prefix = ctx.length
        samples = []
        for _ in range(repeats + warmup):
            self._sync()
            t0 = time.perf_counter()
            self.tree_logits(ctx, prefix, tokens, parents, depths)
            samples.append(time.perf_counter() - t0)
        return float(np.min(samples[warmup:]))

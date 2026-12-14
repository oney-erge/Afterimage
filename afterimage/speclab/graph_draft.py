"""CUDA-graph drafter: a lean Qwen3 forward over a static KV cache, replayed as CUDA graphs.

Every live drafter (the W12 engine's resident planes, SubSpec's shared layers plus AWQ
substitutes, an AWQ copy, a separate small model) ran through the Hugging Face forward one
kernel launch at a time: on Qwen3-8B a 64-node draft step was about 6 ms of GPU work and
22-25 ms of host time. This module runs the same decoder (RMSNorm, per-head q/k norms,
rotary embedding, grouped-query attention, SwiGLU) over explicit per-layer weights and
matmul callables, keeps the KV cache in fixed slots, and captures one CUDA graph per
batch-size bucket. A draft step is then a few small buffer writes, one graph replay and one
copy of the top-k rows back to the host.

Cache layout: [0, length) committed text, then the current tree's nodes in the order they
were fed (``tree_topk_cached``), then a scratch region at the end where padding rows of a
bucket write. A row sees the committed prefix, its ancestors and itself (an additive mask
built on the device). Draft distributions equal the Hugging Face path's up to BF16/FP32
summation order (tests/test_speclab_graph_draft.py).
"""
from __future__ import annotations

import dataclasses
import time
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from afterimage.runtime.tree_attention import tree_attention
from afterimage.runtime.w12_kernels import rms_norm

from .models import CausalLM, PrefilledContext, TopK

BUCKETS = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128)
ANC = 64                       # ancestors (and self) a row attends to beyond the prefix
SCRATCH = BUCKETS[-1]          # slots at the end of the cache that padding rows write to
PREFILL_CHUNK = 256


@dataclasses.dataclass
class LayerSpec:
    in_w: torch.Tensor
    post_w: torch.Tensor
    qn_w: torch.Tensor | None     # Qwen3's per-head query and key norms; None for Llama
    kn_w: torch.Tensor | None
    q: Callable
    k: Callable
    v: Callable
    o: Callable
    gate: Callable
    up: Callable
    down: Callable


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    y = rms_norm(x, w, eps) if x.is_cuda else None
    if y is None:                        # Qwen3RMSNorm.forward, as written
        xf = x.to(torch.float32)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        y = w * xf.to(x.dtype)
    return y


class LeanQwen3:
    """The Qwen3 (or Llama) decoder over explicit weights and matmuls, with a static KV
    cache. Llama has no query and key norms; its RoPE scaling is in ``rotary``."""

    def __init__(self, config, layers: list[LayerSpec], final_w, head: Callable,
                 embed: Callable, rotary, device, dtype=torch.bfloat16):
        self.H = config.num_attention_heads
        self.KV = config.num_key_value_heads
        self.D = getattr(config, "head_dim", None) or config.hidden_size // self.H
        self.G = self.H // self.KV
        self.hidden = config.hidden_size
        self.eps = config.rms_norm_eps
        self.scaling = self.D ** -0.5
        self.layers, self.final_w, self.head, self.embed = layers, final_w, head, embed
        self.rotary = rotary
        self.device, self.dtype = torch.device(device), dtype
        self.L = 0
        self.k_cache = self.v_cache = None

    def allocate(self, slots: int) -> None:
        """A cache of at least ``slots`` usable slots plus the scratch region (the old
        contents, if any, are kept)."""
        L = -(-(slots + SCRATCH) // 64) * 64
        if L <= self.L:
            return
        shape = (len(self.layers), self.KV, L, self.D)
        k = torch.zeros(shape, dtype=self.dtype, device=self.device)
        v = torch.zeros(shape, dtype=self.dtype, device=self.device)
        if self.k_cache is not None:
            keep = self.L - SCRATCH
            k[:, :, :keep] = self.k_cache[:, :, :keep]
            v[:, :, :keep] = self.v_cache[:, :, :keep]
        self.k_cache, self.v_cache, self.L = k, v, L

    @property
    def capacity(self) -> int:
        return self.L - SCRATCH

    def core(self, h, pos, idx, mask=None, tree=None):
        """Logits [n, vocab] for hidden inputs h [1, n, hidden] at positions pos [1, n],
        writing their K/V to cache slots idx [n]. Attention: ``tree`` = (prefix int32 [1],
        ancestor slots [n, ANC], their bias [n, ANC]) (runtime/tree_attention.py), else
        the additive ``mask`` [1, 1, n, L] over the whole cache."""
        n = h.shape[1]
        cos, sin = self.rotary(h, pos)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        if tree is None:
            mask_g = mask.expand(1, self.G, n, self.L).reshape(1, 1, self.G * n, self.L)
        for i, ly in enumerate(self.layers):
            x = _rms(h, ly.in_w, self.eps)
            q = ly.q(x).view(1, n, self.H, self.D)
            k = ly.k(x).view(1, n, self.KV, self.D)
            if ly.qn_w is not None:
                q, k = _rms(q, ly.qn_w, self.eps), _rms(k, ly.kn_w, self.eps)
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            v = ly.v(x).view(1, n, self.KV, self.D).transpose(1, 2)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            self.k_cache[i].index_copy_(1, idx, k[0])
            self.v_cache[i].index_copy_(1, idx, v[0])
            # query head h uses KV head h // G: group the G heads of a KV head as rows
            qg = q.reshape(1, self.KV, self.G * n, self.D)
            if tree is not None:
                a = tree_attention(qg[0], self.k_cache[i], self.v_cache[i], tree[0], tree[1],
                                   tree[2], self.scaling)
            else:
                a = F.scaled_dot_product_attention(qg, self.k_cache[i][None],
                                                   self.v_cache[i][None], attn_mask=mask_g,
                                                   scale=self.scaling)
            a = a.reshape(1, self.H, n, self.D).transpose(1, 2).reshape(1, n, self.H * self.D)
            h = h + ly.o(a)
            x = _rms(h, ly.post_w, self.eps)
            h = h + ly.down(F.silu(ly.gate(x)) * ly.up(x))
        return self.head(_rms(h, self.final_w, self.eps))[0]


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


# -- building the lean model for each drafter ------------------------------------------------
def _decoder(model):
    return model.model if hasattr(model, "model") and hasattr(model.model, "layers") else model


def _qk_norms(attn, get):
    """Qwen3's query and key norm weights through ``get(name, module)``; (None, None) for
    a decoder without them (Llama)."""
    if not hasattr(attn, "q_norm"):
        return None, None
    return get("self_attn.q_norm", attn.q_norm), get("self_attn.k_norm", attn.k_norm)


def _real(t: torch.Tensor, what: str) -> torch.Tensor:
    if t is None or t.device.type == "meta":
        raise RuntimeError("graph drafter: %s is not resident" % what)
    return t


def from_hf(model) -> LeanQwen3:
    """A resident Hugging Face Qwen3 model (a separate drafter, or a compact copy whose
    linears are speclab PackedLinear modules): every module as it is."""
    dec = _decoder(model)
    layers = []
    for i, L in enumerate(dec.layers):
        a, m = L.self_attn, L.mlp
        qn, kn = _qk_norms(a, lambda name, mod: _real(mod.weight, name))
        layers.append(LayerSpec(
            in_w=_real(L.input_layernorm.weight, "layer %d norm" % i),
            post_w=_real(L.post_attention_layernorm.weight, "layer %d norm" % i),
            qn_w=qn, kn_w=kn,
            q=a.q_proj, k=a.k_proj, v=a.v_proj, o=a.o_proj,
            gate=m.gate_proj, up=m.up_proj, down=m.down_proj))
    p = dec.embed_tokens.weight
    return LeanQwen3(model.config, layers, _real(dec.norm.weight, "final norm"),
                     model.lm_head, dec.embed_tokens, dec.rotary_emb, p.device, dtype=p.dtype)


def from_w12_engine(engine) -> LeanQwen3:
    """Ours: every linear (and the output head) from its resident A+E plane through the
    fused FP8 kernel; norms and embedding are resident."""
    from afterimage.runtime.w12_kernels import draft_linear

    ops = engine._w12_draft_ops
    if not ops:
        raise RuntimeError("graph drafter: the W12 engine has no fused draft operands")
    model = engine.model
    dec = _decoder(model)

    def lin(key):
        op = ops[key]
        return lambda x, _op=op: draft_linear(x, _op)

    layers = []
    for i, L in enumerate(dec.layers):
        key = lambda name, i=i: engine.adapter.layer_key(i, name + ".weight")
        qn, kn = _qk_norms(L.self_attn, lambda name, mod: _real(mod.weight, name))
        layers.append(LayerSpec(
            in_w=_real(L.input_layernorm.weight, "layer %d norm" % i),
            post_w=_real(L.post_attention_layernorm.weight, "layer %d norm" % i),
            qn_w=qn, kn_w=kn,
            q=lin(key("self_attn.q_proj")), k=lin(key("self_attn.k_proj")),
            v=lin(key("self_attn.v_proj")), o=lin(key("self_attn.o_proj")),
            gate=lin(key("mlp.gate_proj")), up=lin(key("mlp.up_proj")),
            down=lin(key("mlp.down_proj"))))
    return LeanQwen3(model.config, layers, _real(dec.norm.weight, "final norm"),
                     lin("lm_head.weight"), dec.embed_tokens, dec.rotary_emb, engine.device)


def from_subspec_engine(engine) -> LeanQwen3:
    """SubSpec: shared resident layers as they are, every other layer from the AWQ
    checkpoint (4-bit matmuls through the fused kernel, its own norms)."""
    from afterimage.runtime.w12_kernels import awq_fusable, awq_linear

    model = engine.model
    dec = _decoder(model)
    subs, fused = engine._substitutes, engine._sub_fused

    def lin(i, name, module):
        key = engine.adapter.layer_key(i, name + ".weight")
        if key in fused or key in subs:
            pl = fused.get(key)
            if pl is not None and awq_fusable(pl):
                return lambda x, _pl=pl: awq_linear(x, _pl)
            make = subs[key]
            return lambda x, _make=make: F.linear(x, _make())
        w = _real(module.weight, key)
        return lambda x, _w=w: F.linear(x, _w)

    def norm(i, name, module):
        key = engine.adapter.layer_key(i, name + ".weight")
        return _real(subs[key](), key) if key in subs else _real(module.weight, key)

    layers = []
    for i, L in enumerate(dec.layers):
        a, m = L.self_attn, L.mlp
        qn, kn = _qk_norms(a, lambda name, mod, i=i: norm(i, name, mod))
        layers.append(LayerSpec(
            in_w=norm(i, "input_layernorm", L.input_layernorm),
            post_w=norm(i, "post_attention_layernorm", L.post_attention_layernorm),
            qn_w=qn, kn_w=kn,
            q=lin(i, "self_attn.q_proj", a.q_proj), k=lin(i, "self_attn.k_proj", a.k_proj),
            v=lin(i, "self_attn.v_proj", a.v_proj), o=lin(i, "self_attn.o_proj", a.o_proj),
            gate=lin(i, "mlp.gate_proj", m.gate_proj), up=lin(i, "mlp.up_proj", m.up_proj),
            down=lin(i, "mlp.down_proj", m.down_proj)))
    head_w = _real(model.lm_head.weight, "lm_head")
    return LeanQwen3(model.config, layers, _real(dec.norm.weight, "final norm"),
                     lambda x, _w=head_w: F.linear(x, _w), dec.embed_tokens, dec.rotary_emb,
                     engine.device)


# -- the drafter ---------------------------------------------------------------------------
class GraphCausalLM(CausalLM):
    """CausalLM's live drafting interface (prefill, extend_prefill, tree_topk_cached,
    end_tree, time_pass) over a LeanQwen3, with one CUDA graph per batch bucket."""

    def __init__(self, base: CausalLM, lean: LeanQwen3, capacity: int,
                 use_graphs: bool = True):
        super().__init__(base.model, name=base.name, topk=base.topk)
        self.lean = lean
        self.use_graphs = use_graphs and lean.device.type == "cuda"
        self.lean.allocate(capacity)
        self._graphs: dict[int, tuple] = {}
        self._pool = torch.cuda.graph_pool_handle() if self.use_graphs else None
        self.compact_info = getattr(base, "compact_info", None)

    @property
    def device(self) -> torch.device:
        return self.lean.device

    @property
    def dtype(self) -> torch.dtype:
        return self.lean.dtype

    @property
    def n_layers(self) -> int:
        return len(self.lean.layers)

    # -- one step: n new rows -----------------------------------------------------------------
    def _ensure(self, slots: int) -> None:
        if slots > self.lean.capacity:
            self.lean.allocate(slots + 2048)
            self._graphs.clear()          # graphs point at the old cache

    def _static(self, B: int) -> dict:
        lean, dev = self.lean, self.lean.device
        scratch = torch.arange(lean.capacity, lean.capacity + B, device=dev)
        bias = torch.full((B, ANC), float("-inf"), device=dev)
        bias[:, 0] = 0
        anc = torch.zeros(B, ANC, dtype=torch.long, device=dev)
        anc[:, 0] = scratch
        return {"h": torch.zeros(1, B, lean.hidden, dtype=lean.dtype, device=dev),
                "pos": torch.zeros(1, B, dtype=torch.long, device=dev), "idx": scratch,
                "P": torch.ones(1, dtype=torch.int32, device=dev), "anc": anc, "bias": bias}

    def _run(self, st: dict):
        if "mask" in st:
            logits = self.lean.core(st["h"], st["pos"], st["idx"], mask=st["mask"])
        else:
            logits = self.lean.core(st["h"], st["pos"], st["idx"],
                                    tree=(st["P"], st["anc"], st["bias"]))
        # top-k of the logits, normalised by a log-sum-exp taken 16 rows at a time: the
        # softmax's top-k without an FP32 copy of every row's whole vocabulary
        vals, top = torch.topk(logits, min(self.topk, logits.shape[-1]), dim=-1)
        lse = torch.cat([torch.logsumexp(logits[a:a + 16].float(), dim=-1)
                         for a in range(0, logits.shape[0], 16)])
        return torch.exp(vals.float() - lse[:, None]), top

    def _graph(self, B: int):
        g = self._graphs.get(B)
        if g is None:
            st = self._static(B)
            side = torch.cuda.Stream(device=self.lean.device)
            side.wait_stream(torch.cuda.current_stream(self.lean.device))
            with torch.cuda.stream(side):
                for _ in range(2):            # compile and warm every kernel (scratch slots)
                    self._run(st)
            torch.cuda.current_stream(self.lean.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool):
                out = self._run(st)
            g = self._graphs[B] = (graph, st, out)
        return g

    def _step(self, ids: list[int], pos: list[int], slots: list[int], visible: int,
              ancestors: list[list[int]]) -> list[TopK]:
        """Feed tokens ``ids`` at positions ``pos`` into cache ``slots``; row t sees slots
        [0, visible) and ``ancestors[t]`` (its own slot included, all at or after
        ``visible``). Top-k per row."""
        lean = self.lean
        n = len(ids)
        self._ensure(max(slots) + 1)
        h = lean.embed(torch.tensor([ids], device=lean.device))
        if max(len(a) for a in ancestors) > ANC:        # long causal runs (prefill): dense
            st = {"h": h, "pos": torch.tensor([pos], device=lean.device),
                  "idx": torch.tensor(slots, device=lean.device),
                  "mask": self._dense_mask(n, visible, ancestors)}
            vals, top = self._run(st)
        else:
            B = next((b for b in BUCKETS if b >= n), None) if self.use_graphs else None
            width = B or n
            scratch = list(range(lean.capacity, lean.capacity + width - n))
            anc = np.zeros((width, ANC), dtype=np.int64)
            bias = np.full((width, ANC), -np.inf, dtype=np.float32)
            for t, a in enumerate(ancestors):
                anc[t, :len(a)] = a
                bias[t, :len(a)] = 0
            for j, sl in enumerate(scratch):
                anc[n + j, 0] = sl
                bias[n + j, 0] = 0
            ints = torch.from_numpy(np.concatenate(
                [np.asarray(pos + [0] * (width - n), dtype=np.int64),
                 np.asarray(slots + scratch, dtype=np.int64), anc.reshape(-1)]))
            ints = ints.to(lean.device)
            bias_t = torch.from_numpy(bias).to(lean.device)
            if B is None:
                st = {"h": h, "pos": ints[:n].view(1, n), "idx": ints[n:2 * n],
                      "P": torch.tensor([visible], dtype=torch.int32, device=lean.device),
                      "anc": ints[2 * n:].view(n, ANC), "bias": bias_t}
                vals, top = self._run(st)
            else:
                graph, st, (vals, top) = self._graph(B)
                st["h"][:, :n].copy_(h)
                if n < B:
                    st["h"][:, n:].zero_()
                st["pos"][0].copy_(ints[:B])
                st["idx"].copy_(ints[B:2 * B])
                st["anc"].copy_(ints[2 * B:].view(B, ANC))
                st["bias"].copy_(bias_t)
                st["P"].fill_(visible)
                graph.replay()
        vals = vals[:n].double().cpu().numpy()
        top = top[:n].cpu().numpy()
        return [TopK(tokens=top[i], probs=vals[i]) for i in range(n)]

    def _dense_mask(self, n, visible, ancestors):
        lean = self.lean
        mask = torch.full((1, 1, n, lean.L), torch.finfo(lean.dtype).min, dtype=lean.dtype,
                          device=lean.device)
        if visible:
            mask[0, 0, :, :visible] = 0
        rows = [t for t, anc in enumerate(ancestors) for _ in anc]
        cols = [c for anc in ancestors for c in anc]
        rc = torch.tensor([rows, cols], device=lean.device)
        mask[0, 0, rc[0], rc[1]] = 0
        return mask

    # -- the CausalLM interface ------------------------------------------------------------
    @torch.no_grad()
    def prefill(self, ids: list[int], prompt_len: int,
                choice: tuple[float, int] | None = None) -> PrefilledContext:
        if choice is not None:
            raise NotImplementedError("the graph drafter serves live drafting (no choice)")
        t0 = time.perf_counter()
        self._ensure(len(ids))
        rows: list[TopK] = []
        for a in range(0, len(ids), PREFILL_CHUNK):
            b = min(len(ids), a + PREFILL_CHUNK)
            anc = [list(range(a, a + t + 1)) for t in range(b - a)]
            rows += self._step_eager(ids[a:b], list(range(a, b)), list(range(a, b)), a, anc)
        self._sync()
        self.seconds += time.perf_counter() - t0
        return PrefilledContext(cache=self.lean, length=len(ids), prompt_len=prompt_len,
                                position_topk=rows, position_choice=None)

    def _step_eager(self, ids, pos, slots, visible, ancestors):
        keep, self.use_graphs = self.use_graphs, False
        try:
            return self._step(ids, pos, slots, visible, ancestors)
        finally:
            self.use_graphs = keep

    @torch.no_grad()
    def extend_prefill(self, ctx: PrefilledContext, tokens: list[int]) -> None:
        self.end_tree(ctx)
        a = ctx.length
        n = len(tokens)
        anc = [list(range(a, a + t + 1)) for t in range(n)]
        rows = self._step(tokens, list(range(a, a + n)), list(range(a, a + n)), a, anc)
        ctx.length += n
        ctx.position_topk.extend(rows)

    @torch.no_grad()
    def tree_topk_cached(self, ctx: PrefilledContext, prefix_len: int,
                         paths: list[tuple]) -> dict:
        if not 1 <= prefix_len <= ctx.length:
            raise ValueError("prefix_len %d outside 1..%d" % (prefix_len, ctx.length))
        if ctx.tree_prefix != prefix_len:
            self.end_tree(ctx)
            ctx.tree_prefix = prefix_len
        slots = ctx.tree_slots
        feed, seen = [], set()
        for p in paths:
            for d in range(1, len(p) + 1):
                q = tuple(p[:d])
                if q not in slots and q not in seen:
                    seen.add(q)
                    feed.append(q)
        if not feed:
            return {}
        t0 = time.perf_counter()
        if ctx.length + len(slots) + len(feed) > self.lean.capacity and slots:
            # the tree no longer fits the cache: start it again; this step then feeds
            # the ancestors it needs as well (same distributions, a wider step)
            self.end_tree(ctx)
            ctx.tree_prefix = prefix_len
            slots = ctx.tree_slots
            feed, seen = [], set()
            for p in paths:
                for d in range(1, len(p) + 1):
                    q = tuple(p[:d])
                    if q not in seen:
                        seen.add(q)
                        feed.append(q)
            self.tree_resets = getattr(self, "tree_resets", 0) + 1
        feed.sort(key=len)
        base = ctx.length + len(slots)
        col = dict(slots)
        for i, q in enumerate(feed):
            col[q] = base + i
        anc = [[col[q[:d]] for d in range(1, len(q) + 1)] for q in feed]
        out = []
        for a in range(0, len(feed), BUCKETS[-1]):     # very wide steps: several replays
            part = feed[a:a + BUCKETS[-1]]
            out += self._step([q[-1] for q in part], [prefix_len + len(q) - 1 for q in part],
                              [col[q] for q in part], prefix_len, anc[a:a + len(part)])
        for q in feed:
            slots[q] = col[q]
        self.calls += 1
        self.positions += len(feed)
        self.seconds += time.perf_counter() - t0
        return dict(zip(feed, out))

    def end_tree(self, ctx: PrefilledContext) -> None:
        ctx.tree_slots = {}             # the slots are simply reused: nothing to free
        ctx.tree_prefix = -1

    def time_pass(self, ctx: PrefilledContext, n: int, repeats: int = 7,
                  warmup: int = 2) -> float:
        """Fastest of ``repeats`` timed draft steps feeding ``n`` chain nodes."""
        path = tuple(int(t) for t in np.resize(np.arange(1, 11), n))
        samples = []
        for _ in range(repeats + warmup):
            self.end_tree(ctx)
            self._sync()
            t0 = time.perf_counter()
            self.tree_topk_cached(ctx, ctx.length, [path])
            samples.append(time.perf_counter() - t0)
        self.end_tree(ctx)
        return float(np.min(samples[warmup:]))


def graph_drafter(base: CausalLM, kind: str, capacity: int, engine=None) -> GraphCausalLM:
    """Wrap a live drafter: kind "w12" (ours, on the engine), "subspec" (on the engine)
    or "hf" (a resident model of its own)."""
    if kind == "w12":
        lean = from_w12_engine(engine)
    elif kind == "subspec":
        lean = from_subspec_engine(engine)
    else:
        lean = from_hf(base.model)
    return GraphCausalLM(base, lean, capacity)

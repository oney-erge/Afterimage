"""SubSpec live (arXiv:2509.18344) on the streaming engine, under one total VRAM cap.

SubSpec keeps the first K decoder layers on the GPU, shared exactly by the target and the
drafter, and drafts the offloaded layers with low-bit substitutes. Live:

* the engine keeps decoder layers [0, K) whole in VRAM (``EngineConfig.resident_layers``)
  and streams the rest; K is the largest that fits the cap beside the substitutes;
* every offloaded layer is replaced as a whole by the official AWQ checkpoint's layer,
  its norms included. AWQ folds its activation scales into the layer norms (and into
  v_proj/up_proj), so an AWQ layer is only consistent as a whole: mixing AWQ matrices
  with the original norms (the first version of this file) breaks the drafter;
* embeddings, final norm and output head stay exact (generous to SubSpec, as in the
  replay arm ``compact._load_subspec``), and drafting reads no weight from disk;
* the verifier is the unchanged engine, so committed tokens are the target's own.
"""
from __future__ import annotations

import json
import pathlib

import torch

_WIDTH = {"I32": 4, "F16": 2, "BF16": 2, "F32": 4, "I64": 8, "U8": 1, "I8": 1}


def _layer(key: str) -> int | None:
    parts = key.split(".")
    return int(parts[2]) if len(parts) > 3 and parts[:2] == ["model", "layers"] else None


def awq_layer_bytes(sub_dir) -> tuple[dict[int, int], int]:
    """(decoder layer -> bytes of its AWQ checkpoint tensors, norms included; AWQ group
    size), from the safetensors headers only."""
    from safetensors import safe_open
    sizes: dict[int, int] = {}
    for f in sorted(pathlib.Path(sub_dir).glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as h:
            for key in h.keys():
                layer = _layer(key)
                if layer is None:
                    continue
                sl = h.get_slice(key)
                n = 1
                for d in sl.get_shape():
                    n *= int(d)
                # norms are kept in BF16 on the GPU, whatever the file's dtype
                width = 2 if not key.endswith(("qweight", "qzeros", "scales")) else \
                    _WIDTH.get(sl.get_dtype(), 4)
                sizes[layer] = sizes.get(layer, 0) + n * width
    cfg = json.loads((pathlib.Path(sub_dir) / "config.json").read_text(encoding="utf-8"))
    group = int((cfg.get("quantization_config") or {}).get("group_size", 128))
    return sizes, group


def choose_layers(total_gb: float, manifest_tensors: dict, awq_sizes: dict[int, int],
                  headroom_gb: float) -> tuple[int, dict]:
    """The largest K with (non-layer resident tensors + layers [0, K) exact + AWQ layers
    [K, L) + headroom) <= total_gb. Row-gathered tensors (the embedding table) are not
    resident."""
    layer_bytes: dict[int, int] = {}
    other = 0
    for key, meta in manifest_tensors.items():
        layer = _layer(key)
        if layer is None:
            if not meta.get("row_gather"):
                other += int(meta["orig_bytes"])
        else:
            layer_bytes[layer] = layer_bytes.get(layer, 0) + int(meta["orig_bytes"])
    n = 1 + max(layer_bytes)
    best = None
    for K in range(n + 1):
        need = (other + sum(layer_bytes[i] for i in range(K))
                + sum(awq_sizes.get(i, 0) for i in range(K, n))) / 1e9 + headroom_gb
        if need <= total_gb:
            best = (K, {"resident_layers": K, "n_layers": n, "resident_gb": (other + sum(
                layer_bytes[i] for i in range(K))) / 1e9, "substitute_gb": sum(
                awq_sizes.get(i, 0) for i in range(K, n)) / 1e9, "headroom_gb": headroom_gb})
    if best is None:
        raise ValueError("no SubSpec split fits %.1f GB" % total_gb)
    return best


def full_weight(lin) -> torch.Tensor:
    """A PackedLinear's whole dequantized [out, in] weight, built in row chunks so the
    scratch stays one chunk."""
    if lin.out_features <= lin.CHUNK_ROWS:
        return lin.weight_bf16()
    w = torch.empty(lin.out_features, lin.in_features, dtype=torch.bfloat16,
                    device=lin.q.device)
    for a in range(0, lin.out_features, lin.CHUNK_ROWS):
        b = min(a + lin.CHUNK_ROWS, lin.out_features)
        w[a:b] = lin.weight_bf16(a, b)
    return w


def attach_substitutes(engine, sub_dir, K: int, group: int, device) -> int:
    """Replace every decoder layer >= K, as a whole, by the AWQ checkpoint's layer (4-bit
    matrices dequantized per call, norms exact from the same checkpoint) for drafting.
    Returns the bytes the substitutes hold."""
    from safetensors import safe_open

    from .compact import PackedLinear
    manifest = engine.manifest["tensors"]
    need = {k for k in manifest if _layer(k) is not None and _layer(k) >= K}
    for k in need:
        if engine._tier.get(k, "disk") == "vram":
            raise RuntimeError("layer tensor %s is resident; SubSpec substitutes only "
                               "streamed layers (use EngineConfig.resident_layers)" % k)
    before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    parts: dict[str, dict] = {}
    subs = {}
    linears = {}
    for f in sorted(pathlib.Path(sub_dir).glob("*.safetensors")):
        with safe_open(str(f), framework="pt", device="cpu") as h:
            for key in h.keys():
                layer = _layer(key)
                if layer is None or layer < K:
                    continue
                mod, _, attr = key.rpartition(".")
                if attr in ("qweight", "qzeros", "scales"):
                    parts.setdefault(mod, {})[attr] = h.get_tensor(key)
                    if len(parts[mod]) == 3:
                        out_f, in_f = manifest[mod + ".weight"]["shape"]
                        lin = PackedLinear(in_f, out_f, "awq")
                        p = parts.pop(mod)
                        lin.pack_awq(p["qweight"], p["qzeros"], p["scales"], group, device)
                        subs[mod + ".weight"] = (lambda lin=lin: full_weight(lin))
                        linears[mod + ".weight"] = lin
                elif key in manifest:
                    t = h.get_tensor(key).to(device, torch.bfloat16)
                    subs[key] = (lambda t=t: t)
    missing = sorted(need - set(subs))
    if missing or parts:
        raise RuntimeError("AWQ checkpoint does not cover the streamed layers: missing %s, "
                           "incomplete %s" % (missing[:3], sorted(parts)[:3]))
    engine._substitutes = subs
    # the 4-bit matmuls read the packed weights directly while drafting (runtime/w12_kernels)
    engine.install_substitute_kernels(linears)
    after = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    return after - before


class SubstituteDraftModel(torch.nn.Module):
    """Hugging Face forward interface: the engine's model as SubSpec's drafter."""

    def __init__(self, engine):
        super().__init__()
        # listed first, so wrappers that take the device and dtype from the first parameter
        # (models.CausalLM) see the engine's GPU even when the embedding table is gathered
        # row by row and stays on the meta device
        self.anchor = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16,
                                                     device=engine.device), requires_grad=False)
        self.engine = engine
        self.model = engine.model

    def forward(self, **kwargs):
        return self.engine.forward_substitute_draft(**kwargs)

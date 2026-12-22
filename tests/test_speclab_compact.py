"""Compact drafters (the decisive test): exact bit-split views, published low-precision
copies within their expected error, AWQ unpacking that inverts AWQ's packing."""
from __future__ import annotations

import copy
import json

import pytest
import torch

from afterimage.speclab import compact
from afterimage.speclab.compact import AWQ_REVERSE_ORDER, PackedLinear, awq_dequantize
from afterimage.speclab.hibits import split

AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)


def weights(rows=256, cols=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(rows, cols, generator=g) * 0.02).to(torch.bfloat16)
    w[0, 0], w[1, 1], w[2, 2], w[3, 3] = 0.0, -0.0, 1e-40, 3.0e4    # zero, denormal, outlier
    w[4, 4], w[5, 5] = float("inf"), -7.5
    return w


@pytest.mark.parametrize("m", [0, 1, 2, 3])
def test_split_is_exactly_the_truncated_high_view(m, monkeypatch):
    w = weights()
    lin = PackedLinear(256, 256, "split", m)
    lin.pack(w, "cpu")
    want = split(w, m, "trunc")[0].view(torch.int16)
    assert torch.equal(lin.weight_bf16().view(torch.int16), want)
    monkeypatch.setattr(PackedLinear, "CHUNK_ROWS", 64)                 # row chunks agree
    x = torch.randn(3, 256).to(torch.bfloat16)
    assert torch.equal(lin(x), torch.nn.functional.linear(x, want.view(torch.bfloat16)))


@pytest.mark.parametrize("kind,tol", [("fp8", 0.04), ("int4", 0.12), ("nf4", 0.12)])
def test_published_copies_are_within_their_quantization_error(kind, tol, monkeypatch):
    w = (torch.randn(384, 256, generator=torch.Generator().manual_seed(1)) * 0.02).to(torch.bfloat16)
    lin = PackedLinear(256, 384, kind)
    lin.pack(w, "cpu")
    deq = lin.weight_bf16().float()
    rel = (deq - w.float()).norm() / w.float().norm()
    assert 0 < rel < tol, rel
    monkeypatch.setattr(PackedLinear, "CHUNK_ROWS", 128)
    assert torch.equal(torch.cat([lin.weight_bf16(a, a + 128) for a in (0, 128, 256)]),
                       lin.weight_bf16())
    if kind == "nf4":   # every value is a code point times its block's absmax
        blocks = deq.view(384, -1, 64)
        ratio = blocks / blocks.abs().amax(-1, keepdim=True)
        code = torch.tensor(compact.NF4)
        assert (ratio[..., None] - code).abs().amin(-1).max() < 1e-2


def awq_pack(iw: torch.Tensor, iz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """AutoAWQ's GEMM packing of [in, out] / [groups, out] 4-bit integers into int32."""
    def pack(x):
        x = x.to(torch.int64).view(x.shape[0], -1, 8)[:, :, list(AWQ_ORDER)]
        out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.int64)
        for i in range(8):
            out |= x[:, :, i] << (4 * i)
        out = torch.where(out >= 2 ** 31, out - 2 ** 32, out)
        return out.to(torch.int32)
    return pack(iw), pack(iz)


def test_awq_unpacking_inverts_awq_packing():
    assert [AWQ_ORDER.index(i) for i in range(8)] == list(AWQ_REVERSE_ORDER)
    g = torch.Generator().manual_seed(2)
    iw = torch.randint(0, 16, (256, 64), generator=g)
    iz = torch.randint(0, 16, (2, 64), generator=g)
    s = (torch.rand(2, 64, generator=g) * 0.01).to(torch.float16)
    qw, qz = awq_pack(iw, iz)
    got = awq_dequantize(qw, qz, s, 128)
    want = (iw - iz.repeat_interleave(128, 0)).to(torch.float16) * s.repeat_interleave(128, 0)
    assert torch.equal(got, want)


def _tiny(tmp_path):
    from transformers import AutoModelForCausalLM, Qwen3Config
    cfg = Qwen3Config(vocab_size=256, hidden_size=128, intermediate_size=256,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=32, tie_word_embeddings=False)
    torch.manual_seed(3)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.05)
    model.save_pretrained(tmp_path / "tiny")
    return model


def _linears(model):
    return [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]


def test_compact_split_model_gives_the_high_view_logits_exactly(tmp_path):
    pytest.importorskip("accelerate")  # loads a compact checkpoint into an empty model
    ref = _tiny(tmp_path)
    ids = torch.tensor([[5, 17, 99, 3, 250]])
    for m in (3, 0):
        want_model = copy.deepcopy(ref)
        with torch.no_grad():
            for n in _linears(want_model):
                lin = want_model.get_submodule(n)
                lin.weight.copy_(split(lin.weight, m, "trunc")[0])
            want = want_model(ids).logits
        spec = "compact:%s,kind=split,m=%d" % (tmp_path / "tiny", m)
        got_model = compact.load_compact(spec, "cpu", log=lambda _: None)
        with torch.no_grad():
            assert torch.equal(got_model(ids).logits, want)
        assert got_model.compact_info["nominal_bits"] == 5 + m
    assert compact.display_name("compact:Qwen/Qwen3-14B,kind=split,m=1") == "Qwen/Qwen3-14B-hi1t"
    assert compact.display_name("compact:Qwen/Qwen3-14B-AWQ,kind=awq") == "Qwen/Qwen3-14B-awqcopy"


@pytest.mark.parametrize("kind", ["fp8", "int4", "nf4"])
def test_compact_copies_load_and_mostly_agree_with_the_target(tmp_path, kind):
    pytest.importorskip("accelerate")  # loads a compact checkpoint into an empty model
    ref = _tiny(tmp_path)
    ids = torch.tensor([[5, 17, 99, 3, 250, 7, 8, 9]])
    model = compact.load_compact("compact:%s,kind=%s" % (tmp_path / "tiny", kind), "cpu",
                                 log=lambda _: None)
    with torch.no_grad():
        a, b = ref(ids).logits.float(), model(ids).logits.float()
    # a broken loader scores about 0; 4-bit noise on random tiny weights about 0.95
    assert torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0) > 0.9


def test_compact_awq_checkpoint_dequantizes_every_layer(tmp_path):
    pytest.importorskip("accelerate")  # loads a compact checkpoint into an empty model
    from safetensors.torch import save_file
    ref = _tiny(tmp_path)
    src = tmp_path / "tiny"
    out = tmp_path / "tiny-awq"
    out.mkdir()
    cfg = json.loads((src / "config.json").read_text())
    cfg["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 128,
                                  "zero_point": True, "version": "gemm"}
    (out / "config.json").write_text(json.dumps(cfg))
    tensors, want_model = {}, copy.deepcopy(ref)
    g = torch.Generator().manual_seed(4)
    for name, prm in ref.state_dict().items():
        mod = name.rpartition(".")[0]
        if mod in _linears(ref) and mod != "lm_head":
            o, i = prm.shape
            iw = torch.randint(0, 16, (i, o), generator=g)
            iz = torch.randint(0, 16, (i // 128, o), generator=g)
            s = (torch.rand(i // 128, o, generator=g) * 0.01).to(torch.float16)
            qw, qz = awq_pack(iw, iz)
            tensors.update({mod + ".qweight": qw, mod + ".qzeros": qz, mod + ".scales": s})
            deq = ((iw - iz.repeat_interleave(128, 0)).to(torch.float16)
                   * s.repeat_interleave(128, 0)).t().to(torch.bfloat16)
            with torch.no_grad():
                want_model.get_submodule(mod).weight.copy_(deq)
        else:
            tensors[name] = prm.to(torch.float16).contiguous()
            with torch.no_grad():
                want_model.get_parameter(name).copy_(prm.to(torch.float16))
    save_file(tensors, str(out / "model.safetensors"))
    model = compact.load_compact("compact:%s,kind=awq" % out, "cpu", log=lambda _: None)
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        assert torch.equal(model(ids).logits, want_model(ids).logits)


@pytest.mark.parametrize("m", [2, 3, 5])
def test_the_dequantized_cache_is_built_in_row_chunks_with_the_same_bits(m, monkeypatch):
    w = weights()
    lin = PackedLinear(256, 256, "split", 3)
    lin.keep_low_on_load = True
    lin.pack(w, "cpu")
    lin.set_m(m)
    whole = lin.weight_bf16().clone()
    monkeypatch.setattr(PackedLinear, "CHUNK_ROWS", 48)                 # ragged last chunk
    lin.cache()
    unscaled = m <= 3 and getattr(lin, "out_scale", False)
    want = lin.weight_unscaled() if unscaled else whole
    assert torch.equal(lin.__dict__["_cached"].view(torch.int16), want.view(torch.int16))
    x = torch.randn(3, 256).to(torch.bfloat16)
    lin.__dict__.pop("_cached")
    uncached = lin(x)
    lin.cache()
    assert torch.equal(lin(x), uncached)


@pytest.mark.parametrize("m", [4, 5, 6, 7])
def test_split_beyond_three_bits_adds_the_low_plane_exactly(m):
    w = weights()
    lin = PackedLinear(256, 256, "split", 3)
    lin.keep_low_on_load = True
    lin.pack(w, "cpu")
    lin.set_m(m)
    want = split(w, m, "trunc")[0] if m < 7 else w
    assert torch.equal(lin.weight_bf16().view(torch.int16), want.view(torch.int16))
    lin.set_m(2)
    lin.drop_low()
    assert not hasattr(lin, "low")
    assert torch.equal(lin.weight_bf16().view(torch.int16), split(w, 2, "trunc")[0].view(torch.int16))


def test_rate_distortion_allocation_gives_bits_where_they_cut_error_most():
    class L:
        def __init__(self, n):
            self.in_features, self.out_features = n, 1
    layers = {"sensitive": L(100), "robust": L(100)}
    dist = {"sensitive": [100.0 / 4 ** k for k in range(8)], "robust": [1.0 / 4 ** k for k in range(8)]}
    base = 2 * (100 * 5 + 16)
    alloc = compact.allocate(layers, base + 400, dist)        # 4 extra bits per weight to share
    assert alloc["sensitive"] > alloc["robust"] and sum(alloc.values()) == 4


def test_n1_residency_fills_its_budget_and_stays_lossless_in_the_limit(tmp_path):
    pytest.importorskip("accelerate")  # loads a compact checkpoint into an empty model
    ref = _tiny(tmp_path)
    ids = torch.tensor([[5, 17, 99, 3, 250]])
    lin_params = sum(m.in_features * m.out_features for m in ref.modules()
                     if isinstance(m, torch.nn.Linear))
    exact_gb = sum(p.numel() * 2 for n, p in ref.named_parameters()
                   if p.dim() < 2 or "embed" in n) / 1e9
    for mean_m in (2, 7):
        budget = (lin_params * (5 + mean_m) / 8 + 2 * 4096) / 1e9 + exact_gb
        spec = "compact:%s,kind=split,budget_gb=%r,act=0,workspace_gb=0" % (tmp_path / "tiny", budget)
        model = compact.load_compact(spec, "cpu", log=lambda _: None)
        rd = model.compact_info["rd"]
        assert rd["resident_gb"] <= budget - exact_gb + 1e-9
        assert mean_m - 0.6 <= rd["mean_m"] <= mean_m + 0.15     # spends any slack
    with torch.no_grad():                                         # everything resident: exact
        assert torch.equal(model(ids).logits, ref(ids).logits)
    assert compact.display_name(spec).endswith("-rd%g" % budget + "w")


def test_subspec_drafter_shares_exact_layers_and_substitutes_the_rest(tmp_path):
    """SubSpec (arXiv:2509.18344): resident layers exact, offloaded layers by their AWQ
    substitute (with that layer's own AWQ norms); embeddings and head exact."""
    pytest.importorskip("accelerate")  # loads a compact checkpoint into an empty model
    from safetensors.torch import save_file
    ref = _tiny(tmp_path)
    src, out = tmp_path / "tiny", tmp_path / "tiny-AWQ"
    out.mkdir()
    cfg = json.loads((src / "config.json").read_text())
    cfg["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 128,
                                  "zero_point": True, "version": "gemm"}
    (out / "config.json").write_text(json.dumps(cfg))
    tensors, want = {}, copy.deepcopy(ref)
    g = torch.Generator().manual_seed(5)
    for name, prm in ref.state_dict().items():
        mod = name.rpartition(".")[0]
        layer = compact._layer_of(name)
        if mod in _linears(ref) and mod != "lm_head":
            o, i = prm.shape
            iw = torch.randint(0, 16, (i, o), generator=g)
            iz = torch.randint(0, 16, (i // 128, o), generator=g)
            s = (torch.rand(i // 128, o, generator=g) * 0.01).to(torch.float16)
            qw, qz = awq_pack(iw, iz)
            tensors.update({mod + ".qweight": qw, mod + ".qzeros": qz, mod + ".scales": s})
            if layer == 1:
                deq = ((iw - iz.repeat_interleave(128, 0)).to(torch.float16)
                       * s.repeat_interleave(128, 0)).t().to(torch.bfloat16)
                with torch.no_grad():
                    want.get_submodule(mod).weight.copy_(deq)
        else:
            altered = (prm * 1.5).to(torch.float16) if layer == 1 else prm.to(torch.float16)
            tensors[name] = altered.contiguous()
            if layer == 1:
                with torch.no_grad():
                    want.get_parameter(name).copy_(altered)
    save_file(tensors, str(out / "model.safetensors"))
    spec = "compact:%s,kind=subspec,exact_layers=1,sub=%s" % (src, out)
    model = compact.load_compact(spec, "cpu", log=lambda _: None)
    ids = torch.tensor([[1, 2, 3, 4, 9]])
    with torch.no_grad():
        assert torch.equal(model(ids).logits, want(ids).logits)
    assert compact.display_name(spec).endswith("-subspec1")

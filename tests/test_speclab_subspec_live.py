"""SubSpec live: the engine keeps the first K layers resident and shared; every streamed
layer is replaced as a whole (AWQ matrices and the checkpoint's own norms) for drafting."""
from __future__ import annotations

import copy
import importlib.util
import json
import pathlib

import pytest
import torch

from afterimage.speclab import subspec_live

HERE = pathlib.Path(__file__).parent


def _module(name):
    spec = importlib.util.spec_from_file_location("_helpers_" + name.split(".")[0], HERE / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_split_keeps_as_many_whole_layers_as_fit():
    manifest = {"lm_head.weight": {"orig_bytes": 1_000_000_000},
                "model.embed_tokens.weight": {"orig_bytes": 1_000_000_000, "row_gather": True}}
    for i in range(4):
        manifest["model.layers.%d.mlp.down_proj.weight" % i] = {"orig_bytes": 2_000_000_000}
        manifest["model.layers.%d.input_layernorm.weight" % i] = {"orig_bytes": 10_000}
    awq = {i: 500_000_000 for i in range(4)}
    # 1 GB head + K x 2 GB exact + (4 - K) x 0.5 GB AWQ + 1 GB headroom <= 7.5 GB -> K = 2
    K, info = subspec_live.choose_layers(7.5, manifest, awq, headroom_gb=1.0)
    assert K == 2 and info["resident_layers"] == 2
    assert info["substitute_gb"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        subspec_live.choose_layers(1.5, manifest, awq, headroom_gb=1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("family", ["qwen3", "llama"])
def test_streamed_layers_are_substituted_whole_with_the_checkpoints_own_norms(tmp_path,
                                                                              monkeypatch, family):
    from safetensors.torch import save_file

    from afterimage.runtime.config import EngineConfig
    from afterimage.runtime.streaming_engine import StreamingLosslessModel
    from afterimage.speclab.models import CausalLM
    gpu = _module("test_streaming_engine_gpu.py")
    compact_tests = _module("test_speclab_compact.py")
    cfg, ref = gpu._build_tiny_model(tie=False, seed=5, family=family)
    store = gpu._make_store(tmp_path, monkeypatch, ref, cfg, "fake/subspec", "sub")

    # a made-up AWQ checkpoint (group 32) whose norms are rescaled, as AWQ's folded scales
    # make them, and the model it stands for
    sub = tmp_path / "awq"
    sub.mkdir()
    (sub / "config.json").write_text(json.dumps(
        {"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32}}))
    g = torch.Generator().manual_seed(9)
    tensors, want = {}, copy.deepcopy(ref)
    for name, prm in ref.state_dict().items():
        if not name.startswith("model.layers."):
            tensors[name] = prm.to(torch.float16).contiguous()
            continue
        mod = name.rpartition(".")[0]
        if isinstance(ref.get_submodule(mod), torch.nn.Linear):
            o, i = prm.shape
            iw = torch.randint(0, 16, (i, o), generator=g)
            iz = torch.randint(0, 16, (i // 32, o), generator=g)
            s = (torch.rand(i // 32, o, generator=g) * 0.02).to(torch.float16)
            qw, qz = compact_tests.awq_pack(iw, iz)
            tensors.update({mod + ".qweight": qw, mod + ".qzeros": qz, mod + ".scales": s})
            new = ((iw - iz.repeat_interleave(32, 0)).to(torch.float16)
                   * s.repeat_interleave(32, 0)).t().to(torch.bfloat16)
        else:                                       # a norm, rescaled as AWQ folds it
            new = (prm.float() * (1.5 + torch.rand(prm.shape, generator=g))).to(torch.float16)
            tensors[name] = new
            new = new.to(torch.bfloat16)
        if int(name.split(".")[2]) >= 1:            # layer 0 stays exact (K = 1)
            with torch.no_grad():
                want.get_parameter(name).copy_(new)
    save_file(tensors, str(sub / "model.safetensors"))

    sizes, group = subspec_live.awq_layer_bytes(sub)
    assert group == 32 and set(sizes) == {0, 1, 2}
    engine = StreamingLosslessModel("fake/subspec", store, device="cuda",
                                    config=EngineConfig(io_prefetch_depth=1, resident_layers=1))
    try:
        layer_tiers = {k: t for k, t in engine._tier.items() if k.startswith("model.layers.")}
        assert all((t == "vram") == k.startswith("model.layers.0.") for k, t in layer_tiers.items())
        subspec_live.attach_substitutes(engine, sub, 1, group, "cuda")
        ids = torch.tensor([[3, 14, 15, 92, 65, 35]], device="cuda")
        read = engine.stats.bytes_read
        got = subspec_live.SubstituteDraftModel(engine)(input_ids=ids, use_cache=False).logits
        # drafting reads no weights from disk: only the input tokens' embedding rows, which
        # the engine gathers on demand for its own passes too
        assert engine.stats.bytes_read - read <= ids.numel() * cfg.hidden_size * 2
        with torch.no_grad():
            expect = want.to("cuda")(input_ids=ids, use_cache=False).logits
            exact = ref.to("cuda")(input_ids=ids, use_cache=False).logits
        assert torch.equal(got, expect)          # layer 0 shared, layers 1-2 AWQ as wholes
        assert not torch.equal(got, exact)
        assert torch.equal(engine.forward_logits(ids), exact)   # the verifier is untouched
        lm = CausalLM(subspec_live.SubstituteDraftModel(engine), "subspec-live", topk=4)
        assert lm.device.type == "cuda" and lm.dtype == torch.bfloat16
        assert lm.prefill(ids[0].tolist(), 3).length == ids.shape[1]
        with pytest.raises(RuntimeError):        # resident layers are never substituted
            subspec_live.attach_substitutes(engine, sub, 0, group, "cuda")
    finally:
        engine.close()

"""W12 planes (ENGINE_BITSPLIT_DESIGN.md, phase E1): exact round trip, draft view equal to
the truncated 3-bit high bits, FP8 view equal to the draft view."""
from __future__ import annotations

import pytest
import torch

from afterimage.runtime.w12 import decode, draft_view, encode, fp8_view
from afterimage.speclab.hibits import split


def every_bf16(cols: int = 256) -> torch.Tensor:
    p = torch.arange(65536, dtype=torch.int32)
    p = torch.where(p >= 0x8000, p - 0x10000, p).to(torch.int16)
    return p.view(torch.bfloat16).reshape(-1, cols)


def weights(rows=64, cols=257, seed=0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(rows, cols, generator=g) * 0.02).to(torch.bfloat16)
    w[0, 0], w[1, 1], w[2, 2] = 0.0, -0.0, float("inf")
    w[3, 3], w[4, 4] = float("nan"), 1e-40          # nan, denormal
    w[5, 5], w[6, 6] = 3.0e4, -7.5                  # far outside the row's window
    return w


@pytest.mark.parametrize("w", [every_bf16(), every_bf16(255 + 1).T.contiguous(), weights()],
                         ids=["all-patterns", "all-patterns-transposed", "gaussian+specials"])
def test_round_trip_is_exact(w):
    pl = encode(w)
    assert torch.equal(decode(pl).view(torch.int16), w.view(torch.int16))


@pytest.mark.parametrize("w", [every_bf16(), weights()], ids=["all-patterns", "gaussian"])
def test_draft_view_is_the_truncated_three_bit_view(w):
    assert torch.equal(draft_view(encode(w)).view(torch.int16),
                       split(w, 3, "trunc")[0].view(torch.int16))


@pytest.mark.parametrize("shape", [(64, 257), (1, 1), (3, 2), (513, 96), (40, 4097)])
@pytest.mark.parametrize("exact", [True, False], ids=["exact", "draft"])
def test_fast_reconstruction_matches_the_reference_bit_for_bit(shape, exact, monkeypatch):
    from afterimage.runtime import w12
    monkeypatch.setattr(w12, "FAST_BLOCK_ELEMS", 1000)   # many blocks, ragged last block
    w = weights(*shape) if shape[0] > 6 and shape[1] > 6 else \
        (torch.randn(*shape) * 0.02).to(torch.bfloat16)
    pl = encode(w)
    ref = pl.b if exact else None
    assert torch.equal(w12._reconstruct(pl, ref).view(torch.int16),
                       w12._reconstruct_reference(pl, ref).view(torch.int16))


def test_fast_reconstruction_on_every_pattern_both_paths():
    from afterimage.runtime import w12
    for w in (every_bf16(), every_bf16(255 + 1).T.contiguous()):
        pl = encode(w)
        for ref in (pl.b, None):
            assert torch.equal(w12._reconstruct(pl, ref).view(torch.int16),
                               w12._reconstruct_reference(pl, ref).view(torch.int16))


def test_fp8_view_equals_the_draft_view_in_the_window():
    w = weights(rows=32, cols=128)
    pl = encode(w)
    fp8, scale = fp8_view(pl)
    approx = fp8.float() * scale[:, None]
    want = draft_view(pl).float()
    inwin = torch.ones(w.numel(), dtype=torch.bool)
    inwin[pl.esc_idx] = False
    inwin = inwin.reshape(w.shape)
    assert not torch.isnan(approx[inwin]).any()
    assert torch.equal(approx[inwin], want[inwin])
    assert (approx[~inwin] == 0).all()               # escapes read as 0 in the FP8 view


def test_layout_costs_about_twelve_bits_with_rare_escapes():
    w = (torch.randn(512, 1024, generator=torch.Generator().manual_seed(1)) * 0.02)
    pl = encode(w.to(torch.bfloat16))
    assert pl.escape_rate < 1e-3
    assert 12.0 <= pl.bits_per_weight() < 12.1
    assert pl.ae.dtype == torch.uint8 and pl.b.shape == (512, 512)


@pytest.mark.parametrize("family,tie", [("qwen3", False), ("qwen3", True), ("llama", False)])
def test_converted_store_shares_draft_planes_and_restores_exact_logits(tmp_path, family, tie):
    import collections
    import copy
    import json

    from transformers import AutoModelForCausalLM, LlamaConfig, Qwen3Config

    from afterimage.runtime.binstore import BinaryWeightWriter, blobref_to_dict, verify_store
    from afterimage.runtime.config import EngineConfig
    from afterimage.runtime.streaming_engine import CURRENT_SCHEMA_VERSION, StreamingLosslessModel
    from afterimage.runtime.vram_planner import DEFAULT_ACTIVATION_SLACK_BYTES
    from afterimage.runtime.w12 import RECONSTRUCTION_BLOCK_ELEMS
    from afterimage.runtime.w12_store import W12DraftModel, convert_store
    from afterimage.speclab.live import LiveTarget, tree_inputs
    from afterimage.speclab.live_comparison import replay_verifier
    from afterimage.speclab.models import CausalLM
    from afterimage.speclab.tree import DraftTree

    shape = dict(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                 num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                 tie_word_embeddings=tie)
    cfg = (Qwen3Config(**shape) if family == "qwen3" else LlamaConfig(
        **shape, rope_theta=500000.0, rope_scaling={
            "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
            "high_freq_factor": 4.0, "original_max_position_embeddings": 16}))
    torch.manual_seed(4)
    reference = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16).eval()
    checkpoint = tmp_path / "checkpoint"
    cfg.save_pretrained(checkpoint)
    state = reference.state_dict()
    if tie:
        state.pop("lm_head.weight")
    standard = tmp_path / "standard"
    standard.mkdir()
    tensors = {}
    with BinaryWeightWriter(standard / "weights.bin") as writer:
        for key, tensor in state.items():
            raw = blobref_to_dict(writer.write(tensor.view(torch.int16).numpy()))
            tensors[key] = {"shape": list(tensor.shape), "orig_bytes": raw["nbytes"],
                            "comp_bytes": raw["nbytes"], "dtype": "bfloat16",
                            "compressed": False, "blobs": {"raw": raw}}
    (standard / "manifest.json").write_text(json.dumps({
        "schema_version": CURRENT_SCHEMA_VERSION, "model_id": "fake/qwen3", "tensors": tensors,
        "tied": tie, "total_orig_bytes": sum(meta["orig_bytes"] for meta in tensors.values()),
    }), encoding="utf-8")

    store = tmp_path / "converted"
    manifest = convert_store(standard, store, log=lambda _: None)
    assert verify_store(store) == (True, [])
    base_bytes = 0
    groups = collections.Counter()
    for key, meta in manifest["tensors"].items():
        if "w12_base" in meta:
            base_bytes += sum(ref["nbytes"] for ref in meta["w12_base"].values())
            groups[key.split(".")[2] if key.startswith("model.layers.") else key] += meta["orig_bytes"]
        else:
            base_bytes += meta["orig_bytes"]
    workspace = max(groups.values()) + 40 * RECONSTRUCTION_BLOCK_ELEMS + DEFAULT_ACTIVATION_SLACK_BYTES
    budget = (base_bytes + workspace + 1) / 1e9
    tree = DraftTree()
    tree.add_path([4, 5])
    tree.add_path([4, 6])
    prefix = [1, 2, 3]
    ids, mask, pos = tree_inputs(prefix, tree, "cpu", torch.bfloat16)
    with torch.no_grad():
        want = reference(ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        draft_reference = copy.deepcopy(reference)
        for key, meta in manifest["tensors"].items():
            if "w12_base" in meta:
                param = draft_reference.get_parameter(key)
                param.copy_(split(param, 3, "trunc")[0])
        expected_draft = draft_reference(torch.tensor([prefix]), use_cache=True).logits

    with StreamingLosslessModel("fake/qwen3", store, "cpu", source_dir=checkpoint,
                                config=EngineConfig(vram_budget_gb=budget)) as engine:
        layout = engine.representation_summary()
        assert layout["streamed_refinement_bytes"] > 0
        before = engine.stats.bytes_read
        draft = CausalLM(W12DraftModel(engine))
        ctx = draft.prefill(prefix[:2], 2)
        draft.extend_prefill(ctx, prefix[2:])
        assert engine.stats.bytes_read == before
        with torch.no_grad():
            assert torch.equal(draft.model(input_ids=torch.tensor([prefix]), use_cache=True).logits,
                               expected_draft)
        assert torch.equal(engine.forward_logits(ids, attention_mask=mask, position_ids=pos), want)
        assert engine.stats.bytes_read - before == layout["streamed_refinement_bytes"]
        test_tree = {"prefix": prefix, "tokens": tree.tokens, "parents": tree.parents}
        rows = replay_verifier(LiveTarget.from_engine(engine), {"tiny": {"trees": [test_tree]}}, 1)
        assert rows["tiny"][0]["nodes"] == len(tree)
    with StreamingLosslessModel("fake/qwen3", standard, "cpu", source_dir=checkpoint) as engine:
        base_rows = replay_verifier(LiveTarget.from_engine(engine), {"tiny": {"trees": [test_tree]}}, 1)
        assert base_rows["tiny"][0]["logit_sha256"] == rows["tiny"][0]["logit_sha256"]

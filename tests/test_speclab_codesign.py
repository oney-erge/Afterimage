"""M26 co-design: the pass-time model, drafter curves and the joint optimizer, on
synthetic measurements whose right answer is known."""
from __future__ import annotations

import json

import pytest

from afterimage.speclab import codesign
from afterimage.speclab.codesign import (GB, Drafter, Geometry, StreamFit, fit_streams,
                                         optimize, transfer_hibits)

NS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
TOTAL = 20.0  # GB compressed
F, B_S_PER_GB, K = 0.5, 0.5, 0.05  # fixed s, streaming s/GB, compute s per token


def write_h19(path, budget_gb, reserve_gb=2.0, form="max"):
    streamed = TOTAL - (budget_gb - reserve_gb)
    rows = []
    for n in NS:
        stream, work = B_S_PER_GB * streamed, K * n
        wall = F + (max(stream, work) if form == "max" else stream + work)
        for rep in range(3):
            rows.append({"candidate_positions": n, "verification_sweep_seconds": wall,
                         "io_seconds": stream, "decode_seconds": 0.0,
                         "compute_seconds": work, "bytes_read": streamed * GB,
                         "repeat": rep, "case_id": "a"})
    path.write_text(json.dumps({"vram_budget_gb": budget_gb, "rows": rows}), encoding="utf-8")
    return str(path)


def geom():
    return Geometry(total_bytes=TOTAL * GB, n_layers=40, layer_bytes=0.45 * GB,
                    other_bytes=2 * GB, exponent_bits=2.6, model="m/target")


def drafter(name, gb, taus, ds=0.01):
    ns = [16, 32, 64, 128]
    return Drafter(name=name, vram_gb=gb, ns=ns, tau=taus, draft_s=[ds * n for n in ns],
                   planner_s=[0.0] * 4)


def test_stream_fit_reproduces_the_measured_budget(tmp_path):
    fit = StreamFit.from_h19(write_h19(tmp_path / "a.json", 8.0))
    assert fit.b * GB == pytest.approx(B_S_PER_GB)
    assert fit.fixed == pytest.approx(F)
    for n in (1, 64, 512):
        want = F + max(B_S_PER_GB * 14.0, K * n)
        assert fit.predict(n, 14.0 * GB, "sum") == pytest.approx(want, rel=1e-6)
        assert fit.predict(n, 14.0 * GB, "max") == pytest.approx(want, rel=1e-6)
    # fewer streamed bytes: the max form stops at the computation floor, sum does not
    assert fit.predict(512, 2.0 * GB, "max") == pytest.approx(F + K * 512)


def test_pipelined_read_and_decode_set_the_rate_by_the_slower_stage(tmp_path):
    """Measured on the 5090: read 10.3 s + decode 2.4 s exceed the 10.7 s pass."""
    rows = [{"candidate_positions": n, "verification_sweep_seconds": 10.7, "io_seconds": 10.3,
             "decode_seconds": 2.4, "compute_seconds": 0.0, "bytes_read": 14.67 * GB}
            for n in (1, 64)]
    p = tmp_path / "h19.json"
    p.write_text(json.dumps({"vram_budget_gb": 8, "rows": rows}), encoding="utf-8")
    fit = StreamFit.from_h19(p)
    assert fit.b * GB == pytest.approx(10.3 / 14.67)
    assert fit.fixed == pytest.approx(0.4, abs=1e-6)


@pytest.mark.parametrize("truth", ["max", "sum"])
def test_two_budgets_fit_b_and_pick_the_true_form(tmp_path, truth):
    paths = [write_h19(tmp_path / "a.json", 8.0, form=truth),
             write_h19(tmp_path / "b.json", 16.0, form=truth)]
    fits, info = fit_streams(paths)
    assert info["b_s_per_gb"] == pytest.approx(B_S_PER_GB, rel=0.05)
    assert info["form"] == truth


def test_joint_choice_spends_memory_on_the_drafter_once_compute_bound(tmp_path):
    fit = StreamFit.from_h19(write_h19(tmp_path / "a.json", 8.0))
    small = drafter("small", 1.2, [2.5, 3.0, 3.4, 3.7])
    big = drafter("big", 8.0, [5.5, 7.0, 9.0, 10.5])
    res = optimize(geom(), [fit], [small, big], [8.0, 20.0], forms=("max",))
    low, high = res["budgets"]["8.0"]["forms"]["max"], res["budgets"]["20.0"]["forms"]["max"]
    assert res["sequential_drafter"] == "small"
    assert low["best"]["drafter"] == "small"      # the big drafter does not fit at 8 GB
    assert high["best"]["drafter"] == "big"
    assert high["joint_over_sequential"] > 1.1
    # the sequential choice put 16.8 GB into placement, but its passes are compute-bound
    assert high["sequential"]["compute_bound"]
    assert high["sequential"]["resident_gb"] > high["sequential"]["useful_resident_gb"]
    md = codesign.report(res, geom(), {"b_s_per_gb": 0.5, "budgets_gb": [8.0]}, [small, big])
    assert "joint gain" in md and "big" in md


def test_high_bits_drafter_needs_its_planes_resident(tmp_path):
    fit = StreamFit.from_h19(write_h19(tmp_path / "a.json", 8.0))
    g = geom()
    hb = g.high_bytes(3)
    assert hb == pytest.approx(TOTAL * GB * 6.6 / 10.6)
    hi = Drafter(name="target-hi3", vram_gb=0.0, ns=[16, 32, 64, 128], tau=[5, 6, 7, 7.5],
                 draft_s=[0.1] * 4, planner_s=[0.0] * 4, resident_bytes_needed=hb)
    small = drafter("small", 1.2, [2.5, 3.0, 3.4, 3.7])
    res = optimize(g, [fit], [small, hi], [8.0, 20.0], forms=("max", "sum"))
    assert res["budgets"]["8.0"]["forms"]["max"]["best"]["drafter"] == "small"
    assert res["budgets"]["20.0"]["forms"]["max"]["best"]["drafter"] == "target-hi3"


def test_transfer_scales_tokens_by_the_proxy_ratio_and_time_by_bytes():
    hi8 = drafter("q8-hi3", 0.0, [4.0, 5.0, 6.0, 6.5], ds=0.02)
    base8 = drafter("qwen3-0.6b", 1.2, [2.0, 2.5, 3.0, 3.25])
    base14 = drafter("qwen3-0.6b", 1.2, [1.8, 2.2, 2.6, 2.9])
    d = transfer_hibits(hi8, base8, base14, geom(), 3, proxy_bf16_gb=16.38)
    assert d.tau == pytest.approx([1.8 * 2, 2.2 * 2, 2.6 * 2, 2.9 * 2])
    scale = geom().high_bytes(3) / (16.38 * GB)
    assert d.draft_s == pytest.approx([0.02 * n * scale for n in [16, 32, 64, 128]])
    assert d.resident_bytes_needed == pytest.approx(geom().high_bytes(3))


def test_truncated_and_rounded_high_bits_keep_separate_names():
    """Regression (stage 3, 2026-12-06): q8b-hi3t (truncated, as the engine stores the
    planes) and q8b-hi3 (rounded) were both named '<target>-hi3', so one curve
    silently replaced the other in the co-design table."""
    assert codesign.hi_tag("qwen3-8b-hi3t") == (3, "t")
    assert codesign.hi_tag("qwen3-8b-hi0") == (0, "")
    assert codesign.hi_tag("qwen3-1.7b") is None
    hi8 = drafter("q8-hi3t", 0.0, [4.0, 5.0, 6.0, 6.5], ds=0.02)
    base8 = drafter("qwen3-0.6b", 1.2, [2.0, 2.5, 3.0, 3.25])
    base14 = drafter("qwen3-0.6b", 1.2, [1.8, 2.2, 2.6, 2.9])
    t = transfer_hibits(hi8, base8, base14, geom(), 3, 16.38, suffix="t")
    r = transfer_hibits(hi8, base8, base14, geom(), 3, 16.38)
    assert t.name.endswith("-hi3t") and r.name.endswith("-hi3") and t.name != r.name


def test_drafter_curve_from_a_cell_summary(tmp_path):
    methods = {}
    for k, tau in ((32, 3.0), (64, 3.5), (128, 3.9)):
        methods["specexec:k=%d,b=%d" % (k, k // 8)] = {
            "tau": tau, "nodes_per_pass": float(k),
            "profiles": {"stream-measured": {"seconds_per_token": 4.0 / tau,
                                             "breakdown_share": {"target": 0.9, "draft": 0.08,
                                                                 "planner": 0.02}}}}
    methods["specexec:k=64,b=8,calls=4"] = methods["specexec:k=64,b=8"]
    methods["chain:k=8"] = {"tau": 2.0, "nodes_per_pass": 8.0, "profiles": {}}
    summary = {"meta": {"cell": "q14b-d0.6", "target_model": "Qwen/Qwen3-14B",
                        "drafts": ["Qwen/Qwen3-0.6B"], "sources": ["qwen3-0.6b"]},
               "eval": {"methods": methods}}
    p = tmp_path / "summary.json"
    p.write_text(json.dumps(summary), encoding="utf-8")
    d = codesign.drafter_from_cell(p)
    assert d.name == "qwen3-0.6b" and d.vram_gb == pytest.approx(1.19)
    assert d.ns == [32.0, 64.0, 128.0] and d.tau == [3.0, 3.5, 3.9]
    assert d.draft_s == pytest.approx([0.32] * 3)


def test_geometry_from_a_store_manifest(tmp_path):
    manifest = {"model_id": "m/x", "tensors": {
        "model.layers.0.mlp.up_proj.weight": {"shape": [100, 100], "comp_bytes": 13250},
        "model.layers.1.mlp.up_proj.weight": {"shape": [100, 100], "comp_bytes": 13250},
        "lm_head.weight": {"shape": [50, 100], "comp_bytes": 6625}}}
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(manifest), encoding="utf-8")
    g = Geometry.from_manifest(p)
    assert g.n_layers == 2 and g.total_bytes == 33125 and g.other_bytes == 6625
    assert g.exponent_bits == pytest.approx(2.6)

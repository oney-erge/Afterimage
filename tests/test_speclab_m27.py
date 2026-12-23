"""CPU tests for the M27 study. All measured stages are substituted with tiny fixtures."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from afterimage.speclab import checkpoint_audit, m27
from afterimage.speclab.live_comparison import pin_refinement, tier_comparison
from afterimage.speclab.planners import make_planner


def test_scan_guard_requires_exclusive_access_and_memory(monkeypatch, tmp_path):
    monkeypatch.setenv("GPU_GUARD_DIR", str(tmp_path))
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    now = checkpoint_audit.time.time()
    heartbeat = tmp_path / "heartbeat.json"
    for t, free, reason in [(now - 61, 34, "current"), (now, 9, "RAM"), (now, 34, None)]:
        heartbeat.write_text(json.dumps({"time_unix": t, "ram_free_gib": free, "state": "run"}))
        if reason:
            with pytest.raises(RuntimeError, match=reason):
                checkpoint_audit.check_scan_guard()
        else:
            checkpoint_audit.check_scan_guard()
    (jobs / "other.json").write_text("{}")
    with pytest.raises(RuntimeError, match="empty"):
        checkpoint_audit.check_store("never-open", tmp_path)
    (tmp_path / "PAUSE").write_text("")
    with pytest.raises(RuntimeError, match="marker"):
        checkpoint_audit.check_scan_guard()


def test_scan_guard_requires_windows_path_on_wsl(monkeypatch):
    monkeypatch.setenv("WSL_DISTRO_NAME", "test")
    monkeypatch.delenv("GPU_GUARD_DIR", raising=False)
    with pytest.raises(RuntimeError, match="GPU_GUARD_DIR"):
        checkpoint_audit.check_scan_guard()


def test_cpu_preparation_cannot_enter_timing(monkeypatch, tmp_path):
    monkeypatch.setattr(m27, "OUT", tmp_path)
    monkeypatch.setattr(m27, "prepare", lambda _: {"models": {"8": {}, "14": {}}})
    monkeypatch.setattr(m27, "check_ready", lambda *_: None)
    monkeypatch.setattr(m27, "execute", lambda *_a, **_k: pytest.fail("attempted GPU work"))

    def schedule(size, cfg, folder):
        folder.mkdir()
        return {"size": size}

    monkeypatch.setattr(m27, "cpu_schedule", schedule)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    assert m27.run(SimpleNamespace(execute=False, campaign=tmp_path)) == 0
    assert m27.load(tmp_path / "14b/schedule-v2.json") == {"size": 14}


def test_every_matched_pair_alternates_order_and_has_disjoint_prompts():
    prompts = [SimpleNamespace(case_id=str(i), task=str(i % 6), text=str(i)) for i in range(48)]
    m27.validate_prompts(prompts, set())
    with pytest.raises(ValueError, match="leakage"):
        m27.validate_prompts(prompts, {"7"})
    for name in ("layer", "small", "awq"):
        orders = m27.stage_arms(14, name)
        assert len(orders) == 8
        for rival in {name, "layer"}:
            assert sum(r.index("split") < r.index(rival) for r in orders) == 4


def test_actual_cli_parses_all_arm_and_tier_commands(monkeypatch, tmp_path):
    from scripts import speclab

    monkeypatch.setattr(speclab, "cmd_live", lambda args: args)
    monkeypatch.setattr(speclab, "cmd_verify_pair", lambda args: args)
    cfg = {"store": str(tmp_path), "context": 2673}
    for name, method in m27.METHOD.items():
        cmd = m27.live_args(8, cfg, name, {"layer_count": 19}, Path("ref"), tmp_path,
                            [method], 6, 512)
        args = speclab.main(list(map(str, cmd[1:])))
        assert args.min_context == 2673 and args.natural_eos and args.cold
        assert args.methods == method and args.total_vram_gb == 13
        assert (args.subspec_layers == 19) == (name == "layer")
    probe = speclab.main(list(map(str, m27.probe_args(14, cfg, tmp_path, tmp_path)[1:])))
    assert probe.w12_host_gb == 8 and probe.repeats == 2 and probe.cold
    assert probe.min_context == 2673 and probe.total_vram_gb == 20
    assert len({make_planner(m).name for m in m27.m30_methods()}) == 15
    assert all(make_planner(m).name == m for m in (*m27.CHAINS, *m27.m30_methods()))


def test_probe_rejects_unmatched_or_incomplete_work():
    cfg = dict(resident_base_bytes=10, gpu_refinement_bytes=2, workspace_bytes=3,
               streamed_refinement_bytes=8, host_refinement_bytes=0)
    row = dict(nodes=3, prefix_tokens=5, h2d_bytes=8, bytes_read=8, target_seconds=3,
               flags=[], logit_sha256="s")
    ssd = {"placement": cfg, "gpu_low": ["head"], "passes": {"i": [row]}}
    host = {"placement": dict(cfg, streamed_refinement_bytes=0, host_refinement_bytes=8),
            "pinned_bytes": 8, "gpu_low": ["head"],
            "passes": {"i": [dict(row, bytes_read=0, target_seconds=2)]}}
    both = [{"w12": ssd, "pinned": host}]
    result = tier_comparison(both)
    assert result["additional_seconds_per_pass"] == 1 and result["ssd_over_pinned"] == 1.5
    row["logit_sha256"] = "different"
    assert tier_comparison(both)["ssd_over_pinned"] is None
    host["gpu_low"] = ["other"]
    with pytest.raises(ValueError, match="placement"):
        tier_comparison(both)
    with pytest.raises(ValueError, match="RAM"):
        pin_refinement(SimpleNamespace(representation_summary=lambda: dict(cfg, policy="w12_split")))


def test_caps_require_complete_reference_or_eos():
    prompts = [dict(id="a", task="t", tokens=[3])]
    row = dict(case_id="a", task="t", prompt_token_ids=[3], generated_token_ids=[2, 1])
    ref = dict(target_model=m27.model(8), temperature=0, corpus=[row])
    m27.validate_ref(ref, prompts, 8, [1], 8)
    row["generated_token_ids"] = [4]
    with pytest.raises(ValueError, match="truncated"):
        m27.validate_ref(ref, prompts, 8, [1], 8)


def test_layout_and_shape_interaction_uses_rates_and_the_same_prompts():
    def rows(seconds):
        return {"a": {"committed_tokens": 4, "request_seconds": seconds}}

    split = {m: rows(4) for m in m27.CHAINS}
    layer = {m: rows(6) for m in m27.CHAINS}
    split[m27.TREE] = rows(2)
    layer[m27.TREE] = rows(4)
    result = m27.compare_shapes(split, layer)[m27.CHAINS[0]]
    assert result["ratio_of_ratios"] == pytest.approx(2 / 1.5)
    assert result["same_length_cases"] == 1
    layer[m27.TREE] = {}
    with pytest.raises(ValueError, match="unpaired"):
        m27.compare_shapes(split, layer)


def test_reference_model_limits_are_enforced_without_loading_weights(monkeypatch):
    import transformers

    from afterimage.speclab.models import CausalLM

    def load(name, **params):
        assert params["max_memory"][0] == 18 * 2 ** 30
        assert params["local_files_only"] and params["device_map"] == "auto"
        return SimpleNamespace(hf_device_map={"head": "disk"})

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)
    with pytest.raises(ValueError, match="disk"):
        CausalLM.reference("tiny", 18)
    with pytest.raises(ValueError, match="GiB"):
        CausalLM.reference("tiny", 25)


def test_guard_marker_prevents_any_launch(monkeypatch, tmp_path):
    monkeypatch.setattr(m27, "OUT", tmp_path)
    monkeypatch.setattr(m27.subprocess, "run", lambda *args, **kwargs: pytest.fail("unexpected launch"))
    (tmp_path / "STOP").write_text("hold")
    with pytest.raises(ValueError, match="STOP"):
        m27.gpu(["not-a-command"])


@pytest.mark.parametrize("winner", ["layer", "small"])
def test_confirmation_end_to_end_with_mocked_processes(tmp_path, monkeypatch, winner):
    monkeypatch.setattr(m27, "OUT", tmp_path)
    prompts = [dict(id=str(i), task=str(i % 6), tokens=[i]) for i in range(48)]
    m27.save(tmp_path / "inputs-8b.json", prompts)
    cfg = dict(store="store", eos=[7], context=2673, source_sha256="abc")
    selection = dict(selected=winner, layer_count=19, orders=m27.stage_arms(8, winner),
                     graph={arm: False for arm in m27.METHOD})
    dest = tmp_path / "8b"
    dest.mkdir()
    calls = []

    def fake(cmd, *args):
        cmd = list(map(str, cmd))
        calls.append(cmd[1])

        def arg(key):
            return cmd[cmd.index(key) + 1]

        if cmd[1] == "corpus":
            data = [dict(case_id=p["id"], task=p["task"], prompt_token_ids=p["tokens"],
                         generated_token_ids=[1, 7]) for p in prompts]
            m27.save(Path(arg("--out")), dict(target_model=m27.model(8), temperature=0, corpus=data))
            return
        ref = Path(arg("--corpus"))
        if cmd[1] == "live":
            out = Path(arg("--out"))
            meta = dict(natural_eos=True, target_store_sha256="abc", context_reserve=2673,
                        vram_cap_gb=13, cache="cold", corpus_sha256=m27.digest(ref))
            m27.save(out / "live_summary.json", dict(target=m27.model(8), temperature=0, metadata=meta))
            rows = [dict(method=arg("--methods"), case_id=c["case_id"], committed_tokens=2,
                         requested_tokens=512, generated_token_ids=[1, 7], complete=True,
                         reference_sequence_match=True, reference_tokens_checked=2,
                         reference_divergences=0, flags=[], peak_allocated_bytes=10, other_mismatches=0,
                         request_seconds=1 if "--bitsplit" in cmd else 2)
                    for c in m27.load(ref)["corpus"]]
            (out / "live_requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        else:
            assert cmd[1] == "afterimage.speclab.output_audit"
            rows = [dict(case_id=p["id"], checked=2, complete=True, mismatches=0,
                         reference_sequence_match=True) for p in prompts]
            m27.save(Path(arg("--output")), dict(corpus_sha256=m27.digest(ref), results=rows,
                     requests_sha256=m27.digest(Path(arg("--run")) / "live_requests.jsonl")))

    monkeypatch.setattr(m27, "gpu", fake)
    m27.confirmation(8, cfg, selection, dest)
    report = m27.load(dest / "confirmation.json")
    assert report["full_agreement"] and report["decisions"][winner]["throughput_ratio"] == 2
    assert calls.count("live") == 8 * len(selection["orders"][0])
    calls.clear()
    m27.confirmation(8, cfg, selection, dest)
    assert calls == []
    merged = dest / "merged/split/live_requests.jsonl"
    merged.write_text("broken\n")
    with pytest.raises(ValueError, match="changed"):
        m27.confirmation(8, cfg, selection, dest)


def test_device_map_of_a_model_on_one_device():
    """transformers records hf_device_map only for a model spread over several devices; an
    8B reference that fits on the GPU has none, and the audit must still read its placement."""
    import torch

    from afterimage.speclab.models import device_map

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
    assert device_map(model) == {"": "cpu"}
    model.hf_device_map = {"0": 0, "1": "cpu"}
    assert device_map(model) == {"0": 0, "1": "cpu"}

"""The Llama 3.1 8B driver (speclab/m27_llama.py) handles an arm that runs out of memory as
the Qwen3 pilot did: first without CUDA graphs, then layer substitution one layer smaller,
each attempt in a fresh folder with the failed one kept beside it."""
from __future__ import annotations

import json
import pathlib

import pytest

from afterimage.speclab import m27_llama as m


def _setup(tmp_path, monkeypatch, failures):
    monkeypatch.setattr(m, "OUT", tmp_path)
    ref = tmp_path / "reference.json"
    ref.write_text(json.dumps({"corpus": [{}] * 6}))
    calls = []

    def fake_gpu(args, graph=True, shell=False, log=None):
        k = args[args.index("--subspec-layers") + 1] if "--subspec-layers" in args else None
        calls.append((graph, k))
        dest = pathlib.Path(args[args.index("--out") + 1])
        if len(calls) <= failures:
            with open(log, "a", encoding="utf-8") as f:
                f.write("torch.OutOfMemoryError: CUDA out of memory\n")
            return 1
        (dest / "live_summary.json").write_text("{}")
        return 0

    monkeypatch.setattr(m, "gpu", fake_gpu)
    monkeypatch.setattr(m, "validated_rows", lambda *a: {"rows": 6})
    cfg = {"store": "/stores/llama", "context": 3000, "layers": {"start": 19, "minimum": 17}}
    return ref, calls, cfg


def test_an_arm_out_of_memory_drops_graphs_then_one_layer(tmp_path, monkeypatch):
    ref, calls, cfg = _setup(tmp_path, monkeypatch, failures=2)
    state = {}
    dest, rows = m.run_arm(cfg, "layer", ref, tmp_path / "pilot" / "layer", [m.TREE], 512, state)
    assert calls == [(True, 19), (False, 19), (False, 18)]
    assert state == {"graph": {"layer": False}, "k": 18}
    assert dest == tmp_path / "pilot" / "layer" and rows == {m.TREE: {"rows": 6}}
    assert (tmp_path / "pilot" / "layer.oom-1").is_dir() and (tmp_path / "pilot" / "layer.oom-2").is_dir()
    assert json.loads((tmp_path / "arm-state.json").read_text()) == state


def test_a_finished_arm_is_not_run_again_and_other_errors_stop(tmp_path, monkeypatch):
    ref, calls, cfg = _setup(tmp_path, monkeypatch, failures=0)
    state = {}
    m.run_arm(cfg, "split", ref, tmp_path / "split", [m.TREE], 512, state)
    m.run_arm(cfg, "split", ref, tmp_path / "split", [m.TREE], 512, state)
    assert calls == [(True, None)]

    def broken(args, graph=True, shell=False, log=None):
        with open(log, "a", encoding="utf-8") as f:
            f.write("ValueError: something else\n")
        return 1
    monkeypatch.setattr(m, "gpu", broken)
    with pytest.raises(RuntimeError, match="failed"):
        m.run_arm(cfg, "awq", ref, tmp_path / "awq", [m.METHOD["awq"]], 512, state)


def test_the_layer_count_stops_at_the_planner_fit_minus_one(tmp_path, monkeypatch):
    ref, calls, cfg = _setup(tmp_path, monkeypatch, failures=10)
    with pytest.raises(RuntimeError, match="out of memory without graphs at K = 17"):
        m.run_arm(cfg, "layer", ref, tmp_path / "layer", [m.TREE], 512, {})
    assert [k for _, k in calls] == [19, 19, 18, 17]

"""Guardrails (pause/resume, spill and throttle flags, provenance) and the progress
report."""
from __future__ import annotations

import json
import threading
import time

from afterimage.speclab import guard, progress


def test_pause_blocks_until_resumed(tmp_path):
    guard.pause_file(tmp_path).write_text("testing", encoding="utf-8")
    logs = []
    threading.Timer(0.3, lambda: guard.pause_file(tmp_path).unlink()).start()
    t0 = time.time()
    waited = guard.wait_if_paused(tmp_path, logs.append, poll=0.05)
    assert waited >= 0.25 and time.time() - t0 >= 0.25
    assert "paused (testing)" in logs[0] and "resumed" in logs[-1]
    assert guard.wait_if_paused(tmp_path, logs.append) == 0.0   # not paused: no wait


def test_spill_and_throttle_flags():
    ok = {"memory_used_mib": 10000, "memory_total_mib": 32607, "throttle_reasons": "0x4",
          "swap_used_gb": 1.0, "sm_clock_mhz": 2800, "util_percent": 90}
    assert guard.spill_flags(ok) == []                     # power cap alone is normal
    full = dict(ok, memory_used_mib=32300)
    assert any("vram_near_full" in f for f in guard.spill_flags(full))
    hot = dict(ok, throttle_reasons="0x0000000000000020")   # software thermal slowdown
    assert any("throttled" in f for f in guard.spill_flags(hot))
    after = dict(ok, swap_used_gb=2.0, sm_clock_mhz=1800)
    flags = guard.spill_flags(ok, after)
    assert any("swap_grew" in f for f in flags) and any("sm_clock_dropped" in f for f in flags)


def test_provenance_pins_code_models_and_environment():
    info = guard.provenance(models=["tiny:seed=0", "hibits:tiny:seed=0,m=2"])
    assert info["packages"]["torch"] and info["git"]["commit"]
    assert info["models"] == [{"model": "tiny:seed=0", "revision": "synthetic"}]
    code = info["code_sha256"]
    assert code["afterimage/speclab/guard.py"] and code["scripts/speclab.py"]
    json.dumps(info, default=str)


def _write_poc(base, h19_lines, campaign_lines, cells_done=()):
    base.mkdir(parents=True, exist_ok=True)
    (base / "h19.log").write_text("\n".join(h19_lines) + "\n", encoding="utf-8")
    (base / "campaign.log").write_text("\n".join(campaign_lines) + "\n", encoding="utf-8")
    plan = {"temperatures": [0.0], "methods": "paper", "cells": [
        {"id": "q14b-d0.6", "target": "Qwen/Qwen3-14B", "drafts": ["a"]},
        {"id": "q14b-d4", "target": "Qwen/Qwen3-14B", "drafts": ["b"], "methods": "core",
         "role": "drafter-check"}]}
    (base / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    for cid in cells_done:
        d = base / "cells" / cid / "T0"
        d.mkdir(parents=True, exist_ok=True)
        (d / "done.json").write_text(json.dumps({"seconds": 600, "flags": []}))


def test_progress_report_counts_h19_points_and_cell_prompts(tmp_path):
    h19 = ["vram_budget_gb=8.0 ram_budget_gb=None", "candidate counts: [1, 2, 4, 8]",
           "cases: ['a', 'b']", "  REPEAT 1/3  order=[1, 2]"] + \
          ["    positions=%-5d  sweep=12.0s  io=11s" % n for n in (1, 2, 4, 8, 1, 2)]
    log = ["2026-12-05 17:26:07 phase 0: waiting for the GPU",
           "2026-12-05 17:35:15 phase 0: GPU free and idle (28 GB+ for 10 minutes): starting",
           "2026-12-05 19:00:00 corpus q14b-d0.6 T=0: target Qwen/Qwen3-14B",
           "2026-12-05 19:05:00   [corpus 6/24] specbench-1 (qa): 50 prompt, 96 generated"]
    _write_poc(tmp_path, h19, log)
    text, frac = progress.report(tmp_path)
    assert "6/24 points" in text                           # 4 counts x 2 cases x 3 repeats
    assert "recording the target's text 6/24" in text
    assert "H19 sweep at 12 GB | 0 % | pending" in text
    assert 0 < frac < 0.5
    (tmp_path / "h19.json").write_text("{}")
    log += ["2026-12-05 20:00:00 run q14b-d0.6 T=0: 6 calibration + 18 evaluation prompts",
            "2026-12-05 20:10:00   [12/24] eval specbench-3 (qa): 40 passes, 96 tokens"]
    _write_poc(tmp_path, h19, log, cells_done=["q14b-d4"])
    text, frac2 = progress.report(tmp_path)
    assert "H19 sweep at 8 GB | 100 %" in text and "methods on prompt 12/24" in text
    assert "done in 10 min" in text and frac2 > frac
    guard.pause_file(tmp_path).write_text("x")
    assert "PAUSED" in progress.report(tmp_path)[0]
    assert progress.write(tmp_path).name == "PROGRESS.md"


def test_progress_flags_a_windows_spill(tmp_path):
    _write_poc(tmp_path, [], ["2026-12-05 17:26:07 phase 0: waiting"])
    (tmp_path / "gpu_memory_windows.csv").write_text(
        "time,dedicated_gb,shared_gb\n2026-12-05T17:51:33,12.0,0.15\n"
        "2026-12-05T18:00:00,31.5,2.40\n", encoding="utf-8")
    text, _ = progress.report(tmp_path)
    assert "SPILL" in text


def test_progress_covers_the_queue_and_ignores_earlier_runs(tmp_path):
    """Regression (2026-12-06): with follow-ups queued, the report said FINISHED at 76 %
    (chain.done of the first stage), listed none of the queued steps, and repeated a
    failure and a spill from the day before."""
    log = ["2026-12-05 17:26:07 phase 0: waiting for the GPU",
           "2026-12-05 17:35:15 phase 0: GPU free and idle: starting",
           "2026-12-05 18:00:00 FAILED q14b-d0.6 T=0: RuntimeError: old failure",
           "2026-12-06 14:40:56 plan: 2 cells x 1 temperatures, prompts specbench:30-34",
           "2026-12-06 14:41:40 run q14b-budget T=0: 6 calibration + 18 evaluation prompts",
           "2026-12-06 15:41:40   [12/24] eval specbench-3 (qa): 40 passes, 96 tokens"]
    _write_poc(tmp_path, [], log, cells_done=["q14b-d0.6", "q14b-d4"])
    (tmp_path / "h19.json").write_text("{}")
    (tmp_path / "h19-12gb.json").write_text("{}")
    (tmp_path / "chain.done").write_text("")
    (tmp_path / "chain.log").write_text("follow-up 0g start 2026-12-06T14:40:45-06:00\n"
                                        "stage 3: co-design exit 0 2026-12-05T10:00:00-06:00\n")
    (tmp_path / "gpu_memory_windows.csv").write_text(
        "time,dedicated_gb,shared_gb\n2026-12-05T18:00:00,31.5,2.40\n"
        "2026-12-06T14:41:00,11.6,0.20\n2026-12-06T15:00:00,11.8,0.21\n", encoding="utf-8")
    queue = {"since": "2026-12-06 14:40:45", "done_marker": "stage3.done", "steps": [
        {"kind": "cell", "id": "q14b-budget", "target": "Qwen/Qwen3-14B", "role": "budget",
         "hours": 3.0},
        {"kind": "h19", "budget": 16, "hours": 0.7},
        {"kind": "chain", "label": "Co-design again", "done": "stage 3: co-design exit",
         "hours": 0.05}]}
    (tmp_path / "queue.json").write_text(json.dumps(queue), encoding="utf-8")
    text, frac = progress.report(tmp_path)
    assert "FINISHED" not in text and "**Queue: " in text and "Whole run: " in text
    assert "H19 sweep at 16 GB | 0 % | pending (about 0.7 h)" in text
    assert "methods on prompt 12/24 (eval) (about" in text           # measured pace
    assert "Co-design again | 0 % | pending" in text                  # older exit line ignored
    assert "FAILED" not in text and "SPILL" not in text and "no spill" in text
    assert text.count("Cell q14b-budget ") == 1 and 0 < frac < 1
    (tmp_path / "stage3.done").write_text("")
    assert "FINISHED" in progress.report(tmp_path)[0]


def test_free_drops_an_offloaded_model_instead_of_moving_it():
    """Regression (quick check 2026-12-05): moving an accelerate-offloaded model raised,
    and the 14B stayed on the GPU while the next cell timed its drafter."""
    from afterimage.speclab.campaign import _free, gpu_leftover_gb

    class Offloaded:
        hf_device_map = {"model.layers.0": 0, "model.layers.39": "cpu"}

        def to(self, device):
            raise RuntimeError("You can't move a model that has some modules offloaded")

    class Plain:
        moved = None

        def to(self, device):
            Plain.moved = device

    class LM:
        def __init__(self, model):
            self.model = model

    a, b = LM(Offloaded()), LM(Plain())
    _free(a, b, None)
    assert a.model is None and b.model is None and Plain.moved == "cpu"
    assert gpu_leftover_gb() >= 0.0


def _snap(foreign, used=10000, util=0):
    return {"memory_used_mib": used, "memory_total_mib": 32607, "util_percent": util,
            "throttle_reasons": "0x0", "swap_used_gb": 0.0, "sm_clock_mhz": 2000,
            "foreign_gib": foreign, "temperature_c": 50}


def test_an_intruder_program_is_flagged_and_waited_out(monkeypatch):
    """Regression (2026-12-05 20:36): Ollama took 18.6 GB mid-run; a memory-only guard
    with need 0 never noticed. Memory held by other programs above the baseline + 3 GiB
    is flagged, and ready_for_timing waits for it to go away."""
    assert guard.spill_flags(_snap(2.6), foreign_base=2.5) == []
    flags = guard.spill_flags(_snap(21.0), foreign_base=2.5)
    assert any("foreign_gpu_memory_before" in f for f in flags)
    snaps = iter([_snap(21.0), _snap(21.0), _snap(2.6)])
    monkeypatch.setattr(guard, "conditions", lambda: next(snaps))
    monkeypatch.setattr(guard.time, "sleep", lambda s: None)
    monkeypatch.setitem(__import__("sys").modules, "scripts.run_bounded_suite",
                        type("M", (), {"cool_down": staticmethod(lambda a, b: {})}))
    logs = []
    cond = guard.ready_for_timing(0.0, log=logs.append, foreign_base=2.5, max_wait_s=60,
                                  poll_s=0.0)
    assert cond["foreign_gib"] == 2.6 and cond["flags"] == []
    assert any("another program holds 21.0 GiB" in m for m in logs)


def test_gives_up_after_the_wait_and_records_the_flag(monkeypatch):
    monkeypatch.setattr(guard, "conditions", lambda: _snap(21.0))
    monkeypatch.setitem(__import__("sys").modules, "scripts.run_bounded_suite",
                        type("M", (), {"cool_down": staticmethod(lambda a, b: {})}))
    cond = guard.ready_for_timing(0.0, log=lambda m: None, foreign_base=2.5, max_wait_s=0.2,
                                  poll_s=0.05)
    assert any("foreign_gpu_memory" in f for f in cond["flags"])


def test_wait_for_idle_gpu_needs_a_streak_of_idle_checks(monkeypatch):
    seq = iter([{"memory_total_mib": 32607, "memory_used_mib": 20000, "util_percent": 40},
                {"memory_total_mib": 32607, "memory_used_mib": 2000, "util_percent": 0},
                {"memory_total_mib": 32607, "memory_used_mib": 20000, "util_percent": 0},
                {"memory_total_mib": 32607, "memory_used_mib": 2000, "util_percent": 0},
                {"memory_total_mib": 32607, "memory_used_mib": 2000, "util_percent": 1}])
    monkeypatch.setattr(guard, "gpu_snapshot", lambda: next(seq))
    monkeypatch.setattr(guard.time, "sleep", lambda s: None)
    st = guard.wait_for_idle_gpu(28, idle_minutes=2, log=lambda m: None)
    assert st["util_percent"] == 1                     # the busy checks reset the streak


def test_progress_lists_every_h19_budget(tmp_path):
    h19 = ["candidate counts: [1, 2]", "cases: ['a']", "vram_budget_gb=8.0 ram_budget_gb=None",
           "    positions=1      sweep=12.0s", "candidate counts: [1, 2]", "cases: ['a']",
           "vram_budget_gb=16.0 ram_budget_gb=None", "    positions=1      sweep=7.0s"]
    _write_poc(tmp_path, h19, ["2026-12-06 17:26:07 phase 0: GPU free and idle: starting"])
    (tmp_path / "h19.json").write_text("{}")
    (tmp_path / "h19-12gb.json").write_text("{}")
    text, _ = progress.report(tmp_path)
    assert "H19 sweep at 8 GB | 100 %" in text and "H19 sweep at 12 GB | 100 %" in text
    assert "H19 sweep at 16 GB" in text and "1/6 points" in text

"""Progress of a quick check or campaign: per-item percentages, bars, ETA, conditions.

Reads only append-only logs and finished-marker files (never ``status.json``, which a
reader can lock on /mnt/c and break the controller's atomic replace). Standard
library only, so it runs from Windows or WSL while the run goes on:

    python scripts/speclab.py status DIR            # print once
    python scripts/speclab.py watch DIR --every 300 # rewrite DIR/PROGRESS.md
"""
from __future__ import annotations

import csv
import datetime
import json
import pathlib
import re

# rough relative effort (hours on the 5090) per step, for the overall percentage only
WEIGHT = {"wait": 0.17, "h19": 0.75, "cell_all": 2.0, "cell_core": 0.3, "corpus_offload": 0.8,
          "corpus": 0.1, "verdicts": 0.02, "codesign": 0.02, "live": 0.6}
TS = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) ")


def _read(path: pathlib.Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def _bar(frac: float, width: int = 20) -> str:
    frac = max(0.0, min(1.0, frac))
    n = int(round(frac * width))
    return "[" + "#" * n + "-" * (width - n) + "]"


def _time(line: str):
    m = TS.match(line)
    return datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S") if m else None


def h19_sweeps(base: pathlib.Path) -> list[dict]:
    """One entry per sweep in h19.log: budget, points done/expected, latest pass time."""
    sweeps, cur = [], None
    # H19 prints its counts and prompts before the budget line: carry them forward
    seen = {"counts": 11, "cases": 1}
    for line in _read(base / "h19.log"):
        m = re.search(r"vram_budget_gb=([\d.]+|None)", line)
        if m:
            cur = {"budget": m.group(1), "done": 0, "repeats": 3, "last": None, **seen}
            sweeps.append(cur)
            continue
        if "candidate counts:" in line:
            seen["counts"] = len(re.findall(r"\d+", line.split(":", 1)[1]))
            if cur is not None and not cur["done"]:
                cur["counts"] = seen["counts"]
            continue
        if line.strip().startswith("cases:"):
            seen["cases"] = max(1, line.count("'") // 2)
            if cur is not None and not cur["done"]:
                cur["cases"] = seen["cases"]
            continue
        if cur is None:
            continue
        if "REPEAT" in line:
            r = re.search(r"REPEAT \d+/(\d+)", line)
            if r:
                cur["repeats"] = int(r.group(1))
        elif "positions=" in line:
            cur["done"] += 1
            cur["last"] = line.strip()
    for s in sweeps:
        s["expected"] = s["counts"] * s["cases"] * s["repeats"]
    return sweeps


def _cells(base: pathlib.Path) -> list[dict]:
    plan_path = base / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    else:  # quick check before its campaign starts
        try:
            from .campaign import PLANS
            plan = PLANS["poc"]
        except Exception:
            return []
    cells = [dict(c, temps=plan.get("temperatures", [0.0]),
                  methods_kind=c.get("methods", plan.get("methods"))) for c in plan["cells"]]
    # cells of earlier plans run in the same folder (follow-ups overwrite plan.json)
    known = {c["id"] for c in cells}
    for d in sorted((base / "cells").glob("*")):
        if d.name in known or not d.is_dir():
            continue
        meta = {}
        for s in d.glob("T*/run/summary.json"):
            meta = json.loads(s.read_text(encoding="utf-8")).get("meta", {})
        cells.insert(0, {"id": d.name, "target": meta.get("target_model", "?"),
                         "role": meta.get("role", ""), "temps": [0.0],
                         "methods_kind": "core" if meta.get("role") else "paper"})
    return cells


def _relaunch(log: list[str]) -> int:
    """Index of the latest launch header in campaign.log (-1 if none): a relaunch or a
    follow-up plan writes a new one, and only what follows it describes the current run."""
    return max((i for i, x in enumerate(log) if "quick-check campaign:" in x or
                " plan: " in x), default=-1)


def cell_progress(base: pathlib.Path, cell: dict, temp: float, log: list[str]) -> dict:
    d = base / "cells" / cell["id"] / ("T%g" % temp)
    tag = "%s T=%g" % (cell["id"], temp)
    if (d / "done.json").exists():
        done = json.loads((d / "done.json").read_text(encoding="utf-8"))
        return {"frac": 1.0, "detail": "done in %.0f min%s" % (
            done.get("seconds", 0) / 60,
            "; FLAGS: " + "; ".join(done["flags"]) if done.get("flags") else "")}
    started = [i for i, x in enumerate(log) if (" corpus %s" % tag) in x or
               (" run %s:" % tag) in x or ("corpus %s " % tag) in x]
    # a relaunch writes a new "campaign:" header; only the latest attempt counts
    relaunch = _relaunch(log)
    started = [i for i in started if i > relaunch]
    if not started:
        return {"frac": 0.0, "detail": "pending"}
    tail = log[started[0]:]
    began = _time(log[started[0]])
    corpus_frac = 1.0 if (d / "corpus.json").exists() else 0.0
    run_frac, detail = 0.0, "starting"
    for x in tail:
        m = re.search(r"\[corpus (\d+)/(\d+)\]", x)
        if m and corpus_frac < 1:
            corpus_frac = int(m.group(1)) / int(m.group(2))
            detail = "recording the target's text %s/%s" % m.groups()
        m = re.search(r"\[(\d+)/(\d+)\] (calib|eval) ", x)
        if m:
            run_frac = int(m.group(1)) / int(m.group(2))
            detail = "methods on prompt %s/%s (%s)" % (m.group(1), m.group(2), m.group(3))
        if ("FAILED %s" % tag) in x:
            return {"frac": 0.0, "detail": "FAILED: " + x.split("FAILED", 1)[1][:120]}
    return {"frac": 0.15 * corpus_frac + 0.85 * run_frac, "detail": detail, "began": began}


def windows_gpu_memory(base: pathlib.Path, since: datetime.datetime | None = None) -> dict | None:
    """Latest and peak Windows-side GPU memory (gpu_memory_windows.csv, logged by
    scripts/speclab_gpumem.ps1): shared usage growing means VRAM spilled to RAM.
    With ``since``, only samples from then on count (an earlier, already handled
    spill does not mark the current run)."""
    rows = []
    try:
        with (base / "gpu_memory_windows.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return None
    if since is not None:
        def stamp(r):
            try:
                return datetime.datetime.fromisoformat(r.get("time", ""))
            except ValueError:
                return None
        rows = [r for r in rows if (stamp(r) or since) >= since]
    if not rows:
        return None

    def gb(r, k):
        try:
            return float(r[k])
        except (KeyError, ValueError):
            return 0.0
    base_shared = gb(rows[0], "shared_gb")
    peak_shared = max(gb(r, "shared_gb") for r in rows)
    return {"dedicated_gb": gb(rows[-1], "dedicated_gb"), "shared_gb": gb(rows[-1], "shared_gb"),
            "peak_shared_gb": peak_shared, "spill": peak_shared > base_shared + 0.5,
            "samples": len(rows)}


def _queue(base: pathlib.Path) -> dict | None:
    """DIR/queue.json: the steps queued behind the current one (follow-up plans, H19
    budgets, chain steps), so the report covers the whole queue, not just plan.json.

    {"since": "2026-12-06 14:40:45", "done_marker": "stage3.done", "steps": [
        {"kind": "cell", "id": "q14b-long", "target": "Qwen/Qwen3-14B", "role": "long",
         "hours": 2.5},
        {"kind": "h19", "budget": 16, "hours": 0.7},
        {"kind": "chain", "label": "Co-design", "done": "co-design exit", "hours": 0.05}]}
    ``hours`` is the expected duration: the weight in the percentage and the ETA of a
    step not started yet (a running cell's ETA comes from its own measured pace)."""
    try:
        q = json.loads((base / "queue.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    q["since_dt"] = None
    if q.get("since"):
        try:
            q["since_dt"] = datetime.datetime.fromisoformat(q["since"])
        except ValueError:
            pass
    return q


def _h19_row(base: pathlib.Path, budget: str, fname: str, sweeps: list[dict]) -> tuple:
    s = next((x for x in sweeps if x["budget"] == budget), None)
    if (base / fname).exists():
        return 1.0, "done"
    if s:
        frac = s["done"] / max(1, s["expected"])
        last = re.search(r"positions=\s*(\d+)\s+sweep=([\d.]+)s", s["last"] or "")
        return frac, "%d/%d points%s" % (s["done"], s["expected"],
                                         "; last: %s tokens in %s s" % last.groups()
                                         if last else "")
    return 0.0, "pending"


def _chain_done(chain: list[str], needle: str, since) -> bool:
    for x in chain:
        if needle not in x:
            continue
        m = re.search(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", x)
        if since is None or not m or datetime.datetime.fromisoformat(m.group(1)) >= since:
            return True
    return False


def report(base) -> tuple[str, float]:
    """Markdown progress report and the overall fraction done."""
    base = pathlib.Path(base)
    log = _read(base / "campaign.log")
    chain = _read(base / "chain.log")
    queue = _queue(base)
    since = queue["since_dt"] if queue else None
    steps = queue.get("steps", []) if queue else []
    q_cells = {s["id"] for s in steps if s.get("kind") == "cell"}
    q_h19 = {"%.1f" % float(s["budget"]) for s in steps if s.get("kind") == "h19"}
    now = datetime.datetime.now()
    items = []  # (weight, frac, label, detail)
    is_poc = any(" phase 0: " in x for x in log)
    sweeps = h19_sweeps(base)
    if is_poc:
        started = any("GPU free and idle" in x or "H19 knee" in x for x in log)
        items.append((WEIGHT["wait"], 1.0 if started else 0.5, "Wait for an idle GPU",
                      "done" if started else "waiting"))
        budgets = {"8.0": "h19.json", "12.0": "h19-12gb.json"}  # the quick check's own two
        for f in sorted(base.glob("h19-*gb.json")):
            m = re.search(r"h19-([\d.]+)gb", f.name)
            budgets["%.1f" % float(m.group(1))] = f.name
        for sw in sweeps:
            if sw["budget"] not in ("None",) and sw["budget"] not in budgets:
                budgets[sw["budget"]] = "h19-%sgb.json" % ("%g" % float(sw["budget"]))
        for budget, fname in sorted(budgets.items(), key=lambda kv: float(kv[0])):
            if budget in q_h19:
                continue                                  # listed with the queue below
            frac, det = _h19_row(base, budget, fname, sweeps)
            items.append((WEIGHT["h19"], frac, "H19 sweep at %g GB" % float(budget), det))
    for cell in _cells(base):
        if cell["id"] in q_cells:
            continue
        for t in cell["temps"]:
            p = cell_progress(base, cell, t, log)
            w = WEIGHT["cell_core"] if cell["methods_kind"] == "core" else WEIGHT["cell_all"]
            if "14B" in cell["target"] and cell["id"].endswith("d0.6"):
                w += WEIGHT["corpus_offload"]
            label = "Cell %s (%s, %s)" % (cell["id"], cell["target"].split("/")[-1],
                                          cell.get("role") or "all methods")
            items.append((w, p["frac"], label, p["detail"]))
    if is_poc:
        cons = base / "consolidated"
        items.append((WEIGHT["verdicts"], 1.0 if (cons / "POC_VERDICTS.md").exists() else 0.0,
                      "Verdicts (POC_VERDICTS.md)", "done" if (cons / "POC_VERDICTS.md")
                      .exists() else "pending"))
        cd = cons / "codesign" / "CODESIGN.md"
        items.append((WEIGHT["codesign"], 1.0 if cd.exists() else 0.0,
                      "Co-design (codesign/CODESIGN.md)", "done" if cd.exists() else "pending"))
        live_log = _read(base / "live.stdout.log")
        runs = [x for x in live_log if x.startswith("[live]")]
        live_done = (base / "live" / "LIVE.md").exists()
        if chain or live_log:
            items.append((WEIGHT["live"], 1.0 if live_done else len(runs) / 6.0,
                          "Live check on the streamed 14B", "done" if live_done else
                          ("%d/6 method-prompt runs" % len(runs) if live_log else "pending")))
    # the queue: (weight = expected hours, frac, label, detail, hours left)
    queued = []
    for s in steps:
        kind, hours = s.get("kind"), float(s.get("hours", 0.5))
        left = None
        if kind == "cell":
            cell = {"id": s["id"], "target": s.get("target", "?")}
            p = cell_progress(base, cell, float(s.get("temperature", 0.0)), log)
            frac, det = p["frac"], p["detail"]
            if 0.05 <= frac < 1 and p.get("began"):
                left = (now - p["began"]).total_seconds() / 3600 * (1 - frac) / frac
            label = "Cell %s (%s, %s)" % (s["id"], cell["target"].split("/")[-1],
                                          s.get("role") or "all methods")
        elif kind == "h19":
            budget = "%.1f" % float(s["budget"])
            frac, det = _h19_row(base, budget, "h19-%sgb.json" % ("%g" % float(s["budget"])),
                                 sweeps)
            label = "H19 sweep at %g GB" % float(s["budget"])
        else:
            frac = 1.0 if _chain_done(chain, s.get("done", "\0"), since) else 0.0
            det, label = ("done" if frac else "pending"), s.get("label", "step")
        queued.append((hours, frac, label, det, hours * (1 - frac) if left is None else left))
    total = sum(w for w, *_ in items + queued) or 1.0
    frac = sum(w * f for w, f, *_ in items + queued) / total
    times = [t for t in (_time(x) for x in log) if t]
    eta = ""
    if queued:
        q_total = sum(q[0] for q in queued) or 1.0
        q_frac = sum(q[0] * q[1] for q in queued) / q_total
        left_h = sum(q[4] for q in queued)
        if q_frac < 1:
            eta = ", about %.1f h left (done about %s)" % (
                left_h, (now + datetime.timedelta(hours=left_h)).strftime("%a %H:%M"))
        head = "**Queue: %d %% done%s.** Whole run: %d %%. Queue started %s, updated %s." % (
            round(100 * q_frac), eta, round(100 * frac),
            since.strftime("%a %H:%M") if since else "?", now.strftime("%H:%M"))
    else:
        if times and 0.02 < frac < 1:
            spent = (now - times[0]).total_seconds()
            eta = ", about %.1f h left at this pace" % (spent * (1 - frac) / frac / 3600)
        head = "**%d %% done%s.** Started %s, updated %s." % (
            round(100 * frac), eta, times[0].strftime("%H:%M") if times else "?",
            now.strftime("%H:%M"))
    if queue and queue.get("done_marker"):
        finished = (base / queue["done_marker"]).exists()
    else:
        finished = (base / "chain.done").exists() or any("campaign finished" in x for x in log)
    paused = (base / "PAUSE").exists()
    lines = ["# Progress: %s" % base.name, "",
             head + "%s%s" % (
                 " **PAUSED** (resume: `speclab.py resume %s`)." % base if paused else "",
                 " **FINISHED.**" if finished else ""), "",
             "| | step | done | detail |", "|---|---|---:|---|"]
    for w, f, label, det in items:
        lines.append("| `%s` | %s | %d %% | %s |" % (_bar(f, 12), label, round(100 * f), det))
    if queued:
        lines.append("| | **Queue since %s** | | |" % (since.strftime("%a %H:%M") if since else "?"))
        for hours, f, label, det, left in queued:
            note = "" if f >= 1 else " (about %.1f h left)" % left if f > 0 else \
                " (about %.1f h)" % hours
            lines.append("| `%s` | %s | %d %% | %s%s |" % (_bar(f, 12), label, round(100 * f),
                                                         det, note))
    # warnings of the current run only: after the queue started, else after the latest launch
    if since is not None:
        current = [x for x in log if (_time(x) or since) >= since]
        window = since
    else:
        start = _relaunch(log)
        current = log[start + 1:] if start >= 0 else log
        window = _time(log[start]) if start >= 0 else None
    warn = [x.split(" ", 2)[-1] for x in current if "WARNING" in x or "FLAGS" in x or
            "FAILED" in x][-5:]
    gpu = windows_gpu_memory(base, window)
    lines += ["", "**Conditions%s.**" % (" since %s" % window.strftime("%a %H:%M")
                                         if window else "")]
    if gpu:
        lines.append("- Windows GPU memory: %.1f GB dedicated, %.2f GB shared (peak %.2f GB): "
                     "%s." % (gpu["dedicated_gb"], gpu["shared_gb"], gpu["peak_shared_gb"],
                              "**SPILL: shared memory grew, timings since then are suspect**"
                              if gpu["spill"] else "no spill into system RAM"))
    lines.append("- Warnings and flags: %s" % ("none" if not warn else ""))
    lines += ["  - %s" % w for w in warn]
    return "\n".join(lines) + "\n", frac


def write(base) -> pathlib.Path:
    text, _ = report(base)
    path = pathlib.Path(base) / "PROGRESS.md"
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path

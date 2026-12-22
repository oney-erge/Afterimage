"""Guardrails for timed measurements, pause/resume, and provenance.

Timed numbers in this bench (draft-step cost, resident pass cost, live passes, H19)
are only as good as the conditions they were taken under. This module:

* ``ready_for_timing``: before a timed measurement, waits out a pause, cools the GPU
  (``scripts/run_bounded_suite.cool_down``: mandatory throttle clear, optional idle
  floor and temperature ceiling; temperature alone is not enough, a throttled GPU can
  read cool) and waits for GPU memory headroom and for other work's load to go away;
  returns a conditions snapshot that is stored with the measurement.
* ``conditions`` / ``spill_flags``: clocks, temperature, power, throttle reasons, GPU
  memory, host RAM and swap, and the flags a reader must see: VRAM within 0.5 GB of
  full (on Windows/WSL the driver then silently spills into shared system memory),
  swap growth, active thermal or power throttling, a clock drop.
* ``wait_if_paused``: ``speclab.py pause DIR`` creates ``DIR/PAUSE``; every component
  checks it at safe points (between H19 points, prompts, cells, live passes), so a
  pause never splits a timed measurement. ``speclab.py resume DIR`` removes it.
* ``provenance``: software, hardware, repository state, model revisions and dataset
  checksums, written once per campaign (``provenance.json``).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
PAUSE = "PAUSE"
# throttle-reason bits that mean the clock is held down for heat or hardware (NVML):
# hw slowdown 0x8, sw thermal 0x20, hw thermal 0x40, power brake 0x80. The software
# power cap (0x4) is normal steady-state behaviour under load and is recorded, not
# flagged (same choice as scripts/run_bounded_suite.cool_down)
LIMITING = 0x8 | 0x20 | 0x40 | 0x80


def _cmd(args: list[str], timeout: float = 20) -> str | None:
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


# ------------------------------------------------------------------ pause / resume

def pause_file(root) -> pathlib.Path:
    return pathlib.Path(root) / PAUSE


def wait_if_paused(roots, log=print, poll: float = 10.0) -> float:
    """Block while any ``root/PAUSE`` exists. Returns seconds spent paused.

    A machine-wide GPU guard can pause every job too: when ``GPU_GUARD_DIR`` is set, its
    ``PAUSE`` is honoured at the same safe points (the guard lifts it once the GPU cools)."""
    roots = [pathlib.Path(r) for r in (roots if isinstance(roots, (list, tuple)) else [roots])]
    machine = os.environ.get("GPU_GUARD_DIR")
    if machine:
        roots.append(pathlib.Path(machine))
    hit = [r for r in roots if pause_file(r).exists()]
    if not hit:
        return 0.0
    t0 = time.time()
    reason = pause_file(hit[0]).read_text(encoding="utf-8", errors="replace").strip()
    if machine and hit[0] == pathlib.Path(machine):
        log("paused by the GPU guard (%s): waiting for it to resume" % (reason or "no reason"))
    else:
        log("paused (%s): waiting for `speclab.py resume %s`" % (reason or "no reason given",
                                                                hit[0]))
    while any(pause_file(r).exists() for r in roots):
        time.sleep(poll)
    waited = time.time() - t0
    log("resumed after %.1f min paused" % (waited / 60))
    return waited


# ------------------------------------------------------------------ conditions

def gpu_snapshot() -> dict:
    """Clocks, temperature, power and throttle state (nvidia-smi), or {}."""
    fields = ("clocks.sm", "clocks.mem", "temperature.gpu", "power.draw",
              "enforced.power.limit", "clocks_throttle_reasons.active", "memory.used",
              "memory.total", "utilization.gpu", "pstate")
    raw = _cmd(["nvidia-smi", "--query-gpu=" + ",".join(fields),
                "--format=csv,noheader,nounits"])
    if not raw:
        return {}
    parts = [p.strip() for p in raw.splitlines()[0].split(",")]
    keys = ("sm_clock_mhz", "mem_clock_mhz", "temperature_c", "power_w", "power_limit_w",
            "throttle_reasons", "memory_used_mib", "memory_total_mib", "util_percent",
            "pstate")
    out: dict = {}
    for k, v in zip(keys, parts):
        if k in ("throttle_reasons", "pstate"):
            out[k] = v
            continue
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = None
    return out


def host_memory() -> dict:
    try:
        import psutil
        vm, sw = psutil.virtual_memory(), psutil.swap_memory()
        return {"ram_available_gb": vm.available / 1e9, "ram_total_gb": vm.total / 1e9,
                "swap_used_gb": sw.used / 1e9}
    except ImportError:
        return {}


FOREIGN_MARGIN_GIB = 3.0  # more than this above the baseline = another program is on the GPU


def own_gpu_gib() -> float:
    """GPU memory this process holds: torch's reserved memory plus the CUDA context."""
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return torch.cuda.memory_reserved() / 2 ** 30 + 0.5
    except Exception:
        pass
    return 0.0


def conditions() -> dict:
    """GPU, host and swap state, plus ``foreign_gib``: GPU memory in use that this process
    does not hold (the desktop, a browser, Ollama, another job; nvidia-smi cannot name
    Windows-side owners from WSL, the Windows counter `GPU Process Memory` can)."""
    snap = gpu_snapshot()
    used = snap.get("memory_used_mib")
    foreign = max(0.0, used / 1024 - own_gpu_gib()) if used is not None else None
    return {"time": datetime.datetime.now().isoformat(timespec="seconds"),
            **snap, **host_memory(), "foreign_gib": foreign}


def throttled(snap: dict) -> bool:
    reasons = snap.get("throttle_reasons")
    try:
        return bool(int(str(reasons), 16) & LIMITING)
    except (TypeError, ValueError):
        return False


def spill_flags(before: dict, after: dict | None = None, reference_clock: float | None = None,
                foreign_base: float | None = None) -> list[str]:
    """What a reader of a timed number must know about the conditions it ran under.
    ``foreign_base``: the lowest memory other programs held (GiB) seen in this run."""
    flags = []
    for label, snap in (("before", before), ("after", after)):
        if not snap:
            continue
        f = snap.get("foreign_gib")
        if foreign_base is not None and f is not None and f > foreign_base + FOREIGN_MARGIN_GIB:
            flags.append("foreign_gpu_memory_%s (other programs hold %.1f GiB, baseline %.1f)"
                         % (label, f, foreign_base))
        used, total = snap.get("memory_used_mib"), snap.get("memory_total_mib")
        if used is not None and total and used >= total - 1536:
            flags.append("vram_near_full_%s (%.1f of %.1f GB: the driver may spill to "
                         "shared memory)" % (label, used / 1024, total / 1024))
        if throttled(snap):
            flags.append("throttled_%s (reasons %s)" % (label, snap.get("throttle_reasons")))
    if before and after:
        dswap = (after.get("swap_used_gb") or 0) - (before.get("swap_used_gb") or 0)
        if dswap > 0.25:
            flags.append("swap_grew_%.2f_gb" % dswap)
        ref = reference_clock or before.get("sm_clock_mhz")
        clk = after.get("sm_clock_mhz")
        if ref and clk and clk < 0.85 * ref and (after.get("util_percent") or 0) > 50:
            flags.append("sm_clock_dropped_%d_to_%d_mhz" % (ref, clk))
    return flags


def ready_for_timing(need_gb: float = 0.0, log=print, pause_roots=(), idle_s: float = 0.0,
                     max_temp_c: float | None = 75.0, max_wait_s: float = 1800.0,
                     other_load_pct: float = 15.0, foreign_base: float | None = None,
                     poll_s: float = 30.0) -> dict:
    """Wait until a timed measurement can be trusted; return the conditions snapshot.

    Order: pause -> cool down (mandatory throttle clear, idle floor, temperature
    ceiling) -> enough free GPU memory, no other work loading the GPU, and no other
    program holding more than ``foreign_base`` + 3 GiB. Waits at most ``max_wait_s``
    (re-checking every ``poll_s``, logging every 10 minutes), then proceeds and records
    why in ``flags``."""
    if pause_roots:
        wait_if_paused(list(pause_roots), log)
    cool = {}
    try:
        sys.path.insert(0, str(REPO))
        from scripts.run_bounded_suite import cool_down
        cool = cool_down(idle_s, max_temp_c)
    except Exception as exc:  # no nvidia-smi / CPU-only: record, do not block
        cool = {"cooldown_error": "%s: %s" % (type(exc).__name__, exc)}
    t0, last_note = time.time(), None
    snap = conditions()
    while snap and time.time() - t0 < max_wait_s:
        free_gb = ((snap.get("memory_total_mib") or 0) - (snap.get("memory_used_mib") or 0)) \
            / 1024
        busy = (snap.get("util_percent") or 0) > other_load_pct
        foreign = snap.get("foreign_gib")
        intruder = (foreign_base is not None and foreign is not None
                    and foreign > foreign_base + FOREIGN_MARGIN_GIB)
        if free_gb >= need_gb and not busy and not intruder:
            break
        if last_note is None or time.time() - last_note > 600:
            log("waiting before a timed measurement: %.1f GB free (need %.1f), GPU load %s %%%s"
                % (free_gb, need_gb, snap.get("util_percent"),
                   "; another program holds %.1f GiB (baseline %.1f)" % (foreign, foreign_base)
                   if intruder else ""))
            last_note = time.time()
        time.sleep(poll_s)
        if pause_roots:
            wait_if_paused(list(pause_roots), log)
        snap = conditions()
    snap = dict(snap, waited_s=round(time.time() - t0, 1), cooldown=cool)
    snap["flags"] = spill_flags(snap, foreign_base=foreign_base)
    return snap


def wait_for_idle_gpu(need_gb: float, idle_minutes: int = 5, log=print, pause_roots=(),
                      poll_s: float = 60.0) -> dict:
    """Block until at least ``need_gb`` of GPU memory has been free and the load under 10 %
    for ``idle_minutes`` checks in a row (use before launching a queue behind another)."""
    streak, last_note = 0, None
    while True:
        if pause_roots:
            wait_if_paused(list(pause_roots), log)
        st = gpu_snapshot()
        free = ((st.get("memory_total_mib") or 0) - (st.get("memory_used_mib") or 0)) / 1024
        idle = bool(st) and free >= need_gb and (st.get("util_percent") or 0) < 10
        streak = streak + 1 if idle else 0
        if streak >= max(1, idle_minutes):
            log("GPU free and idle (%.0f GB free for %d checks)" % (free, streak))
            return st
        if last_note is None or time.time() - last_note > 600:
            log("waiting for the GPU: %.1f GB free (need %.0f), load %s %%"
                % (free, need_gb, st.get("util_percent")))
            last_note = time.time()
        time.sleep(poll_s)


# ------------------------------------------------------------------ provenance

def _sha256(path) -> str | None:
    p = pathlib.Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_revision(name: str) -> dict:
    """The checkpoint revision actually cached locally (snapshot commit), and its size."""
    from .hibits import base_model
    name = base_model(name)
    if name.startswith("tiny"):
        return {"model": name, "revision": "synthetic"}
    try:
        from huggingface_hub import scan_cache_dir
        for repo in scan_cache_dir().repos:
            if repo.repo_id == name:
                revs = sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
                return {"model": name, "revision": revs[0].commit_hash if revs else None,
                        "cached_revisions": [r.commit_hash for r in revs],
                        "size_gb": round(repo.size_on_disk / 1e9, 3)}
    except Exception as exc:
        return {"model": name, "revision": None, "error": str(exc)}
    return {"model": name, "revision": None, "note": "not in the local cache yet"}


def packages() -> dict:
    from importlib import metadata
    out = {}
    for name in ("torch", "transformers", "accelerate", "safetensors", "tokenizers",
                 "huggingface_hub", "numpy", "triton", "psutil", "matplotlib"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def provenance(models: list[str] = (), stores: list[str] = (), extra: dict | None = None
               ) -> dict:
    """Everything needed to say what produced a number."""
    info: dict = {"time": datetime.datetime.now().isoformat(timespec="seconds"),
                  "argv": sys.argv, "cwd": os.getcwd(), "python": sys.version,
                  "platform": platform.platform(), "kernel": platform.release(),
                  "cpu": _cmd(["bash", "-c", "grep -m1 'model name' /proc/cpuinfo"]),
                  "cpu_count": os.cpu_count(), "packages": packages(),
                  "user": os.environ.get("USER") or os.environ.get("USERNAME"),
                  "env": {k: os.environ.get(k) for k in (
                      "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF", "HF_HOME",
                      "HF_HUB_OFFLINE", "OMP_NUM_THREADS", "SPECLAB_PYTHON")}}
    try:
        import torch
        info["torch_cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version() if torch.cuda.is_available() else None
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = {"name": p.name, "total_gb": p.total_memory / 1e9,
                           "capability": "%d.%d" % (p.major, p.minor),
                           "multiprocessors": p.multi_processor_count}
    except Exception as exc:
        info["torch_error"] = str(exc)
    info["nvidia"] = _cmd(["nvidia-smi", "--query-gpu=name,driver_version,vbios_version,"
                           "power.limit,power.default_limit,clocks.max.sm,clocks.max.mem,"
                           "pcie.link.gen.current,pcie.link.width.current,persistence_mode",
                           "--format=csv"])
    info["conditions_at_start"] = conditions()
    info["git"] = {"commit": _cmd(["git", "-C", str(REPO), "rev-parse", "HEAD"]),
                   "branch": _cmd(["git", "-C", str(REPO), "branch", "--show-current"]),
                   "status": _cmd(["git", "-C", str(REPO), "status", "--short"]),
                   "diff_sha256": hashlib.sha256((_cmd(
                       ["git", "-C", str(REPO), "diff", "HEAD"]) or "").encode()).hexdigest()}
    # the bench's own code, file by file, so an uncommitted tree is still pinned down
    code = sorted((REPO / "afterimage" / "speclab").glob("*.py")) + \
        [REPO / "scripts" / n for n in ("speclab.py", "run_h19_candidate_sweep.py",
                                        "run_bounded_suite.py")] + \
        [REPO / "afterimage" / "runtime" / n for n in (
            "binstore.py", "compressed_store.py", "streaming_engine.py", "w12.py", "w12_store.py")]
    info["code_sha256"] = {p.relative_to(REPO).as_posix(): _sha256(p) for p in code}
    from .corpus import CACHE_DIR
    info["datasets"] = {"spec_bench_question.jsonl":
                        _sha256(CACHE_DIR / "spec_bench_question.jsonl")}
    from .hibits import base_model  # a high-bits drafter is its base checkpoint
    info["models"] = [model_revision(m) for m in dict.fromkeys(base_model(m) for m in models)]
    info["stores"] = {s: {"manifest_sha256": _sha256(pathlib.Path(s) / "manifest.json")}
                      for s in stores}
    if extra:
        info.update(extra)
    return info


def write_provenance(out_dir, models=(), stores=(), extra=None) -> pathlib.Path:
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out / ("provenance-%s.json" % stamp)
    path.write_text(json.dumps(provenance(models, stores, extra), indent=1, default=str),
                    encoding="utf-8")
    for name, args in (("nvidia-smi-q", ["nvidia-smi", "-q"]),
                       ("pip-freeze", [sys.executable, "-m", "pip", "freeze"])):
        text = _cmd(args, timeout=60)
        if text:
            (out / ("provenance-%s-%s.txt" % (stamp, name))).write_text(text, encoding="utf-8")
    return path

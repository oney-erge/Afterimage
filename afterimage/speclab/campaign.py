"""One-command campaigns: probe the hardware, run every feasible cell, consolidate.

A *plan* lists cells (a target model plus its draft sources) and shared
settings (prompts, lengths, temperatures, emulation size, method set). For
every cell and temperature the campaign runs four resumable stages:

    corpus  -> record the target's reference text (greedy or noise-coupled)
    cost    -> measure T(n) and per-drafter call cost on this machine
    run     -> calibrate, train learned planners, replay all methods, emulate
    done    -> marker with timings

Finished stages are skipped on re-run, so an interrupted campaign continues
where it stopped. Progress goes to ``campaign.log`` (watch that; the status
file is replaced atomically and is not meant to be held open). At the end,
``consolidate`` merges every cell into ``consolidated/`` (CSV + REPORT.md).
"""
from __future__ import annotations

import copy
import csv
import datetime
import hashlib
import json
import os
import pathlib
import platform
import random
import shutil
import subprocess
import sys
import time

from . import report
from .corpus import case_seed, collect, load_corpus, load_prompts, split
from .cost import builtin_profiles, measure_resident, monotone, regime_sweep, stream_from_h19
from .analysis import run_all
from .planners import default_methods
from .registry import (FUNNEL_EMULATE, LADDER, classify, confirm_methods, core_baselines,
                       is_prior_art)

QWEN_DRAFTS = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"]
LLAMA_DRAFTS = ["meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B-Instruct"]

def _precision_cells(size: int, heldout: str) -> list[dict]:
    q = "Qwen/Qwen3-%dB" % size
    bf16 = "results/speclab/%s/heldout/cells/heldout/T0/corpus.json" % heldout
    fp8, awq = "compact:%s,kind=fp8" % q, "compact:%s-AWQ,kind=awq" % q
    rows = [("bf16-hi3t", q, "compact:%s,kind=split,m=3" % q),
            ("bf16-hi3mid", q, "compact:%s,kind=split,m=3,mid=1" % q),
            ("fp8-m1mid", fp8, fp8 + ",m=1,mid=1"),
            ("fp8-m0mid", fp8, fp8 + ",m=0,mid=1"),
            ("fp8-d1.7", fp8, "Qwen/Qwen3-1.7B"),
            ("awq-b3mid", awq, awq + ",bits=3,mid=1"),
            ("awq-b2mid", awq, awq + ",bits=2,mid=1"),
            ("awq-d1.7", awq, "Qwen/Qwen3-1.7B")]
    return [dict({"id": "p%d-%s" % (size, cid), "target": target, "drafts": [draft],
                  "ngram": False}, **({"corpus_from": bf16} if target == q else {}))
            for cid, target, draft in rows]


PLANS: dict[str, dict] = {
    # tiny random models, no downloads: exercises every stage in about a minute
    "smoke": {"prompts": "synthetic:6", "max_new": 32, "temperatures": [0.0, 1.0],
              "emulate_cases": 4, "calib_frac": 0.34, "methods": "smoke",
              "cells": [{"id": "tiny", "target": "tiny:seed=0",
                         "drafts": ["tiny:seed=0,noise=0.3", "tiny:seed=0,noise=0.6"],
                         "ngram": True}]},
    # small real models: about half an hour on one GPU
    "quick": {"prompts": "specbench:4", "max_new": 96, "temperatures": [0.0, 1.0],
              "emulate_cases": 4, "calib_frac": 0.34, "methods": "paper",
              "cells": [{"id": "qwen3-1.7b", "target": "Qwen/Qwen3-1.7B",
                         "drafts": ["Qwen/Qwen3-0.6B"], "ngram": True}]},
    # Phase 0 quick check (PLAN.md): every method on the streamed Qwen3-14B's own text,
    # 24 prompts disjoint from screen and confirm (items 30-33 of each task), costs
    # from an H19 sweep of the streamed engine (--h19). Drafter-size check cells reuse
    # the corpus with a different primary drafter and the published baselines only;
    # the bit-split cells (0e) do the same on Qwen3-8B's text.
    "poc": {"prompts": "specbench:30-34", "max_new": 96, "temperatures": [0.0],
            "emulate_cases": 0, "calib_frac": 0.25, "methods": "paper",
            "allow_offload": True, "verdicts": True,
            "cells": [
                {"id": "q14b-d0.6", "target": "Qwen/Qwen3-14B",
                 "drafts": ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"], "ngram": True},
                {"id": "q14b-d1.7", "target": "Qwen/Qwen3-14B",
                 "drafts": ["Qwen/Qwen3-1.7B"], "ngram": False, "methods": "core",
                 "role": "drafter-check"},
                {"id": "q14b-d4", "target": "Qwen/Qwen3-14B",
                 "drafts": ["Qwen/Qwen3-4B"], "ngram": False, "methods": "core",
                 "role": "drafter-check"},
                # 0e: the target's own high bits as the drafter (bit-split residency,
                # M27). Qwen3-8B, because a BF16 copy of the 14B does not fit beside
                # anything; separate drafters on the same text for comparison.
                {"id": "q8b-d0.6", "target": "Qwen/Qwen3-8B",
                 "drafts": ["Qwen/Qwen3-0.6B"], "ngram": False, "methods": "core",
                 "role": "bitsplit-check"},
                {"id": "q8b-d1.7", "target": "Qwen/Qwen3-8B",
                 "drafts": ["Qwen/Qwen3-1.7B"], "ngram": False, "methods": "core",
                 "role": "bitsplit-check"},
                {"id": "q8b-hi3", "target": "Qwen/Qwen3-8B",
                 "drafts": ["hibits:Qwen/Qwen3-8B,m=3"], "ngram": False, "methods": "core",
                 "role": "bitsplit-check"},
                {"id": "q8b-hi2", "target": "Qwen/Qwen3-8B",
                 "drafts": ["hibits:Qwen/Qwen3-8B,m=2"], "ngram": False, "methods": "core",
                 "role": "bitsplit-check"},
            ]},
    # Quick-check follow-ups (PLAN.md 0g, 0h; DECISION_RULES.md section 11), run in the
    # quick check's folder so the 14B text and H19 are reused.
    # 0g: every node-picking method at 256 / 512 / 1024 nodes, SpecExec at each as control
    "poc-budget": {"prompts": "specbench:30-34", "max_new": 96, "temperatures": [0.0],
                   "emulate_cases": 0, "calib_frac": 0.25, "methods": "budget",
                   "allow_offload": True, "verdicts": True,
                   "cells": [{"id": "q14b-budget", "target": "Qwen/Qwen3-14B",
                              "drafts": ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"], "ngram": True,
                              "role": "budget"},
                             # the best single drafter at the same budgets: the fair
                             # reference for every method that can use it (section 11)
                             {"id": "q14b-budget17", "target": "Qwen/Qwen3-14B",
                              "drafts": ["Qwen/Qwen3-1.7B"], "ngram": False,
                              "role": "budget"}]},
    # 0h: the same prompts answered up to 512 tokens (16 of 24 hit the 96-token cap).
    # The 1.7B drafter alone: 0g found the promising methods there, and multi-drafter
    # routing no faster than the 1.7B on its own (PLAN.md, 2026-12-06 19:46).
    "poc-long": {"prompts": "specbench:30-34", "max_new": 512, "temperatures": [0.0],
                 "emulate_cases": 0, "calib_frac": 0.25, "methods": "long",
                 "allow_offload": True, "verdicts": True,
                 "cells": [{"id": "q14b-long", "target": "Qwen/Qwen3-14B",
                            "drafts": ["Qwen/Qwen3-1.7B"], "ngram": False,
                            "role": "long"}]},
    # The decisive test (PLAN.md, 2026-12-07): on the real 14B's 512-token answers, its own
    # truncated high bits (bit-split, the engine's format) against the published ways of
    # drafting with the target's own weights at low precision (separate FP8, INT4, NF4 and
    # the official AWQ copies) and the strongest separate model drafter (4B). Ordered so the
    # most decisive pairs finish first.
    "decisive": {"prompts": "specbench:30-34", "max_new": 512, "temperatures": [0.0],
                 "emulate_cases": 0, "calib_frac": 0.25, "methods": "decisive",
                 "allow_offload": True, "verdicts": False,
                 "cells": [{"id": "d-%s" % cid, "target": "Qwen/Qwen3-14B", "drafts": [spec],
                            "ngram": False, "role": "decisive"} for cid, spec in (
                     ("split3t", "compact:Qwen/Qwen3-14B,kind=split,m=3"),
                     ("awq", "compact:Qwen/Qwen3-14B-AWQ,kind=awq"),
                     # N1: rate-distortion residency filled for a 20 / 16 GB GPU
                     ("rd20", "compact:Qwen/Qwen3-14B,kind=split,budget_gb=20"),
                     # SubSpec (arXiv:2509.18344) on our engine: exact layers the engine
                     # keeps resident at 20 / 16 GB (decisive.subspec_layers), AWQ for the rest
                     ("subspec20", "compact:Qwen/Qwen3-14B,kind=subspec,exact_layers=23"),
                     ("rd16", "compact:Qwen/Qwen3-14B,kind=split,budget_gb=16"),
                     ("subspec16", "compact:Qwen/Qwen3-14B,kind=subspec,exact_layers=16"),
                     ("split1t", "compact:Qwen/Qwen3-14B,kind=split,m=1"),
                     ("4b", "Qwen/Qwen3-4B"))]},
    # the remaining published copies and the 0-bit floor: supplementary, after stage L
    "decisive-extra": {"prompts": "specbench:30-34", "max_new": 512, "temperatures": [0.0],
                       "emulate_cases": 0, "calib_frac": 0.25, "methods": "decisive",
                       "allow_offload": True, "verdicts": False,
                       "cells": [{"id": "d-%s" % cid, "target": "Qwen/Qwen3-14B",
                                  "drafts": [spec], "ngram": False, "role": "decisive"}
                                 for cid, spec in (
                                     ("int4", "compact:Qwen/Qwen3-14B,kind=int4"),
                                     ("fp8", "compact:Qwen/Qwen3-14B,kind=fp8"),
                                     ("nf4", "compact:Qwen/Qwen3-14B,kind=nf4"),
                                     ("split0t", "compact:Qwen/Qwen3-14B,kind=split,m=0"))]},
    # stage L's held-out prompts (Spec-Bench items 10-11 of each task: 12 prompts no run
    # has used), the 14B's own 512-token answers; the 0.6B cell only records the corpus
    # The same cells, reordered after d-split3t so the verdict comes first (DECISION_RULES.md
    # section 12, addendum 2): the AWQ copy (stage L's contender), then stage L, then the
    # cells the 16 GB verdict and SubSpec need; the rest after the final verdict. Only the
    # planners that can be chosen are run (registry.decisive_methods, core).
    **{name: {"prompts": "specbench:30-34", "max_new": 512, "temperatures": [0.0],
              "emulate_cases": 0, "calib_frac": 0.25, "methods": "decisive-core",
              "allow_offload": True, "verdicts": False,
              "cells": [{"id": "d-%s" % cid, "target": "Qwen/Qwen3-14B", "drafts": [spec],
                         "ngram": False, "role": "decisive"} for cid, spec in pairs]}
       for name, pairs in (
           ("decisive-a", (("awq", "compact:Qwen/Qwen3-14B-AWQ,kind=awq"),)),
           # N1 isolated (owner, 2026-12-09): a uniform 2-bit drafter holds the bytes N1s
           # mixed allocation holds at 16 GB (mean 1.98 mantissa bits)
           ("n1-control", (("split2t", "compact:Qwen/Qwen3-14B,kind=split,m=2"),)),
           ("decisive-b", (("subspec20", "compact:Qwen/Qwen3-14B,kind=subspec,exact_layers=23"),
                           ("rd16", "compact:Qwen/Qwen3-14B,kind=split,budget_gb=16"),
                           ("subspec16", "compact:Qwen/Qwen3-14B,kind=subspec,exact_layers=16"))),
           ("decisive-rest", (("rd20", "compact:Qwen/Qwen3-14B,kind=split,budget_gb=20"),
                              ("split1t", "compact:Qwen/Qwen3-14B,kind=split,m=1"),
                              ("4b", "Qwen/Qwen3-4B"),
                              ("int4", "compact:Qwen/Qwen3-14B,kind=int4"),
                              ("fp8", "compact:Qwen/Qwen3-14B,kind=fp8"),
                              ("nf4", "compact:Qwen/Qwen3-14B,kind=nf4"),
                              ("split0t", "compact:Qwen/Qwen3-14B,kind=split,m=0"))))},
    "heldout": {"prompts": "specbench:10-12", "max_new": 512, "temperatures": [0.0],
                "emulate_cases": 0, "calib_frac": 0.25, "methods": "decisive",
                "allow_offload": True, "verdicts": False,
                "cells": [{"id": "heldout", "target": "Qwen/Qwen3-14B",
                           "drafts": ["Qwen/Qwen3-0.6B"], "ngram": False, "methods": "core",
                           "role": "heldout"}]},
    # second model (owner order step 3, 2026-12-09): the same 12 held-out prompts with
    # Qwen3-8B as the target, for the generality test (DECISION_RULES.md section 14)
    "heldout-8b": {"prompts": "specbench:10-12", "max_new": 512, "temperatures": [0.0],
                   "emulate_cases": 0, "calib_frac": 0.25, "methods": "decisive",
                   "allow_offload": True, "verdicts": False,
                   "cells": [{"id": "heldout", "target": "Qwen/Qwen3-8B",
                              "drafts": ["Qwen/Qwen3-0.6B"], "ngram": False, "methods": "core",
                              "role": "heldout"}]},
    # precision study (PLAN.md, 2026-12-12): the target's own high bits as the drafter for a
    # 16-bit (BF16), 8-bit (block-scaled E4M3, the Qwen3-*-FP8 recipe) and 4-bit (official
    # AWQ) target, against a separate Qwen3-1.7B drafter, on the 12 held-out prompts
    "precision": {"prompts": "specbench:10-12", "max_new": 512, "temperatures": [0.0],
                  "emulate_cases": 0, "calib_frac": 0.0, "methods": "decisive-core",
                  "allow_offload": True, "verdicts": False, "replay_only": True,
                  "cells": [c for size, heldout in ((8, "gen8b-20261209"),
                                                    (14, "decisive-20261207"))
                            for c in _precision_cells(size, heldout)]},
    # bit-split memory floor (PLAN.md, 2026-12-06): fewer mantissa bits in the resident
    # planes, same 8B text and baselines as 0e. 0 bits = sign and exponent only.
    "poc-bits": {"prompts": "specbench:30-34", "max_new": 96, "temperatures": [0.0],
                 "emulate_cases": 0, "calib_frac": 0.25, "methods": "paper",
                 "allow_offload": True, "verdicts": True,
                 "cells": [
                     {"id": "q8b-hi1", "target": "Qwen/Qwen3-8B",
                      "drafts": ["hibits:Qwen/Qwen3-8B,m=1"], "ngram": False,
                      "methods": "core", "role": "bitsplit-check"},
                     {"id": "q8b-hi0", "target": "Qwen/Qwen3-8B",
                      "drafts": ["hibits:Qwen/Qwen3-8B,m=0"], "ngram": False,
                      "methods": "core", "role": "bitsplit-check"},
                     # what the engine's plane split gives: the top 3 mantissa bits
                     # truncated, not rounded (ENGINE_BITSPLIT_DESIGN.md)
                     {"id": "q8b-hi3t", "target": "Qwen/Qwen3-8B",
                      "drafts": ["hibits:Qwen/Qwen3-8B,m=3,mode=trunc"], "ngram": False,
                      "methods": "core", "role": "bitsplit-check"}]},
    # stage 1 of the paper: every method, one model, 60 prompts the confirmation
    # never sees (Spec-Bench items 0-9 of each task)
    # train_prompts: Spec-Bench items 34-79 of each task (276 prompts), disjoint from
    # every scored set, used only to train the learned methods (and their bigger
    # variants); recorded only when the target fits on the GPU
    "screen": {"prompts": "specbench:0-10", "max_new": 128, "temperatures": [0.0],
               "emulate_cases": 6, "calib_frac": 0.25, "methods": "paper",
               "train_prompts": "specbench:34-80",
               "cells": [{"id": "qwen3-8b", "target": "Qwen/Qwen3-8B", "drafts": QWEN_DRAFTS,
                          "ngram": True}]},
    # stage 2: baselines + ablation ladder + the screen's best methods, on held-out
    # prompts (items 10-29 of each task: 120), three models, two temperatures.
    # Needs --from <screen campaign dir>.
    "confirm": {"prompts": "specbench:10-30", "max_new": 128, "temperatures": [0.0, 1.0],
                "emulate_cases": 12, "calib_frac": 0.25, "methods": "confirm", "top": 8,
                "train_prompts": "specbench:34-80",
                # Qwen3-14B (29.5 GB) does not fit next to anything on a 32 GB GPU: its
                # corpus is recorded with CPU offload; replay needs only the drafters
                "allow_offload": True,
                "cells": [
                    {"id": "qwen3-8b", "target": "Qwen/Qwen3-8B", "drafts": QWEN_DRAFTS,
                     "ngram": True},
                    {"id": "llama3.1-8b", "target": "meta-llama/Llama-3.1-8B-Instruct",
                     "drafts": LLAMA_DRAFTS, "ngram": True},
                    {"id": "qwen3-14b", "target": "Qwen/Qwen3-14B", "drafts": QWEN_DRAFTS,
                     "ngram": True},
                ]},
    # everything everywhere (screen and confirm in one): days of GPU time
    "paper": {"prompts": "specbench:40", "max_new": 128, "temperatures": [0.0, 1.0],
              "emulate_cases": 12, "calib_frac": 0.25, "methods": "paper",
              "cells": [
                  {"id": "qwen3-8b", "target": "Qwen/Qwen3-8B", "drafts": QWEN_DRAFTS,
                   "ngram": True},
                  {"id": "llama3.1-8b", "target": "meta-llama/Llama-3.1-8B-Instruct",
                   "drafts": LLAMA_DRAFTS, "ngram": True},
                  {"id": "qwen3-14b", "target": "Qwen/Qwen3-14B", "drafts": QWEN_DRAFTS,
                   "ngram": True},
              ]},
}

EMULATE = ["chain:k=8", "sequoia:n=32,d=10", "specexec:k=64,b=8", "ranker:k=64,src=primary",
           "belief", "belief:probe=0.5"] + FUNNEL_EMULATE
EMULATE_MULTI = ["mix:k=64", "ranker:k=64", "belief:src=all"]
# assumed profiles that only illustrate; real cells use the measured one + the stream
ILLUSTRATIVE = {"resident-gpu-illustrative"}


def paper_methods(profile_names: list[str], n_sources: int, smoke: bool = False,
                  big: bool = False) -> list[str]:
    """Baselines from the literature plus every method of registry.METHODS, in
    priority order (see registry.py); ``big`` adds the bigger learned variants."""
    from .registry import campaign_methods
    return campaign_methods(profile_names, n_sources, smoke, big)


# ------------------------------------------------------------------ hardware

def probe_hardware() -> dict:
    import torch
    import transformers
    info = {"time": datetime.datetime.now().isoformat(timespec="seconds"),
            "platform": platform.platform(), "python": sys.version.split()[0],
            "torch": torch.__version__, "transformers": transformers.__version__,
            "cpu_count": os.cpu_count(), "cuda": torch.cuda.is_available(), "gpus": []}
    try:
        import psutil
        vm = psutil.virtual_memory()
        info["ram_total_gb"] = round(vm.total / 1e9, 1)
        info["ram_available_gb"] = round(vm.available / 1e9, 1)
    except ImportError:
        pass
    if torch.cuda.is_available():
        st = gpu_state()
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            row = {"index": i, "name": torch.cuda.get_device_name(i),
                   "free_gb": round(free / 1e9, 2), "total_gb": round(total / 1e9, 2)}
            if st and i == 0:  # nvidia-smi sees other processes; torch may not (WSL2)
                row.update(free_gb=round(st["free_gb"], 2), util_percent=st["util"],
                           torch_free_gb=round(free / 1e9, 2))
            info["gpus"].append(row)
    hf = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache" / "huggingface"))
    hf.mkdir(parents=True, exist_ok=True)
    info["hf_cache"] = str(hf)
    info["disk_free_gb"] = round(shutil.disk_usage(hf).free / 1e9, 1)
    return info


def gpu_state() -> dict | None:
    """Device-wide GPU memory and load from nvidia-smi. Under WSL2, torch's
    mem_get_info does not see memory held by Windows-side processes (it reported
    26.7 GB free while nvidia-smi showed 26.9 GB used at 87 % load), so nvidia-smi
    is the source of truth; torch is the fallback."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,"
                              "utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        used, total, util = [float(x) for x in out.splitlines()[0].split(",")]
        return {"free_gb": (total - used) / 1024, "total_gb": total / 1024, "util": util}
    except Exception:
        try:
            import torch
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info(0)
                return {"free_gb": free / 1e9, "total_gb": total / 1e9, "util": None}
        except Exception:
            pass
    return None


def gpu_free_gb() -> float:
    st = gpu_state()
    return st["free_gb"] if st else 0.0


def model_gb(name: str) -> float | None:
    """BF16 weight size in GB (from the hub's file listing), None if unknown."""
    from .hibits import base_model
    packed = None
    if name.startswith("compact:"):   # packed on the GPU: about its nominal bits of BF16
        from .compact import nominal_bits
        packed = min(1.0, nominal_bits(name) / 16.0 + 0.12)   # + exact embeddings
    name = base_model(name)  # a high-bits drafter is a BF16 copy of its base in the bench
    if name.startswith("tiny"):
        return 0.0
    if packed is not None:
        full = model_gb(name)
        return None if full is None else full * (1.0 if name.endswith("-AWQ") else packed)
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(name, files_metadata=True)
        size = sum((s.size or 0) for s in info.siblings if s.rfilename.endswith(".safetensors"))
        return size / 1e9 if size else None
    except Exception:
        return None


def cached(name: str) -> bool:
    from .hibits import base_model
    name = base_model(name)
    if name.startswith("tiny"):
        return True
    try:
        from huggingface_hub import scan_cache_dir
        return any(r.repo_id == name for r in scan_cache_dir().repos)
    except Exception:
        return False


# ------------------------------------------------------------------ models

def _tiny(spec: str):
    import torch
    import transformers

    from .models import CausalLM
    kv = dict(x.split("=") for x in spec.split(":", 1)[1].split(","))
    torch.manual_seed(int(kv.get("seed", 0)))
    cfg = transformers.Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=1024, tie_word_embeddings=False)
    model = transformers.Qwen3ForCausalLM(cfg).float()
    model.config._attn_implementation = "sdpa"
    noise = float(kv.get("noise", 0))
    if noise:
        gen = torch.Generator().manual_seed(int(noise * 1000))
        with torch.no_grad():
            for prm in model.parameters():
                prm.add_(torch.randn(prm.shape, generator=gen) * noise * prm.std())
    name = "tiny-draft-%g" % noise if noise else "tiny-target"
    return CausalLM(model, name, topk=16 if noise else 4)


def load_lm(name: str, topk: int, device: str = "auto", offload: bool = False):
    from .models import CausalLM
    if name.startswith("compact:"):
        import torch

        from .compact import display_name, load_compact, parse_spec
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        lm = CausalLM(load_compact(name, dev), name=display_name(name), topk=topk)
        lm.compact_info = lm.model.compact_info
        lm.tokenizer_name = parse_spec(name)[0]
        return lm
    if name.startswith("hibits:"):
        from .hibits import apply_high_view_, display_name, parse_spec
        base, m, mode = parse_spec(name)
        lm = load_lm(base, topk, device, offload)
        lm.hibits = apply_high_view_(lm.model, m, mode)
        lm.name = ("tiny-hi%d%s" % (m, "t" if mode == "trunc" else "")
                   if base.startswith("tiny") else display_name(name))
        return lm
    if name.startswith("tiny"):
        lm = _tiny(name)
        lm.topk = topk
        return lm
    if offload:
        from transformers import AutoModelForCausalLM
        import torch
        model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa")
        return CausalLM(model, name=name, topk=topk)
    return CausalLM.load(name, device=device, topk=topk)


def _free(*lms) -> None:
    """Release models' GPU memory. A model loaded with CPU offload (accelerate device
    map) cannot be moved; it is dropped instead. Every wrapper loses its model, so a
    reference held elsewhere cannot keep the weights alive."""
    import gc

    import torch
    for lm in lms:
        if lm is None or getattr(lm, "model", None) is None:
            continue
        dmap = getattr(lm.model, "hf_device_map", None) or {}
        if not any(str(d) in ("cpu", "disk") for d in dmap.values()):
            try:
                lm.model.to("cpu")
            except RuntimeError:
                pass
        lm.model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_leftover_gb() -> float:
    """GPU memory this process still holds (allocated by torch), in GB."""
    try:
        import torch
        return torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    except Exception:
        return 0.0


# ------------------------------------------------------------------ campaign

class Campaign:
    def __init__(self, out: pathlib.Path, plan: dict, allow_offload: bool = False,
                 wait_gpu_min: float = 0.0, only: str | None = None, log_file=None):
        self.out = out
        self.plan = plan
        self.allow_offload = allow_offload or bool(plan.get("allow_offload"))
        self.wait_gpu_min = wait_gpu_min
        self.only = only
        self.foreign_base: float | None = None
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out / "campaign.log"
        self.stage_times: list[float] = []

    def log(self, msg: str) -> None:
        line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def status(self, **kw) -> None:
        tmp = self.out / "status.json.tmp"
        tmp.write_text(json.dumps({"time": time.time(), **kw}, indent=1), encoding="utf-8")
        os.replace(tmp, self.out / "status.json")

    def cells(self) -> list[dict]:
        return [c for c in self.plan["cells"] if not self.only or c["id"] == self.only]

    def feasibility(self, hw: dict) -> list[dict]:
        rows = []
        # GPU memory when there is a GPU; otherwise models run on the CPU from RAM
        free = hw["gpus"][0]["free_gb"] if hw["gpus"] else hw.get("ram_available_gb", 0.0)
        for c in self.cells():
            t = model_gb(c["target"])
            d = [model_gb(x) for x in c["drafts"]]
            known = t is not None and all(x is not None for x in d)
            drafts_gb = sum(x or 0 for x in d)
            # tiny test models (size 0) run anywhere, whatever else uses the GPU
            need_corpus = (t * 1.08 + 2.0) if t else 0.0
            need_emulate = (t * 1.05 + drafts_gb + 3.0) if t else 0.0
            from .hibits import base_model
            sizes = {base_model(name): size or 0
                     for size, name in zip([t] + d, [c["target"]] + c["drafts"])}
            download = sum(size for name, size in sizes.items() if not cached(name))
            row = {"cell": c["id"], "target_gb": None if t is None else round(t, 1),
                   "drafts_gb": drafts_gb,
                   "download_gb": round(download, 1), "corpus": "ok", "emulate": "ok"}
            if not known:
                row["note"] = "size unknown (offline or gated model); will try"
            if need_corpus > free:
                row["corpus"] = "offload" if self.allow_offload else "skip (needs %.0f GB)" % need_corpus
            if need_emulate > free:
                row["emulate"] = "skip (needs %.0f GB free)" % need_emulate
            if download > hw["disk_free_gb"] - 5:
                row["corpus"] = "skip (needs %.0f GB disk)" % download
            rows.append(row)
        return rows

    def eta(self, n_stages_left: int) -> str:
        if not self.stage_times:
            return "unknown until the first stage finishes"
        sec = sum(self.stage_times) / len(self.stage_times) * n_stages_left
        return "%.1f h (from %d finished stages)" % (sec / 3600, len(self.stage_times))

    def _wait_for_gpu(self, need_gb: float) -> bool:
        deadline = time.time() + self.wait_gpu_min * 60
        while True:
            free = gpu_free_gb()
            if free >= need_gb or not self.plan_uses_gpu():
                return True
            if time.time() >= deadline:
                self.log("GPU has %.1f GB free, need %.1f GB: skipping" % (free, need_gb))
                return False
            self.log("waiting for GPU memory: %.1f GB free, need %.1f GB" % (free, need_gb))
            time.sleep(60)

    def plan_uses_gpu(self) -> bool:
        import torch
        return torch.cuda.is_available()

    def _checkpoint(self) -> None:
        """Safe point: honour ``speclab.py pause`` (never inside a timed measurement)."""
        from .guard import wait_if_paused
        wait_if_paused(self.out, self.log)

    def run(self, dry_run: bool = False) -> int:
        hw = probe_hardware()
        (self.out / "hardware.json").write_text(json.dumps(hw, indent=1), encoding="utf-8")
        (self.out / "plan.json").write_text(json.dumps(self.plan, indent=1), encoding="utf-8")
        if not dry_run:
            try:
                from .guard import write_provenance
                models = [m for c in self.cells() for m in [c["target"]] + c["drafts"]]
                path = write_provenance(self.out, models=models,
                                        extra={"plan": self.plan.get("name", "custom")})
                self.log("provenance (versions, hardware, git, model revisions, dataset "
                         "checksums): %s" % path.name)
            except Exception as exc:  # provenance must never stop a run
                self.log("WARNING: provenance not written: %s: %s" % (type(exc).__name__, exc))
        feas = self.feasibility(hw)
        gpu = hw["gpus"][0] if hw["gpus"] else None
        self.log("hardware: %s | %s GB free of %s (load %s %%) | RAM %s GB | disk %s GB free"
                 % (gpu["name"] if gpu else "no GPU", gpu["free_gb"] if gpu else 0,
                    gpu["total_gb"] if gpu else 0, gpu.get("util_percent") if gpu else "-",
                    hw.get("ram_available_gb"), hw["disk_free_gb"]))
        if gpu and (gpu.get("util_percent") or 0) > 20:
            self.log("WARNING: the GPU is busy (load %s %%): timings will be distorted and "
                     "memory may run out; consider --wait-gpu" % gpu["util_percent"])
        temps = self.plan["temperatures"]
        self.log("plan: %d cells x %d temperatures, prompts %s, %d new tokens"
                 % (len(self.cells()), len(temps), self.plan["prompts"], self.plan["max_new"]))
        for row in feas:
            self.log("  cell %(cell)s: target %(target_gb)s GB, drafts %(drafts_gb).1f GB, "
                     "download %(download_gb)s GB, corpus %(corpus)s, emulate %(emulate)s"
                     % row + ("  [%s]" % row["note"] if row.get("note") else ""))
        n_methods = len(self._method_preview())
        skip = {row["cell"] for row in feas if row["corpus"].startswith("skip")}
        self.log("methods per cell: about %d; rough time: %s"
                 % (n_methods, estimate_hours(self.plan, n_methods, skip)))
        for row in feas:
            if row["corpus"].startswith("skip") and "GB disk" not in row["corpus"]:
                self.log("  note: cell %s will be skipped; add --allow-offload to record its "
                         "corpus with CPU offload" % row["cell"])
        if dry_run:
            return 0
        stages = [(c, t, f) for c, f in zip(self.cells(), feas) for t in temps]
        for i, (cell, temp, feas_row) in enumerate(stages):
            if feas_row["corpus"].startswith("skip"):
                self.log("skip %s T=%g: %s" % (cell["id"], temp, feas_row["corpus"]))
                continue
            self._checkpoint()
            t0 = time.time()
            self.status(stage=i + 1, of=len(stages), cell=cell["id"], temperature=temp)
            try:
                did = self.run_cell(cell, temp, feas_row)
            except Exception as exc:  # keep going: one failed cell must not end the campaign
                self.log("FAILED %s T=%g: %s: %s" % (cell["id"], temp, type(exc).__name__, exc))
                import traceback
                with self.log_path.open("a", encoding="utf-8") as f:
                    traceback.print_exc(file=f)
                continue
            if did:
                self.stage_times.append(time.time() - t0)
            self.log("finished %s T=%g in %.1f min; remaining ETA %s"
                     % (cell["id"], temp, (time.time() - t0) / 60,
                        self.eta(len(stages) - i - 1)))
        self.status(stage="consolidate")
        consolidate(self.out, log=self.log)
        if self.plan.get("verdicts"):
            from .poc import write_verdicts
            path = write_verdicts(self.out)
            self.log("quick-check verdicts: %s" % path)
        self.status(stage="finished")
        self.log("campaign finished: %s" % (self.out / "consolidated" / "REPORT.md"))
        return 0

    def _method_preview(self) -> list[str]:
        P = ["resident-measured", "stream-3080-qwen14b"]
        if self.plan.get("methods") == "confirm":
            sel = self.plan.get("selected") or ["selected-%d" % i
                                                for i in range(self.plan.get("top", 8) + 1)]
            return confirm_methods(P, 3, sel)
        return paper_methods(P, 3, self.plan.get("methods") == "smoke")

    def run_cell(self, cell: dict, temp: float, feas_row: dict) -> bool:
        from .run import run, source_name
        d = self.out / "cells" / cell["id"] / ("T%g" % temp)
        d.mkdir(parents=True, exist_ok=True)
        if (d / "done.json").exists():
            self.log("already done: %s T=%g" % (cell["id"], temp))
            return False
        # a cell must start with nothing of ours on the GPU (a model left over from a failed
        # cell made the next cell's timings run with the GPU nearly full)
        _free()
        left = gpu_leftover_gb()
        if left > 0.5:
            raise RuntimeError("%.1f GB of GPU memory still held from an earlier cell; "
                               "refusing to measure on a full GPU" % left)
        # what other programs (desktop, browser) hold with nothing of ours loaded: the
        # lowest value seen in this campaign is the baseline for spotting an intruder
        from .guard import conditions as _cond
        f0 = _cond().get("foreign_gib")
        if f0 is not None:
            self.foreign_base = f0 if self.foreign_base is None else min(self.foreign_base, f0)
        corpus_path = d / "corpus.json"
        if not corpus_path.exists() and cell.get("corpus_from"):
            # the same target, prompts and length were recorded elsewhere: reuse them
            shutil.copyfile(cell["corpus_from"], corpus_path)
            self.log("corpus %s: reused %s" % (cell["id"], cell["corpus_from"]))
        offload = feas_row["corpus"] == "offload"
        wanted = [(corpus_path, self.plan["prompts"])]
        train_spec = self.plan.get("train_prompts")
        if train_spec and offload:
            self.log("  training-only prompts skipped for %s: its target is recorded with "
                     "CPU offload (too slow for %s)" % (cell["id"], train_spec))
        elif train_spec:
            wanted.append((d / "train_corpus.json", train_spec))
        target = None
        for path, spec in wanted:
            key = hashlib.sha256(repr((cell["target"], spec, self.plan["max_new"],
                                       temp)).encode()).hexdigest()[:16]
            shared = self.out / "corpora" / ("%s.json" % key)
            if not path.exists() and shared.exists():
                shutil.copyfile(shared, path)
                self.log("corpus %s T=%g (%s): reused (same target, prompts and length)"
                         % (cell["id"], temp, spec))
            if path.exists():
                continue
            if target is None:
                t_gb = feas_row["target_gb"] or 0
                need = 0.0 if not t_gb else (4.0 if offload else t_gb * 1.08 + 2.0)
                if need and not self._wait_for_gpu(need):
                    return False
                self.log("corpus %s T=%g: target %s" % (cell["id"], temp, cell["target"]))
                target = load_lm(cell["target"], topk=4, offload=offload)
            data = self._corpus(target, temp, spec)
            path.write_text(json.dumps(data), encoding="utf-8")
            shared.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, shared)
        if target is not None:
            _free(target)
            del target
        meta, cases = load_corpus(corpus_path)
        calib, evaluation = split(cases, self.plan["calib_frac"])
        train_cases = []
        if len(wanted) > 1:
            _, train_cases = load_corpus(wanted[1][0])
        emulate_ok = (feas_row["emulate"] == "ok" and not offload
                      and not self.plan.get("replay_only"))
        drafts = [load_lm(x, topk=32) for x in cell["drafts"]]
        target = load_lm(cell["target"], topk=4) if emulate_ok else None
        from .guard import conditions, ready_for_timing, spill_flags
        at_load = conditions()
        load_flags = spill_flags(at_load)
        if load_flags:
            self.log("  WARNING after loading the models: %s" % "; ".join(load_flags))
        smoke = self.plan.get("methods") == "smoke"
        c = evaluation[0]

        def measure():
            """The cell's timed measurements: draft-step cost, resident pass cost, the
            measured streamed profile. Everything that depends on the GPU's condition."""
            profiles = [p for p in builtin_profiles().values()
                        if smoke or p.name not in ILLUSTRATIVE]
            base = drafts[0].time_pass(drafts[0].prefill(c.prompt_ids, len(c.prompt_ids)), 1)
            measured_scales = {}
            for lm in drafts:
                ctx = lm.prefill(c.prompt_ids, len(c.prompt_ids))
                measured_scales[source_name(lm)] = lm.time_pass(ctx, 1) / base
                del ctx
            if target is not None:
                tctx = target.prefill(c.prompt_ids + c.ref_ids, len(c.prompt_ids))
                dctx = drafts[0].prefill(c.prompt_ids + c.ref_ids, len(c.prompt_ids))
                prof = measure_resident(target, drafts[0], tctx, dctx)
                del tctx, dctx
                profiles.insert(0, prof)
                self.log("measured %s: T(1)=%.4f s, T(64)=%.4f s, draft scales %s"
                         % (cell["id"], prof.target_pass(1), prof.target_pass(64),
                            {k: round(v, 2) for k, v in measured_scales.items()}))
            if self.plan.get("h19_result"):
                dctx = drafts[0].prefill(c.prompt_ids + c.ref_ids, len(c.prompt_ids))
                ns = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
                draft_s = monotone([drafts[0].time_pass(dctx, n) for n in ns])
                del dctx
                sprof = stream_from_h19(self.plan["h19_result"], ns, draft_s)
                # the measured stream replaces the assumed laptop profile
                profiles = [sprof] + [p for p in profiles if not p.name.startswith("stream")]
                self.log("stream-measured %s: T(1)=%.3f s, T(64)=%.3f s, T(256)=%.3f s; "
                         "draft call %.1f ms" % (cell["id"], sprof.target_pass(1),
                                                 sprof.target_pass(64), sprof.target_pass(256),
                                                 1000 * sprof.draft_call(1)))
            return profiles, measured_scales

        # cool GPU, no throttling, memory headroom, no other program on the GPU. A flagged
        # attempt (something started during the measurement) is measured again, up to
        # three times; the last attempt's flags are kept. Tiny test models time nothing.
        tiny = cell["target"].startswith("tiny")
        attempt = 0
        while True:
            attempt += 1
            if tiny:
                timing = dict(conditions(), flags=[])
            else:
                timing = ready_for_timing(
                    0.0, log=lambda m: self.log("  " + m), pause_roots=[self.out],
                    idle_s=float(self.plan.get("timing_idle_s", 30.0)), max_temp_c=75.0,
                    max_wait_s=float(self.plan.get("max_wait_s", 6 * 3600)),
                    foreign_base=self.foreign_base)
            profiles, measured_scales = measure()
            after_timing = conditions()
            timing_flags = spill_flags(timing, after_timing, foreign_base=self.foreign_base)
            self.log("  timing conditions (attempt %d): %.0f C, SM %s MHz, %.1f/%.1f GB GPU "
                     "memory, other programs %.1f GiB, cooled %.0f s%s"
                     % (attempt, timing.get("temperature_c") or -1, timing.get("sm_clock_mhz"),
                        (timing.get("memory_used_mib") or 0) / 1024,
                        (timing.get("memory_total_mib") or 0) / 1024,
                        timing.get("foreign_gib") or 0,
                        (timing.get("cooldown") or {}).get("cooldown_seconds") or 0,
                        "; FLAGS: " + "; ".join(timing_flags) if timing_flags else ""))
            if not timing_flags or attempt >= 3 or tiny:
                break
            self.log("  the conditions changed during the measurement: measuring again")
        regime = regime_sweep()
        report_profiles = [p.name for p in profiles]
        n_sources = len(drafts) + (1 if cell.get("ngram") else 0)
        if self.plan.get("methods") in ("paper", "smoke"):
            methods = paper_methods(report_profiles, n_sources, smoke, big=bool(train_cases))
        else:
            methods = default_methods(report_profiles, n_sources)
        if self.plan.get("methods") == "confirm":
            methods = confirm_methods(report_profiles, n_sources, self.plan["selected"])
        if self.plan.get("methods") == "budget":
            from .registry import BUDGETS, budget_methods
            methods = budget_methods(report_profiles, n_sources,
                                     tuple(self.plan.get("budgets", BUDGETS)))
        if self.plan.get("methods") == "long":
            from .registry import long_methods
            methods = long_methods(report_profiles, n_sources)
        if self.plan.get("methods") in ("decisive", "decisive-core"):
            from .registry import decisive_methods
            methods = decisive_methods(report_profiles, n_sources,
                                       core=self.plan["methods"] == "decisive-core")
        if cell.get("methods") == "core":
            methods = core_baselines(report_profiles)
        if explicit_methods(self.plan):
            methods = explicit_methods(self.plan)
        if self.plan.get("keep"):
            keep = set(self.plan["keep"])
            dropped = [m for m in methods if not is_prior_art(m) and m not in keep]
            methods = [m for m in methods if is_prior_art(m) or m in keep]
            self.log("  weeded out by the quick check: %d methods" % len(dropped))
        methods = self._available(methods, profiles + regime)
        stream = [p for p in report_profiles if p.startswith("stream")]
        emulate = EMULATE + (EMULATE_MULTI if n_sources > 1 else []) + \
            (["beliefspec@%s" % stream[0]] if stream else [])
        if smoke:
            emulate = ["chain:k=8", "specexec:k=32,b=4", "belief:k=32", "belief:k=32,probe=1",
                       "funnel:k=32,keep=8,layer=0.5"]
        seeds = {c.case_id: getattr(c, "seed", 0) for c in cases}
        seeds.update({c["case_id"]: c.get("seed", 0) for c in meta["corpus"]})
        self.log("run %s T=%g: %d calibration + %d evaluation prompts, %d methods, "
                 "sources %s" % (cell["id"], temp, len(calib), len(evaluation), len(methods),
                                 [source_name(x) for x in drafts]
                                 + (["ngram"] if cell.get("ngram") else [])))
        t0 = time.time()
        run(d / "run", drafts, calib, evaluation, methods, profiles + regime, report_profiles,
            target_lm=target, emulate_methods=emulate if target is not None else [],
            emulate_cases=self.plan["emulate_cases"] if target is not None else 0,
            regime_profiles=[p.name for p in regime],
            meta={"cell": cell["id"], "target_model": cell["target"],
                  "drafts": cell["drafts"], "prompts": self.plan["prompts"],
                  "max_new": self.plan["max_new"], "role": cell.get("role", ""),
                  "conditions": {"at_load": at_load, "timing_before": timing,
                                 "timing_after": after_timing,
                                 "flags": load_flags + timing_flags}},
            ngram=bool(cell.get("ngram")), temperature=temp, seeds=seeds,
            measured_scales=measured_scales, train_cases=train_cases,
            log=lambda m: self.log("  " + m), checkpoint=self._checkpoint)
        end = conditions()
        cell_flags = spill_flags(at_load, end)
        if cell_flags:
            self.log("  WARNING over the cell: %s" % "; ".join(cell_flags))
        _free(target, *drafts)
        gates = run_all(d / "run")
        self.log("  gates: %s" % "; ".join("%s: %s" % (k, _gate_line(k, v))
                                           for k, v in gates.items()))
        (d / "done.json").write_text(json.dumps(
            {"seconds": time.time() - t0, "finished": time.time(),
             "conditions_end": end, "flags": load_flags + timing_flags + cell_flags},
            default=str), encoding="utf-8")
        return True

    def _available(self, methods: list[str], profiles) -> list[str]:
        names = {p.name for p in profiles}
        keep = [m for m in methods if "@" not in m or m.split("@", 1)[1] in names]
        dropped = sorted(set(methods) - set(keep))
        if dropped:
            self.log("  not run here (profile not available in this cell): %s"
                     % ", ".join(dropped))
        return keep

    def _corpus(self, target, temp: float, spec: str | None = None) -> dict:
        spec = spec or self.plan["prompts"]
        if spec.startswith("synthetic:"):
            arg = spec.split(":")[1]
            rng = random.Random(0)
            # synthetic:N = prompts 0..N-1; synthetic:A-B = prompts A..B-1 (disjoint sets)
            a, b = (int(x) for x in arg.split("-")) if "-" in arg else (0, int(arg))
            cases = []
            for i in range(a, b):
                cid = "synthetic-%d" % i
                if a:
                    rng = random.Random(1000 + i)
                prompt = [rng.randrange(128) for _ in range(10)]
                seed = case_seed(cid, 0)
                cases.append({"case_id": cid, "task": "task-%s" % "ab"[i % 2], "seed": seed,
                              "prompt_token_ids": prompt,
                              "generated_token_ids": target.greedy(
                                  prompt, self.plan["max_new"], temperature=temp, seed=seed)})
            return {"schema": "speclab-corpus-2", "target_model": target.name,
                    "temperature": temp, "corpus": cases}
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(getattr(target, "tokenizer_name", target.name))
        data = collect(target, tok, load_prompts(spec), self.plan["max_new"],
                       log=lambda m: self.log("  " + m), temperature=temp,
                       checkpoint=self._checkpoint)
        data["prompts"] = spec
        return data


def detach(argv: list[str], out: pathlib.Path) -> int:
    """Re-launch this command in a new session so it survives the terminal."""
    out.mkdir(parents=True, exist_ok=True)
    args = [a for a in argv if a != "--detach"]
    log = (out / "campaign.stdout.log").open("a", encoding="utf-8")
    proc = subprocess.Popen([sys.executable] + args, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True, cwd=os.getcwd())
    print("campaign started in the background: pid %d\n  watch: tail -f %s"
          % (proc.pid, out / "campaign.log"))
    return 0


# ------------------------------------------------------------------ consolidate

def consolidate(campaign_dir: pathlib.Path, log=print) -> pathlib.Path:
    """Merge every finished cell into tidy CSVs and one report."""
    out = campaign_dir / "consolidated"
    out.mkdir(parents=True, exist_ok=True)
    rows, tasks, depth, emul, train = [], [], [], [], []
    runs = sorted(campaign_dir.glob("cells/*/T*/run/summary.json"))
    for path in runs:
        res = json.loads(path.read_text(encoding="utf-8"))
        cell = path.parts[-4]
        temp = res["meta"].get("temperature", 0.0)
        base = {"cell": cell, "temperature": temp, "target": res["meta"].get("target_model"),
                "sources": "+".join(res["meta"].get("sources", []))}
        picks = res.get("picks") or {}
        for method, m in res["eval"]["methods"].items():
            rank, mid, tier = classify(method)
            for pname, prof in m["profiles"].items():
                rows.append({**base, "priority": rank, "method_id": mid, "tier": tier,
                             "method": method, "family": report.family_of(method),
                             "profile": pname, "tau": m["tau"],
                             "tau_lo": m["tau_ci"][0], "tau_hi": m["tau_ci"][1],
                             "nodes_per_pass": m["nodes_per_pass"],
                             "tokens_per_node": m["node_efficiency"],
                             "draft_calls_per_pass": m["draft_calls_per_pass"],
                             "planner_ms_per_pass": m["planner_ms_per_pass"],
                             "s_per_token": prof["seconds_per_token"],
                             "speedup_vs_ar": prof["speedup_vs_ar"],
                             "speedup_vs_ar_lo": prof["speedup_vs_ar_ci"][0],
                             "speedup_vs_ar_hi": prof["speedup_vs_ar_ci"][1],
                             "speedup_vs_chain8": prof.get("speedup_vs_chain:k=8"),
                             "speedup_vs_chain8_lo": (prof.get("speedup_vs_chain:k=8_ci")
                                                      or [None, None])[0],
                             "speedup_vs_chain8_hi": (prof.get("speedup_vs_chain:k=8_ci")
                                                      or [None, None])[1],
                             "target_share": prof["breakdown_share"]["target"],
                             "draft_share": prof["breakdown_share"]["draft"],
                             "planner_share": prof["breakdown_share"]["planner"],
                             "picked_on_calibration": method in (picks.get(pname) or {}).values(),
                             "tau_p10_over_prompts": m.get("tau_p10_over_prompts"),
                             "share_passes_one_token": m.get("share_passes_one_token"),
                             "worst10_s_per_token": prof.get("worst10_seconds_per_token"),
                             "feedback": res["meta"].get("feedback"),
                             "cases": m["cases"]})
            for task, t in m["by_task"].items():
                tasks.append({**base, "method": method, "task": task, "tau": t["tau"],
                              "cases": t["cases"]})
            for r in m["acceptance_by_depth"]:
                depth.append({**base, "method": method, **r})
        for method, c in (res.get("emulation") or {}).items():
            emul.append({**base, "method": method,
                         **{k: v for k, v in c.items() if k != "first_mismatch"}})
        for method, info in (res.get("training") or {}).items():
            train.append({**base, "method": method, **info})

    def write(name, items):
        if not items:
            return
        keys = list(dict.fromkeys(k for it in items for k in it))
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(items)

    gates = []
    for path in runs:
        run_dir = path.parent
        cell = path.parts[-4]
        temp = json.loads(path.read_text(encoding="utf-8"))["meta"].get("temperature", 0.0)
        for name in ("knee", "regimes", "rescue"):
            f = run_dir / ("analysis_%s.json" % name)
            if f.exists():
                res = json.loads(f.read_text(encoding="utf-8"))
                row = {"cell": cell, "temperature": temp, "gate": name,
                       "summary": _gate_line(name, res)}
                if name == "regimes":
                    for g in ("G4a", "G4b"):
                        if g in res:
                            row[g + "_passes"] = res[g]["passes"]
                            row[g + "_relative_improvement"] = round(
                                res[g]["relative_improvement"], 4)
                gates.append(row)
    # measurement conditions per cell (guard.py): what the timed numbers ran under
    conds = []
    for path in runs:
        meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
        c = meta.get("conditions") or {}
        tb = c.get("timing_before") or {}
        conds.append({"cell": path.parts[-4], "temperature": meta.get("temperature", 0.0),
                      "temperature_c": tb.get("temperature_c"),
                      "sm_clock_mhz": tb.get("sm_clock_mhz"),
                      "power_w": tb.get("power_w"), "throttle_reasons": tb.get("throttle_reasons"),
                      "gpu_used_gb": round((tb.get("memory_used_mib") or 0) / 1024, 2),
                      "cooldown_s": (tb.get("cooldown") or {}).get("cooldown_seconds"),
                      "waited_s": tb.get("waited_s"),
                      "flags": "; ".join(c.get("flags") or [])})
    write("methods.csv", rows)
    write("gates.csv", gates)
    write("conditions.csv", conds)
    write("by_task.csv", tasks)
    write("acceptance_by_depth.csv", depth)
    write("emulation.csv", emul)
    write("training.csv", train)
    md = ["# Campaign report: %s" % campaign_dir.name, "",
          "%d finished cell runs. Every method, scored on evaluation prompts; anything "
          "tuned was tuned on calibration prompts. Speedups vs autoregressive and "
          "vs fixed chain k=8 with 95 %% cluster-bootstrap CIs. Profiles marked assumed are "
          "predictions; measured profiles come from this machine." % len(runs), ""]
    by_key: dict = {}
    for r in rows:
        by_key.setdefault((r["cell"], r["temperature"], r["profile"]), []).append(r)
    for (cell, temp, prof), items in sorted(by_key.items()):
        if prof.startswith("ratio-"):
            continue
        md += ["## %s, T=%g, profile %s" % (cell, temp, prof), "",
               "Methods in priority order (registry.py); baselines last. * = best of its "
               "family on calibration prompts.", "",
               "| # | method | tier | tokens/pass | speedup vs AR | vs chain k=8 |",
               "|---:|---|---|---:|---|---|"]
        for r in sorted(items, key=lambda r: (r["priority"] or 99, -(r["speedup_vs_ar"] or 0))):
            c8 = ("%.2f [%.2f, %.2f]" % (r["speedup_vs_chain8"], r["speedup_vs_chain8_lo"],
                                         r["speedup_vs_chain8_hi"])
                  if r["speedup_vs_chain8"] is not None else "-")
            md.append("| %s | %s%s | %s | %.2f | %.2f [%.2f, %.2f] | %s |" % (
                r["priority"] or "-", r["method"], " *" if r["picked_on_calibration"] else "",
                r["tier"], r["tau"], r["speedup_vs_ar"], r["speedup_vs_ar_lo"],
                r["speedup_vs_ar_hi"], c8))
        md.append("")
    if emul:
        md += ["## Emulation (real tree verification)", "",
               "| cell | T | method | cases exact | replay agreement | tie / other mismatches |",
               "|---|---:|---|---|---:|---|"]
        for e in emul:
            md.append("| %s | %g | %s | %s/%s | %.3f | %s / %s |" % (
                e["cell"], e["temperature"], e["method"], e["exact_cases"], e["cases"],
                e["replay_agreement"], e.get("tie_mismatches", 0), e.get("other_mismatches", 0)))
        md.append("")
    if gates:
        md += ["## Gates (pre-registered; scripts/speclab_analyze.py)", "",
               "| cell | T | gate | result |", "|---|---:|---|---|"]
        for g in gates:
            md.append("| %s | %g | %s | %s |" % (g["cell"], g["temperature"], g["gate"],
                                                 g["summary"]))
        md.append("")
    if conds:
        flagged = [c for c in conds if c["flags"]]
        md += ["## Measurement conditions (guard.py)", "",
               "Timed measurements in each cell (draft-step and resident pass cost) ran after a "
               "cooldown with no thermal throttling and no other GPU load. %s" % (
                   "Flagged cells: " + "; ".join("%s T=%g: %s" % (c["cell"], c["temperature"],
                                                                 c["flags"])
                                                for c in flagged)
                   if flagged else "No cell was flagged (throttling, near-full GPU memory, "
                                   "swap growth)."), ""]
    md += ["Data: methods.csv (one row per cell x temperature x method x profile), gates.csv, "
           "by_task.csv, "
           "acceptance_by_depth.csv, emulation.csv, training.csv, conditions.csv. Provenance: "
           "provenance-*.json in the campaign folder. Per-cell traces and figures: "
           "cells/<cell>/T<temp>/run/."]
    (out / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("consolidated %d runs into %s" % (len(runs), out))
    return out


def _gate_line(name: str, res: dict) -> str:
    if name == "knee":
        vals = [v for v in res.values() if isinstance(v, dict)]
        return ("n_free %s" % vals[0].get("n_free")) if vals else "no measured profile"
    if name == "rescue":
        pairs = res.get("pairs") or {}
        return ", ".join("%s rescue@8 %.2f" % (k, v.get("rescue_recall@8") or 0)
                         for k, v in pairs.items()) or res.get("verdict", "-")
    return res.get("verdict", "-")


def explicit_methods(plan: dict) -> list[str] | None:
    """A plan may list its methods (``"methods": [...]``) instead of naming a set, so a
    study replays only what its report reads (the precision study's figure reads one tree)."""
    methods = plan.get("methods")
    return list(dict.fromkeys(methods)) if isinstance(methods, list) else None


def estimate_hours(plan: dict, n_methods: int, skip: set | None = None) -> str:
    """Rough wall-clock estimate from the 2026-12-05 development run: about 0.026 s per
    prompt x method x new token with one 0.6B drafter on the RTX 5090; x1.4 with two
    model drafters, x1.5 at T = 1 (more passes). Corpus and RL training on top."""
    spec = plan["prompts"]
    kind, _, arg = spec.partition(":")
    if kind == "specbench":
        if "-" in arg:
            a, b = arg.split("-")
            prompts = 6 * (int(b) - int(a))
        else:
            prompts = 6 * int(arg) if arg else 480
    elif kind == "synthetic":
        prompts = int(arg)
    else:
        prompts = 4
    total = 0.0
    for cell in plan["cells"]:
        if skip and cell["id"] in skip:
            continue
        drafters = sum(not d.startswith("tiny") for d in cell["drafts"])
        n = 14 if cell.get("methods") == "core" else n_methods
        per = 0.026 * prompts * n * plan["max_new"] * (1.4 if drafters > 1 else 1.0)
        for t in plan["temperatures"]:
            total += per * (1.5 if t > 0 else 1.0) + prompts * plan["max_new"] * 0.04 + 1200
    if total < 600:
        return "%.0f min (rough)" % (total / 60)
    return "%.1f h (rough, from the development run; the log prints a measured ETA " \
           "after the first stage)" % (total / 3600)


def select_methods(screen_dir: pathlib.Path, top: int = 8) -> tuple[list[str], list[dict]]:
    """The screen's best new methods: time per token relative to the strongest
    published method in the same cell and temperature, under the streamed profile,
    averaged over the screen's cells and temperatures. Tier A/B candidates only;
    plus the best tier C reproduction as an extra strong baseline."""
    rows = list(csv.DictReader((screen_dir / "consolidated" / "methods.csv")
                               .open(encoding="utf-8")))
    rows = [r for r in rows if r["profile"].startswith("stream")]
    if not rows:
        raise ValueError("no streamed-profile rows in %s" % screen_dir)
    best_base: dict = {}
    for r in rows:
        if is_prior_art(r["method"]):
            key = (r["cell"], r["temperature"])
            best_base[key] = min(best_base.get(key, 1e9), float(r["s_per_token"]))
    score: dict = {}
    tiers: dict = {}
    for r in rows:
        if is_prior_art(r["method"]) or r["tier"] in ("-", ""):
            continue
        rel = best_base[(r["cell"], r["temperature"])] / float(r["s_per_token"])
        score.setdefault(r["method"], []).append(rel)
        tiers[r["method"]] = r["tier"]
    ranked = sorted(((sum(v) / len(v), m) for m, v in score.items()), reverse=True)
    # ablation-ladder rungs are always confirmed; they do not take a winner's slot
    chosen = [m for _, m in ranked if tiers[m] in ("A", "B") and m not in LADDER][:top]
    best_c = next((m for _, m in ranked if tiers[m] == "C"), None)
    if best_c:
        chosen.append(best_c)
    table = [{"method": m, "tier": tiers[m], "vs_best_published": round(v, 4),
              "selected": m in chosen} for v, m in ranked]
    return chosen, table


def resolve_plan(name_or_path: str) -> dict:
    if name_or_path in PLANS:
        return copy.deepcopy(PLANS[name_or_path])
    return json.loads(pathlib.Path(name_or_path).read_text(encoding="utf-8"))

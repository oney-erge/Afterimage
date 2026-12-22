#!/usr/bin/env python3
"""speclab: test bench for speculative-decoding planners.

Everything, one command. Screens every method on 60 prompts, picks the best,
confirms them against the published baselines on 120 held-out prompts x 3 models
x 2 temperatures; probes the hardware, resumes if interrupted, writes one report:

    python scripts/speclab.py campaign --detach            # the whole paper run
    python scripts/speclab.py campaign --dry-run           # what fits, rough time
    python scripts/speclab.py status results/speclab/<campaign>
    python scripts/speclab.py campaign --plan quick        # small models, ~1.5 h
    python scripts/speclab.py campaign --plan smoke        # 1 min, no downloads
    python scripts/speclab.py consolidate results/speclab/<campaign>
    python scripts/speclab.py hardware

Phase 0 quick check (run this first; root gives cold-cache streamed timings):

    scripts/speclab.ps1 --root poc --detach
    then: campaign --keep-from <quick check dir>   (later stages, survivors only)

Co-design (M26) and live tree verification on the streamed target (mode L):

    python scripts/speclab.py codesign <quick check dir>
    python scripts/speclab.py live --corpus <corpus.json> --draft Qwen/Qwen3-0.6B --h19 <h19>

From Windows: scripts/speclab.ps1 <same arguments> (runs inside WSL).

Quick start for a single run (downloads Qwen3-0.6B and Qwen3-1.7B if missing):

    python scripts/speclab.py quickstart

Smoke test (tiny random models on CPU, no downloads, under a minute):

    python scripts/speclab.py smoke

Step by step:

    # 1. record the target's greedy text once (the expensive part)
    python scripts/speclab.py corpus --target Qwen/Qwen3-8B --prompts specbench \\
        --max-new 128 --out results/speclab/corpus-qwen3-8b.json
    # 2. replay every method against it; emulate a few with real verification
    python scripts/speclab.py run --corpus results/speclab/corpus-qwen3-8b.json \\
        --draft Qwen/Qwen3-0.6B --target Qwen/Qwen3-8B --emulate-cases 6 \\
        --out results/speclab/run-qwen3-8b

Protocol: paper/paper2-speculation/TEST_FRAMEWORK.md (local) or the module
docstrings in afterimage/speclab/.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from afterimage.speclab import corpus as corpus_mod  # noqa: E402
from afterimage.speclab.cost import (CostProfile, builtin_profiles,  # noqa: E402
                                     measure_resident, regime_sweep)
from afterimage.speclab.planners import default_methods  # noqa: E402
from afterimage.speclab.run import run  # noqa: E402

# converted stores live under the WSL user's home; AFTERIMAGE_CAMPAIGN overrides
CAMPAIGN = pathlib.Path(os.environ.get("AFTERIMAGE_CAMPAIGN",
                                       pathlib.Path.home() / "afterimage_campaign"))
STORE_14B = CAMPAIGN / "qwen-qwen3-14b" / "store"

EMULATE_DEFAULT = ["chain:k=8", "kary:w=4-2-2-1-1-1-1-1", "sequoia:n=32,d=10",
                   "opt-tree:n=32", "specexec:k=64,b=8"]


def _profiles(args, extra: list[CostProfile] = ()) -> tuple[list[CostProfile], list[str]]:
    builtin = builtin_profiles()
    chosen = [builtin[n] for n in args.profiles.split(",") if n]
    for path in args.profile_json or []:
        chosen.append(CostProfile.load(path))
    chosen += list(extra)
    sweep = regime_sweep() if args.regime else []
    return chosen + sweep, [p.name for p in sweep]


def _methods(args, profile_names: list[str]) -> list[str]:
    if args.methods == "default":
        return default_methods(profile_names)
    return [m for m in args.methods.split(";") if m]


def cmd_corpus(args) -> int:
    from transformers import AutoTokenizer

    from afterimage.speclab.models import CausalLM, device_map

    tok = AutoTokenizer.from_pretrained(args.target)
    if args.reference_gpu_gib is not None:
        if args.device != "cuda" or args.dtype != "bfloat16":
            raise ValueError("bounded references require --device cuda --dtype bfloat16")
        lm = CausalLM.reference(args.target, args.reference_gpu_gib)
    else:
        lm = CausalLM.load(args.target, device=args.device, dtype=args.dtype)
    prompts = corpus_mod.load_prompts(args.prompts)
    data = corpus_mod.collect(lm, tok, prompts, args.max_new,
                              temperature=args.temperature, base_seed=args.seed,
                              batch=args.batch)
    data["prompts"] = args.prompts
    if args.reference_gpu_gib is not None:
        data["reference_gpu_gib"] = args.reference_gpu_gib
        data["reference_device_map"] = {k: str(v) for k, v in device_map(lm.model).items()}
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data), encoding="utf-8")
    print("wrote %s (%d cases)" % (out, len(data["corpus"])))
    return 0


def cmd_run(args) -> int:
    from afterimage.speclab.models import CausalLM

    meta, cases = corpus_mod.load_corpus(args.corpus)
    calib, evaluation = corpus_mod.split(cases, args.calib_frac, args.seed)
    drafts = [CausalLM.load(d, device=args.device, dtype=args.dtype, topk=args.topk)
              for d in args.draft]
    draft = drafts[0]
    target = None
    extra = []
    if args.target:
        target = CausalLM.load(args.target, device=args.device, dtype=args.dtype, topk=4)
        if args.measure_cost:
            c = evaluation[0]
            tctx = target.prefill(c.prompt_ids + c.ref_ids, len(c.prompt_ids))
            dctx = draft.prefill(c.prompt_ids + c.ref_ids, len(c.prompt_ids))
            prof = measure_resident(target, draft, tctx, dctx)
            print("measured resident profile: T(1)=%.4f s, T(256)=%.4f s, t_d(1)=%.4f s"
                  % (prof.target_pass(1), prof.target_pass(256), prof.draft_call(1)))
            extra.append(prof)
            del tctx, dctx
    profiles, regime = _profiles(args, extra)
    report_profiles = [p.name for p in profiles if p.name not in regime]
    n_sources = len(drafts) + (1 if args.ngram else 0)
    methods = (default_methods(report_profiles, n_sources) if args.methods == "default"
               else _methods(args, report_profiles))
    emulate_methods = [m for m in args.emulate_methods.split(";") if m] if target else []
    seeds = {c["case_id"]: c.get("seed", 0) for c in meta["corpus"]}
    run(pathlib.Path(args.out), drafts, calib, evaluation, methods, profiles,
        report_profiles, max_tokens=args.max_tokens, target_lm=target,
        emulate_methods=emulate_methods, emulate_cases=args.emulate_cases,
        regime_profiles=regime, ngram=args.ngram,
        temperature=float(meta.get("temperature", 0.0)), seeds=seeds,
        meta={"corpus": args.corpus, "target_model": meta.get("target_model"),
              "draft_models": args.draft, "calib_cases": len(calib),
              "eval_cases": len(evaluation), "max_tokens": args.max_tokens})
    return 0


def cmd_quickstart(args) -> int:
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    out = pathlib.Path(args.out or "results/speclab/quickstart-%s" % stamp)
    corpus_path = out / "corpus.json"
    if not corpus_path.exists():
        cmd_corpus(argparse.Namespace(target=args.target, prompts=args.prompts,
                                      max_new=args.max_new, out=str(corpus_path),
                                      device=args.device, dtype=args.dtype,
                                      temperature=0.0, seed=0))
    ns = argparse.Namespace(
        corpus=str(corpus_path), draft=[args.draft], target=args.target, device=args.device,
        dtype=args.dtype, topk=32, calib_frac=0.34, seed=0, max_tokens=None,
        measure_cost=True, profiles="stream-3080-qwen14b", profile_json=[], regime=True,
        methods="default", emulate_methods=";".join(EMULATE_DEFAULT),
        emulate_cases=args.emulate_cases, out=str(out), ngram=True)
    return cmd_run(ns)


def cmd_smoke(args) -> int:
    """Tiny random models on CPU: checks the whole pipeline, not any result."""
    import copy
    import random

    import torch
    import transformers

    from afterimage.speclab.corpus import Case
    from afterimage.speclab.models import CausalLM

    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=512, tie_word_embeddings=False)
    target_model = transformers.Qwen3ForCausalLM(cfg).float()
    target_model.config._attn_implementation = "sdpa"
    draft_model = copy.deepcopy(target_model)
    with torch.no_grad():
        for prm in draft_model.parameters():
            prm.add_(torch.randn_like(prm) * args.noise * prm.std())
    target = CausalLM(target_model, "tiny-target", topk=4)
    draft = CausalLM(draft_model, "tiny-draft (target + noise)", topk=16)
    rng = random.Random(0)
    cases = []
    for i in range(args.cases):
        prompt = [rng.randrange(128) for _ in range(10)]
        cases.append(Case("synthetic-%d" % i, "task-%s" % "ab"[i % 2], prompt,
                          target.greedy(prompt, args.max_new)))
    calib, evaluation = corpus_mod.split(cases, 0.34)
    profiles = list(builtin_profiles().values()) + regime_sweep()
    regime = [p.name for p in profiles if p.name.startswith("ratio-")]
    report_profiles = [p.name for p in profiles if p.name not in regime]
    methods = default_methods(report_profiles)
    out = pathlib.Path(args.out)
    result = run(out, draft, calib, evaluation, methods, profiles, report_profiles,
                 target_lm=target, emulate_methods=EMULATE_DEFAULT,
                 emulate_cases=len(evaluation), regime_profiles=regime,
                 meta={"smoke": True, "noise": args.noise})
    checks = result["emulation"]
    ok = all(c["exact_cases"] == c["cases"] and c["replay_agreement"] == 1.0
             for c in checks.values())
    tau8 = result["eval"]["methods"]["chain:k=8"]["tau"]
    print("smoke: %d methods, chain:k=8 tokens/pass %.2f, emulation %s"
          % (len(methods), tau8, "OK (exact, replay agrees)" if ok else "FAILED"))
    print(json.dumps(checks, indent=1))
    return 0 if ok else 1


def _apply_overrides(plan: dict, args) -> dict:
    if args.prompts:
        plan["prompts"] = args.prompts
    if args.temperatures:
        plan["temperatures"] = [float(t) for t in args.temperatures.split(",")]
    if args.max_new:
        plan["max_new"] = args.max_new
    return plan


def _select(camp, screen_dir: pathlib.Path, top: int, out: pathlib.Path) -> list[str]:
    chosen, table = camp.select_methods(screen_dir, top)
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(
        {"from": str(screen_dir), "top": top, "selected": chosen, "ranking": table},
        indent=1), encoding="utf-8")
    print("selected from %s: %s" % (screen_dir, ", ".join(chosen)))
    return chosen


def cmd_campaign(args) -> int:
    from afterimage.speclab import campaign as camp

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    out = pathlib.Path(args.out or "results/speclab/campaign-%s-%s"
                       % (pathlib.Path(args.plan).stem, stamp))
    if args.detach:
        argv = [str(pathlib.Path(__file__).resolve())] + [a for a in sys.argv[1:]]
        if not args.out:
            argv += ["--out", str(out)]
        return camp.detach(argv, out)
    kw = dict(allow_offload=args.allow_offload, wait_gpu_min=args.wait_gpu, only=args.only)
    if args.plan == "two-stage":
        # screen every method on 60 prompts, pick the best, confirm them with baselines
        # on 120 held-out prompts x 3 models x 2 temperatures; one unattended run
        screen = camp.resolve_plan("screen")
        if args.keep_from:
            screen["keep"] = json.loads((pathlib.Path(args.keep_from) / "consolidated"
                                         / "poc_keep.json").read_text(encoding="utf-8"))
        if args.temperatures:
            screen["temperatures"] = [float(t) for t in args.temperatures.split(",")][:1]
        camp.Campaign(out / "screen", screen, **kw).run(dry_run=args.dry_run)
        confirm = camp.resolve_plan("confirm")
        if args.temperatures:
            confirm["temperatures"] = [float(t) for t in args.temperatures.split(",")]
        confirm["top"] = args.top or confirm["top"]
        if args.dry_run:
            confirm["selected"] = []
            return camp.Campaign(out / "confirm", confirm, **kw).run(dry_run=True)
        confirm["selected"] = _select(camp, out / "screen", confirm["top"], out / "confirm")
        return camp.Campaign(out / "confirm", confirm, **kw).run()
    plan = _apply_overrides(camp.resolve_plan(args.plan), args)
    if args.h19:
        plan["h19_result"] = args.h19
    if args.keep_from:
        keep_file = pathlib.Path(args.keep_from) / "consolidated" / "poc_keep.json"
        plan["keep"] = json.loads(keep_file.read_text(encoding="utf-8"))
        print("keeping %d methods from the quick check %s" % (len(plan["keep"]), keep_file))
    if plan.get("methods") == "confirm":
        if not args.source and "selected" not in plan:
            raise SystemExit("--plan confirm needs --from <screen campaign directory>")
        plan["top"] = args.top or plan.get("top", 8)
        if args.source:
            plan["selected"] = _select(camp, pathlib.Path(args.source), plan["top"], out)
    return camp.Campaign(out, plan, **kw).run(dry_run=args.dry_run)


def cmd_poc(args) -> int:
    """Phase 0 quick check, unattended: H19 on the streamed Qwen3-14B (cold cache when
    run as root), then every method on its text under the measured streamed cost, the
    drafter-size check, and POC_VERDICTS.md with what to keep."""
    import os
    import subprocess
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    out = pathlib.Path(args.out or "results/speclab/poc-%s" % stamp)
    out.mkdir(parents=True, exist_ok=True)
    if args.detach:
        argv = [sys.executable, str(pathlib.Path(__file__).resolve())] + \
            [a for a in sys.argv[1:] if a != "--detach"]
        if not args.out:
            argv += ["--out", str(out)]
        log = (out / "poc.stdout.log").open("a", encoding="utf-8")
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, cwd=os.getcwd())
        print("quick check started in the background: pid %d\n  progress: speclab.py status %s"
              % (proc.pid, out))
        return 0
    log_path = out / "campaign.log"

    def note(msg):
        line = "%s phase 0: %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    if args.wait_gpu_gb:
        import time
        from afterimage.speclab.campaign import gpu_state
        need, window = args.wait_gpu_gb, args.idle_minutes
        streak, last_note = 0, 0.0
        while streak < max(1, window):
            st = gpu_state() or {"free_gb": 0.0, "util": None}
            idle = st["free_gb"] >= need and (st["util"] is None or st["util"] < 10)
            streak = streak + 1 if idle else 0
            if streak < max(1, window):
                if time.time() - last_note > 600:
                    note("waiting for the GPU: %.1f GB free, load %s %%; need %.0f GB free "
                         "and idle for %d minutes in a row" % (st["free_gb"], st["util"],
                                                               need, window))
                    last_note = time.time()
                time.sleep(60)
        note("GPU free and idle (%.0f GB+ for %d minutes): starting" % (need, window))
    is_root = hasattr(os, "geteuid") and os.geteuid() == 0
    from afterimage.speclab.guard import wait_if_paused, write_provenance
    try:
        prov = write_provenance(out, models=[args.model, "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B",
                                             "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"],
                                stores=[args.store], extra={"poc": vars(args) | {"fn": None}})
        note("provenance: %s" % prov.name)
    except Exception as exc:
        note("WARNING: provenance not written: %s" % exc)
    wait_if_paused(out, note)
    h19 = out / "h19.json"
    if not h19.exists():
        note("H19 knee on the streamed %s (store %s, VRAM budget %s GB, %s cache)"
             % (args.model, args.store, args.vram_budget_gb,
                "cold" if is_root else "WARM: not root, page cache not dropped"))
        cmd = [sys.executable, "scripts/run_h19_candidate_sweep.py", "--model", args.model,
               "--store", args.store, "--vram-budget-gb", str(args.vram_budget_gb),
               "--repeats", str(args.repeats), "--allow-dirty-tree", "--out", str(h19)]
        with (out / "h19.log").open("a", encoding="utf-8") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not h19.exists():
            note("H19 FAILED (exit %d); see %s. Continuing with the assumed stream profile."
                 % (rc, out / "h19.log"))
    if h19.exists():
        knees = json.loads(h19.read_text(encoding="utf-8")).get(
            "candidate_parallelism_knee_by_case")
        note("H19 finished: knee by prompt %s" % knees)
    # the same sweep at more budgets: tells the co-design which pass-time form holds
    for gb in [float(x) for x in (args.extra_budgets or "").split(",") if x]:
        extra = out / ("h19-%ggb.json" % gb)
        if extra.exists():
            continue
        wait_if_paused(out, note)
        note("H19 at a second VRAM budget, %g GB (co-design pass-time model)" % gb)
        cmd = [sys.executable, "scripts/run_h19_candidate_sweep.py", "--model", args.model,
               "--store", args.store, "--vram-budget-gb", str(gb),
               "--repeats", str(args.repeats), "--allow-dirty-tree", "--out", str(extra)]
        with (out / "h19.log").open("a", encoding="utf-8") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            note("H19 at %g GB FAILED (exit %d); co-design will use one budget" % (gb, rc))
    wait_if_paused(out, note)
    cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), "campaign", "--plan", "poc",
           "--out", str(out)] + (["--h19", str(h19)] if h19.exists() else [])
    if is_root:  # hand the campaign to the normal user: model caches stay theirs
        import pwd
        user = os.environ.get("SPECLAB_USER") or os.environ.get("SUDO_USER")
        if not user:  # fall back to the owner of this checkout
            user = pwd.getpwuid(pathlib.Path(__file__).stat().st_uid).pw_name
        if user == "root":
            raise SystemExit("set SPECLAB_USER to the account that owns the model caches")
        cmd = ["runuser", "-u", user, "--", "env", "HOME=%s" % pwd.getpwnam(user).pw_dir] + cmd
    note("quick-check campaign: %s" % " ".join(cmd[-8:]))
    rc = subprocess.run(cmd).returncode
    note("finished (exit %d): %s" % (rc, out / "consolidated" / "POC_VERDICTS.md"))
    manifest = pathlib.Path(args.store) / "manifest.json"
    if h19.exists() and manifest.exists():
        try:
            from afterimage.speclab import codesign
            codesign.run(out, sorted(str(p) for p in out.glob("h19*.json")), str(manifest),
                         [6.0, 8.0, 12.0, 16.0, 20.0], out / "consolidated" / "codesign",
                         log=note)
        except Exception as exc:  # the verdicts stand on their own
            note("co-design step failed: %s: %s" % (type(exc).__name__, exc))
    return rc


def _decisive_inputs(args):
    from afterimage.speclab import decisive
    runs = []
    for d in args.dirs:
        runs += sorted(p.parent for p in pathlib.Path(d).glob("cells/*/T0/run/summary.json"))
    cells = []
    for rd in runs:
        meta = json.loads((rd / "summary.json").read_text(encoding="utf-8"))["meta"]
        if meta.get("max_new") != args.max_new or meta.get("role") == "heldout":
            continue
        cells.append(decisive.load_cell(rd))
    times = decisive.PassTimes(args.h19)
    geom = decisive.geometry(args.manifest)
    if args.escape_rate is not None:
        geom["escape_rate"] = args.escape_rate
    awq = None
    if args.awq:
        from afterimage.speclab.compact import _local_dir
        from safetensors import safe_open
        path = _local_dir(args.awq)
        awq = 0
        for f in path.glob("*.safetensors"):
            with safe_open(str(f), framework="pt") as h:
                for k in h.keys():
                    if "embed_tokens" in k or not (k.endswith((".qweight", ".qzeros", ".scales"))
                                                   or k == "lm_head.weight"):
                        continue
                    sl = h.get_slice(k)
                    n = 1
                    for d in sl.get_shape():
                        n *= d
                    awq += n * (2 if sl.get_dtype() in ("F16", "BF16") else 4)
    return cells, times, geom, awq


def cmd_decisive(args) -> int:
    """Stage R of the decisive test (DECISION_RULES.md section 12): bit-split against every
    published contender under the same GPU memory, from replay cells and H19 pass times."""
    from afterimage.speclab import decisive
    cells, times, geom, awq = _decisive_inputs(args)
    budgets = [float(x) for x in args.budgets.split(",")]
    res = decisive.analyze(cells, geom, times, budgets, awq_bytes=awq)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "decisive.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (out / "DECISIVE.md").write_text(decisive.report(res), encoding="utf-8")
    print(decisive.report(res))
    return 0


def cmd_decisive_final(args) -> int:
    """Stage L: calibrate stage R on the live runs, pair ours with each live contender,
    and write the final verdict (FINAL_DECISIVE.md)."""
    from afterimage.speclab import decisive
    cells, times, geom, awq = _decisive_inputs(args)
    budgets = [float(x) for x in args.budgets.split(",")]
    stage_r = decisive.analyze(cells, geom, times, budgets, awq_bytes=awq)
    live = {"ours": decisive.live_arm(pathlib.Path(args.ours))}
    for item in args.contender:
        name, rest = item.split("=", 1)            # specs contain "=" (kind=awq)
        spec, run = rest.rsplit("=", 1)
        arm = decisive.arm_for(spec, name, geom, awq)
        live[name] = dict(decisive.live_arm(pathlib.Path(run)), arm=arm)
    fin = decisive.final(cells, geom, times, live, awq, V=args.live_vram_gb, budgets=budgets)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "final.json").write_text(json.dumps({"stage_r": stage_r, "final": fin}, indent=1,
                                               default=str), encoding="utf-8")
    text = decisive.final_report(stage_r, fin)
    (out / "FINAL_DECISIVE.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def cmd_codesign(args) -> int:
    """M26: drafter x tree size x placement under one memory budget, from a quick check."""
    from afterimage.speclab import codesign
    base = pathlib.Path(args.dir)
    h19 = args.h19 or sorted(str(p) for p in base.glob("h19*.json"))
    if not h19:
        print("no H19 sweep: give --h19 (scripts/run_h19_candidate_sweep.py output)")
        return 1
    out = pathlib.Path(args.out or base / "consolidated" / "codesign")
    budgets = [float(x) for x in args.budgets.split(",")]
    codesign.run(base, h19, args.manifest, budgets, out, proxy_bf16_gb=args.proxy_bf16_gb)
    if args.traces_tree:
        h2d = json.loads(pathlib.Path(args.h2d).read_text(encoding="utf-8"))
        res = codesign.tree_aware_placement(
            args.manifest, args.traces_single, args.traces_tree, args.vram_budget_gb,
            args.ram_budget_gb, float(h2d["median_stable_gbps"]))
        (out / "tree_aware_placement.json").write_text(json.dumps(res, indent=1),
                                                       encoding="utf-8")
        print("tree-aware placement (H6.5 re-solved on tree-pass traces): %s" % res)
    print((out / "CODESIGN.md").read_text(encoding="utf-8"))
    return 0


def _graph_drafting() -> bool:
    """Live drafters run as CUDA-graph replays unless AFTERIMAGE_GRAPH_DRAFT=0."""
    import os

    import torch
    return os.environ.get("AFTERIMAGE_GRAPH_DRAFT", "1") != "0" and torch.cuda.is_available()


def _check_live_gpu(cap_gb: float) -> None:
    import os
    from afterimage.speclab.guard import _cmd, gpu_snapshot

    snap = gpu_snapshot()
    if not snap or snap.get("util_percent") is None:
        raise RuntimeError("GPU occupancy could not be verified")
    free_gb = ((snap.get("memory_total_mib") or 0) - (snap.get("memory_used_mib") or 0)) \
        * (1 << 20) / 1e9
    processes = _cmd(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                      "--format=csv,noheader,nounits"])
    rows = [line.split(",", maxsplit=1) for line in (processes or "").splitlines() if "," in line]
    # WDDM can list desktop processes without per-process GPU memory measurements.
    occupied = any(pid.strip().isdigit() and int(pid) != os.getpid()
                   and memory.strip().isdigit() and int(memory) > 0 for pid, memory in rows)
    if occupied or snap["util_percent"] >= 10 or free_gb < cap_gb:
        raise RuntimeError("GPU is occupied or has insufficient room: %.1f GB free, %s%% load"
                           % (free_gb, snap["util_percent"]))


def _cold_before_pass(engine, cold: bool):
    if not cold:
        return None
    import os
    from scripts.run_bounded_suite import drop_caches

    if not (hasattr(os, "geteuid") and os.geteuid() == 0):
        raise ValueError("--cold requires write access to /proc/sys/vm/drop_caches (root)")

    def drop():
        engine.quiesce_prefetch()
        ok, err = drop_caches()
        if not ok:
            raise RuntimeError("page cache drop failed: %s" % err)

    return drop


def _plan_subspec(args, total_gb: float, context: int) -> dict:
    """SubSpec live: the largest K for which decoder layers [0, K) resident (exact, shared
    with the drafter), the AWQ checkpoint's layers [K, L) as whole-layer substitutes and
    the streaming headroom fit ``total_gb``. ``--subspec-layers`` fixes K."""
    from afterimage.speclab.compact import _local_dir
    from afterimage.speclab.subspec_live import awq_layer_bytes, choose_layers
    sub_dir = _local_dir(args.subspec)
    awq, group = awq_layer_bytes(sub_dir)
    manifest = json.loads((pathlib.Path(args.store) / "manifest.json").read_text(
        encoding="utf-8"))["tensors"]
    per_layer: dict = {}
    for key, meta in manifest.items():
        parts = key.split(".")
        if len(parts) > 3 and parts[:2] == ["model", "layers"]:
            per_layer[parts[2]] = per_layer.get(parts[2], 0) + int(meta["orig_bytes"])
    # two streamed layers in flight (decode + prefetch), the workspace, KV and slack
    headroom = 2 * max(per_layer.values()) / 1e9 + args.workspace_gb + 0.5
    K, info = choose_layers(total_gb, manifest, awq, headroom)
    if args.subspec_layers is not None:
        K, info = args.subspec_layers, dict(info, resident_layers=args.subspec_layers,
                                            forced=True)
    print("subspec plan: decoder layers [0, %d) resident and shared, %d AWQ layers as "
          "substitutes (%.2f GB), %.2f GB resident, headroom %.2f GB, cap %.2f GB"
          % (K, info["n_layers"] - K, info["substitute_gb"], info["resident_gb"], headroom,
             total_gb))
    return {"sub_dir": str(sub_dir), "group": group, "resident_layers": K, "plan": info,
            "total_gb": total_gb}


def cmd_live(args) -> int:
    """Mode L: methods generate live on the streamed target, with tree verification."""
    import hashlib
    import torch
    from afterimage.runtime.config import EngineConfig
    from afterimage.runtime.streaming_engine import StreamingLosslessModel
    from afterimage.speclab.campaign import load_lm
    from afterimage.speclab.cost import monotone, stream_from_h19
    from afterimage.runtime.w12_store import W12DraftModel, W12_SCHEMA_VERSION
    from afterimage.speclab.live import LiveTarget, run_live
    from afterimage.speclab.models import CausalLM

    methods = [m for m in args.methods.split(";") if m]
    if not methods or args.cases < 1 or (args.max_tokens is not None and args.max_tokens < 1):
        raise ValueError("live requires methods, a positive case count and a positive token limit")
    if args.fixed_tokens and args.max_tokens is None:
        raise ValueError("--fixed-tokens requires --max-tokens")
    if args.fixed_tokens and args.reference_length:
        raise ValueError("choose fixed tokens or each prompt's reference length")
    ordered = getattr(args, "preserve_corpus_order", False)
    if ordered and (args.resume or args.fixed_tokens or args.calib_frac != 0):
        raise ValueError("--preserve-corpus-order requires --calib-frac 0 and a fresh run "
                         "without --resume or --fixed-tokens")
    if args.natural_eos and (args.fixed_tokens or args.reference_length or not args.max_tokens):
        raise ValueError("--natural-eos needs --max-tokens and no other length mode")
    if not args.draft and not args.bitsplit and not args.subspec and any(m != "ar" for m in methods):
        raise ValueError("live speculation requires --draft, --bitsplit or --subspec")
    if args.bitsplit and args.draft:
        raise ValueError("--bitsplit uses the W12 store as the drafter")
    if args.bitsplit and args.placement_plan:
        raise ValueError("--placement-plan applies to a standard store")
    if args.trace and (args.bitsplit or args.total_vram_gb or args.placement_plan):
        raise ValueError("--trace records calibration traces under the all-streamed placement")
    if args.train and not (args.draft or args.bitsplit or args.subspec):
        raise ValueError("--train requires a drafter")
    manifest_bytes = (pathlib.Path(args.store) / "manifest.json").read_bytes()
    store_manifest = json.loads(manifest_bytes)
    target_store_sha = store_manifest.get("w12_source_manifest_sha256") or \
        hashlib.sha256(manifest_bytes).hexdigest()
    if args.bitsplit != (store_manifest.get("schema_version") == W12_SCHEMA_VERSION):
        raise ValueError("use --bitsplit with a W12 store and omit it with a standard store")
    if (args.vram_budget_gb is not None and args.vram_budget_gb <= 0
            or args.total_vram_gb is not None and args.total_vram_gb <= 0
            or args.tree_workspace_nodes < 0):
        raise ValueError("memory budgets must be positive and tree workspace non-negative")
    total_cap = args.total_vram_gb or ((args.vram_budget_gb or 8.0) if args.bitsplit else None)
    if total_cap is not None:
        _check_live_gpu(total_cap)
    if not torch.cuda.is_available():
        print("live mode needs the GPU")
        return 1
    meta, cases = corpus_mod.load_corpus(args.corpus)
    calib, evaluation = corpus_mod.split(cases, args.calib_frac, preserve_order=ordered)
    if ordered and args.cases != len(evaluation):
        raise ValueError("--cases must match the complete ordered schedule")
    if args.fit_corpus:
        if not args.train or args.calib_frac != 0:
            raise ValueError("--fit-corpus requires --train and --calib-frac 0")
        fit_meta, calib = corpus_mod.load_corpus(args.fit_corpus)
        for key in ("target_model", "temperature"):
            if fit_meta.get(key) != meta.get(key):
                raise ValueError(f"fit and evaluation corpora differ on {key}")
        if not calib or {c.case_id for c in calib} & {c.case_id for c in evaluation}:
            raise ValueError("fit corpus must contain separate training prompts")
    if args.fixed_tokens:
        evaluation = [case for case in evaluation if len(case.ref_ids) >= args.max_tokens]
    evaluation = evaluation[: args.cases]
    if not evaluation or (args.fixed_tokens and len(evaluation) < args.cases):
        raise ValueError("corpus has too few evaluation prompts with the requested reference length")
    if args.cold:
        _cold_before_pass(None, True)  # fail before loading models on unsupported hosts
    if total_cap is not None:
        available = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, total_cap * 1e9 / available), 0)
        # under a total cap every drafter byte belongs to the budget: no bench-only
        # decoded-weight cache (compact.cache_dequantized would size it from free memory)
        args.draft = [d + ",cache_gb=0" if d.startswith("compact:") and "cache_gb=" not in d
                      else d for d in args.draft]
    draft_start = torch.cuda.memory_allocated()
    drafts = [load_lm(x, topk=32) for x in args.draft]
    from afterimage.runtime.w12_kernels import fast_draft_available, install_fused_norms
    if fast_draft_available("cuda"):    # the same one-kernel RMSNorm every drafter gets
        for d in drafts:
            install_fused_norms(d.model, lambda: True)
    draft_bytes = torch.cuda.memory_allocated() - draft_start
    context = max(len(c.prompt_ids) + (args.max_tokens if args.natural_eos else
                  min(len(c.ref_ids), args.max_tokens or len(c.ref_ids)))
                  for c in evaluation) + args.tree_workspace_nodes
    context = max(context, args.min_context)
    target_budget = (args.vram_budget_gb or 8.0) if total_cap is None else total_cap - draft_bytes / 1e9
    if args.vram_budget_gb is not None:
        target_budget = min(target_budget, args.vram_budget_gb)
    if target_budget <= 0:
        raise ValueError("separate draft weights exhaust the shared VRAM budget")
    subspec = None
    if args.subspec:
        if args.bitsplit or args.draft or total_cap is None or args.trace or args.placement_plan:
            raise ValueError("--subspec needs a standard store, --total-vram-gb and no other "
                             "drafter")
        subspec = _plan_subspec(args, target_budget, context)
    profiles = dict(builtin_profiles())
    if args.trace:
        # H6.5 calibration traces must observe every decoder-layer tensor: record them
        # with the engine's default placement (every layer streamed), as
        # docs/h65/README.md does; the run's timings then describe that placement
        print("--trace: recording with every decoder layer streamed (H6.5 calibration "
              "placement); --vram-budget-gb is ignored for this run")
        cfg = EngineConfig(trace_events=True)
    else:
        placement = ({"representation_policy": "multi_state",
                      "representation_plan_state": args.placement_plan} if args.placement_plan else {})
        cfg = EngineConfig(vram_budget_gb=target_budget, ram_budget_gb=args.ram_budget_gb,
                           vram_safety_margin_gb=args.workspace_gb,
                           max_context=context if total_cap is not None else None, **placement)
        if subspec is not None:     # SubSpec keeps whole layers resident, no budget planner
            # (its headroom, the workspace included, is reserved in the split itself)
            cfg = EngineConfig(resident_layers=subspec["resident_layers"])
    from afterimage.speclab.guard import write_provenance
    pathlib.Path(args.out).mkdir(parents=True, exist_ok=True)
    if (pathlib.Path(args.out) / "live_requests.jsonl").exists() and not args.resume:
        raise FileExistsError("live output already contains requests; choose a fresh folder "
                              "or --resume")
    write_provenance(args.out, models=[args.model] + list(args.draft), stores=[args.store],
                     extra={"live": vars(args) | {"fn": None}, "vram_cap_gb": total_cap,
                            "draft_allocated_bytes": draft_bytes, "target_budget_gb": target_budget,
                            "subspec": subspec})
    engine = StreamingLosslessModel(args.model, args.store, device="cuda", config=cfg)
    try:
        if args.bitsplit and any(m != "ar" for m in methods):
            drafts = [CausalLM(W12DraftModel(engine), name=args.model + "-w12", topk=32)]
        if subspec is not None and any(m != "ar" for m in methods):
            from afterimage.speclab.subspec_live import SubstituteDraftModel, attach_substitutes
            K = subspec["resident_layers"]
            held = attach_substitutes(engine, subspec["sub_dir"], K, subspec["group"], "cuda")
            print("subspec live: decoder layers [0, %d) resident and shared, %d AWQ layers "
                  "(%.2f GB on the GPU); %.2f GB allocated in all"
                  % (K, engine.n_layers - K, held / 1e9, torch.cuda.memory_allocated() / 1e9))
            (pathlib.Path(args.out) / "subspec_plan.json").write_text(json.dumps(
                {"resident_layers": K, "n_layers": engine.n_layers, "substitute_bytes": held,
                 "allocated_bytes": torch.cuda.memory_allocated(), "plan": subspec["plan"]},
                indent=1), encoding="utf-8")
            drafts = [CausalLM(SubstituteDraftModel(engine), name=args.model + "-subspec-live",
                               topk=32)]
        if drafts and _graph_drafting():
            # every drafter, ours and the rivals alike, as a CUDA-graph replay of a lean
            # forward over its own weights (speclab/graph_draft.py)
            from afterimage.speclab.graph_draft import graph_drafter
            kind = "w12" if args.bitsplit else "subspec" if subspec is not None else "hf"
            # tree slots: 2,048 holds every k=512 pass seen so far (at most 2,018 nodes
            # fed); a larger tree restarts its cache mid-pass instead of growing it
            drafts = [graph_drafter(d, kind, context + 2048,
                                    engine=engine if kind != "hf" else None) for d in drafts]
            print("graph drafting: %s, cache %d slots, %.2f GB allocated"
                  % (kind, drafts[0].lean.capacity, torch.cuda.memory_allocated() / 1e9))
        if args.cost_profile:
            profile = CostProfile.load(args.cost_profile)
            profiles[profile.name] = profile
        if args.h19 and drafts:
            c = evaluation[0]
            dctx = drafts[0].prefill(c.prompt_ids, len(c.prompt_ids))
            ns = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
            prof = stream_from_h19(args.h19, ns, monotone([drafts[0].time_pass(dctx, n)
                                                           for n in ns]))
            profiles[prof.name] = prof
            del dctx
        target = LiveTarget.from_engine(engine, args.model)
        target.before_pass = _cold_before_pass(engine, args.cold)
        if args.warm_profile:
            from afterimage.speclab.live import warm_cost_profile
            if args.cold or not calib or len(drafts) != 1 or args.cost_profile or args.h19:
                raise ValueError("--warm-profile needs warm cache, fit prompts, one drafter and no supplied profile")
            prof = warm_cost_profile(target, drafts[0], calib)
            profiles[prof.name] = prof
            (pathlib.Path(args.out) / "warm-cost.json").write_text(json.dumps(prof.to_json()), encoding="utf-8")
        missing = [m for m in methods if "@" in m and m.split("@", 1)[1] not in profiles]
        if missing:
            print("skipped methods without a cost profile: %s" % ", ".join(missing))
            methods = [m for m in methods if m not in missing]
        if not methods:
            raise ValueError("no live methods have the required cost profiles")
        seeds = {c["case_id"]: c.get("seed", 0) for c in meta["corpus"]}
        eos: set = set()
        try:  # end-of-text tokens, so a run that follows the live text past a tie can end
            from transformers import AutoTokenizer, GenerationConfig
            tok = AutoTokenizer.from_pretrained(args.model)
            if isinstance(tok.eos_token_id, int):
                eos.add(tok.eos_token_id)
            ids = GenerationConfig.from_pretrained(args.model).eos_token_id
            eos.update(ids if isinstance(ids, list) else [ids] if ids is not None else [])
        except Exception as exc:
            if args.natural_eos:
                raise ValueError("cannot determine EOS IDs for natural-length decoding") from exc
            print("no end-of-text tokens (%s); runs end at the reference length" % exc)
        run_live(pathlib.Path(args.out), target, drafts, evaluation, methods, profiles,
                 temperature=float(meta.get("temperature") or 0.0), seeds=seeds,
                 calib_cases=calib if args.train else (),
                 trace_engine=engine if args.trace else None,
                 follow_ties=not args.no_follow, eos_ids=() if args.reference_length else tuple(eos),
                 max_tokens=args.max_tokens,
                 fixed_tokens=args.fixed_tokens, order_seed=args.order_seed, resume=args.resume,
                 natural_eos=args.natural_eos,
                 capture_trees=args.capture_trees,
                 audit_mismatches=args.audit_mismatches,
                 metadata={"vram_cap_gb": total_cap, "target_budget_gb": target_budget,
                           **({"planned_case_order": [c.case_id for c in evaluation]} if ordered else {}),
                           "fast_verify_mask": os.environ.get("AFTERIMAGE_FAST_VERIFY_MASK") != "0",
                           "reference_length": args.reference_length,
                           "natural_eos": args.natural_eos,
                           "context_reserve": context,
                           "fit_corpus_sha256": hashlib.sha256(pathlib.Path(args.fit_corpus).read_bytes()).hexdigest()
                           if args.fit_corpus else None,
                           "draft_allocated_bytes": draft_bytes, "cache": "cold" if args.cold else "warm",
                           "representation": engine.representation_summary(),
                           "target_store_sha256": target_store_sha,
                           "corpus_sha256": hashlib.sha256(
                               pathlib.Path(args.corpus).read_bytes()).hexdigest(),
                           "host_budget_gb": args.ram_budget_gb or 0.0})
    finally:
        engine.close()
    print((pathlib.Path(args.out) / "LIVE.md").read_text(encoding="utf-8"))
    return 0


def cmd_w12_convert(args) -> int:
    from afterimage.runtime.w12_store import convert_store

    manifest = convert_store(args.store, args.out)
    print("Verified %d split weights, %.5f%% escapes, %.3f GB total"
          % (manifest["w12_split_elements"],
             100 * manifest["w12_escapes"] / manifest["w12_split_elements"],
             manifest["total_comp_bytes"] / 1e9))
    return 0


def cmd_verify_pair(args) -> int:
    import gc
    import hashlib
    import torch
    from afterimage.runtime.config import EngineConfig
    from afterimage.runtime.streaming_engine import StreamingLosslessModel
    from afterimage.runtime.w12_store import W12_SCHEMA_VERSION
    from afterimage.speclab.guard import conditions, spill_flags, write_provenance
    from afterimage.speclab.live import LiveTarget
    from afterimage.speclab.live_comparison import (pin_refinement, read_requests, replay_verifier,
                                                    tier_comparison)

    if args.max_passes < 1 or args.repeats < 1 or args.total_vram_gb <= 0:
        raise ValueError("verify-pair requires positive pass and repeat counts and a positive budget")
    source = (pathlib.Path(args.standard_store) / "manifest.json").read_bytes()
    w12 = json.loads((pathlib.Path(args.w12_store) / "manifest.json").read_text())
    if (w12.get("schema_version") != W12_SCHEMA_VERSION
            or w12.get("w12_source_manifest_sha256") != hashlib.sha256(source).hexdigest()):
        raise ValueError("verify-pair needs a W12 store converted from the supplied standard store")
    requests = read_requests(pathlib.Path(args.requests), args.method)
    if args.w12_host_gb is not None and (args.w12_host_gb <= 0 or not args.cold
                                         or args.ram_budget_gb or args.repeats % 2):
        raise ValueError("tier comparison needs positive host GB, cold SSD and even repeats")
    if args.cold:
        _cold_before_pass(None, True)
    if not torch.cuda.is_available():
        raise RuntimeError("verify-pair needs CUDA")
    _check_live_gpu(args.total_vram_gb)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    write_provenance(out, models=[args.model], stores=[args.standard_store, args.w12_store],
                     extra={"verify_pair": vars(args) | {"fn": None}})
    arms = [("standard", args.standard_store), ("w12", args.w12_store)]
    if args.w12_host_gb is not None:
        arms.append(("pinned", args.w12_store))
    all_rows = []
    for repetition in range(args.repeats):
        repeat = {}
        order = arms if repetition % 2 == 0 else list(reversed(arms))
        for name, store in order:
            _check_live_gpu(args.total_vram_gb)
            frozen = ({"representation_policy": "multi_state",
                       "representation_plan_state": args.placement_plan}
                      if name == "standard" and args.placement_plan else {})
            with StreamingLosslessModel(args.model, store, config=EngineConfig(
                    vram_budget_gb=args.total_vram_gb, vram_cap_gb=args.total_vram_gb,
                    ram_budget_gb=args.w12_host_gb if name == "pinned" else args.ram_budget_gb,
                    vram_safety_margin_gb=args.workspace_gb, max_context=args.min_context or None,
                    **frozen)) as engine:
                pinned = pin_refinement(engine) if name == "pinned" else 0
                target = LiveTarget.from_engine(engine, args.model)
                target.before_pass = _cold_before_pass(engine, args.cold)

                def after():
                    snap = conditions()
                    return {"gpu": snap, "flags": spill_flags(snap)}

                target.after_pass = after
                repeat[name] = {"passes": replay_verifier(target, requests, args.max_passes),
                                "pinned_bytes": pinned,
                                "gpu_low": sorted(engine._w12_gpu_low) if name != "standard" else [],
                                "placement": engine.representation_summary()}
            del target, engine
            gc.collect()
            torch.cuda.empty_cache()
        all_rows.append(repeat)
    pairs = [(a, b) for repeat in all_rows for case in requests for a, b in zip(
        repeat["standard"]["passes"][case], repeat["w12"]["passes"][case], strict=True)]
    result = {"repeats": all_rows, "paired_passes": len(pairs),
              "logit_mismatches": sum(a["logit_sha256"] != b["logit_sha256"] for a, b in pairs),
              "flagged_pairs": sum(bool(a["flags"] or b["flags"]) for a, b in pairs)}
    if args.w12_host_gb is not None:
        result["storage"] = tier_comparison(all_rows)
    (out / "verifier_pair.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("%d verifier pairs, %d logit mismatches, %d flagged pairs"
          % (result["paired_passes"], result["logit_mismatches"], result["flagged_pairs"]))
    return int(bool(result["logit_mismatches"] or result.get("storage", {}).get("logit_mismatches")))


def _matched_live_summaries(paths: list[pathlib.Path]) -> list[dict]:
    summaries = [json.loads((path / "live_summary.json").read_text(encoding="utf-8"))
                 for path in paths]
    if any(x.get("schema_version") != 2 or not x.get("metadata", {}).get("target_store_sha256")
           for x in summaries):
        raise ValueError("paired analysis needs the live request timing and store provenance metadata")
    fields = ("vram_cap_gb", "host_budget_gb", "cache", "corpus_sha256", "target_store_sha256")
    keys = {(s["target"], s["temperature"], *(s["metadata"].get(field) for field in fields))
            for s in summaries}
    if len(keys) != 1:
        raise ValueError("paired runs must match target, store source, temperature, budgets, cache and corpus")
    if not summaries[0]["metadata"].get("vram_cap_gb"):
        raise ValueError("paired runs require the same shared VRAM cap")
    return summaries


def cmd_select_live(args) -> int:
    from afterimage.speclab.live_comparison import rank_calibration, read_requests

    paths = [pathlib.Path(path) for path in args.run]
    summaries = _matched_live_summaries(paths)
    ranking = rank_calibration({(str(path), method): read_requests(path / "live_requests.jsonl", method)
                                for path, summary in zip(paths, summaries, strict=True)
                                for method in summary["methods"] if method != "ar"})
    with pathlib.Path(args.out).open("x", encoding="utf-8") as selection:
        json.dump({"selected": ranking[0], "ranking": ranking,
                   "calibration": summaries[0]["metadata"]}, selection, indent=2)
    print("Selected %s from %s (%.4f s/token)"
          % (ranking[0]["method"], ranking[0]["run"], ranking[0]["s_per_token"]))
    return 0


def cmd_compare_live(args) -> int:
    from afterimage.speclab.live_comparison import compare_requests, read_requests

    control = pathlib.Path(args.control)
    candidate = pathlib.Path(args.candidate)
    _matched_live_summaries([control, candidate])
    result = compare_requests(read_requests(control / "live_requests.jsonl", args.control_method),
                              read_requests(candidate / "live_requests.jsonl", args.candidate_method),
                              seed=args.seed)
    payload = json.dumps(result, indent=2)
    if args.out:
        with pathlib.Path(args.out).open("x", encoding="utf-8") as report:
            report.write(payload + "\n")
    print(payload)
    return 0


def cmd_status(args) -> int:
    """Progress per item with percentages, ETA, conditions (from logs only; never opens
    the live status file). Also rewrites PROGRESS.md next to each campaign log."""
    from afterimage.speclab import progress
    base = pathlib.Path(args.dir)
    logs = sorted(base.glob("**/campaign.log"))
    if not logs:
        print("no campaign.log under %s" % base)
        return 1
    for log in logs:
        text, _ = progress.report(log.parent)
        progress.write(log.parent)
        print(text)
    return 0


def cmd_watch(args) -> int:
    """Rewrite PROGRESS.md every --every seconds until the run finishes."""
    import time
    from afterimage.speclab import progress
    base = pathlib.Path(args.dir)
    while True:
        for log in sorted(base.glob("**/campaign.log")) or [base / "campaign.log"]:
            if log.exists():
                progress.write(log.parent)
        if args.until:
            done = (base / args.until).exists()
        else:
            done = (base / "chain.done").exists() or (
                not (base / "chain.log").exists() and any(
                    "campaign finished" in x for x in progress._read(base / "campaign.log")))
        if done:
            print("finished; final progress in %s" % (base / "PROGRESS.md"))
            return 0
        time.sleep(args.every)


def cmd_pause(args) -> int:
    """Pause at the next safe point (between H19 points, prompts, cells, live passes)."""
    from afterimage.speclab.guard import pause_file
    p = pause_file(args.dir)
    p.write_text(args.reason or "paused by the user at %s" % datetime.datetime.now()
                 .isoformat(timespec="seconds"), encoding="utf-8")
    print("pause requested: %s\n  the run stops at its next safe point (a running H19 point "
          "or prompt finishes first); resume: speclab.py resume %s" % (p, args.dir))
    return 0


def cmd_resume(args) -> int:
    from afterimage.speclab.guard import pause_file
    p = pause_file(args.dir)
    if p.exists():
        p.unlink()
        print("resumed: %s removed; the run continues within ~10 s (after a cooldown)" % p)
    else:
        print("not paused (%s does not exist)" % p)
    return 0


def cmd_wait_gpu(args) -> int:
    """Block until the GPU has been free and idle (use in a queue, before the next step)."""
    from afterimage.speclab.guard import wait_for_idle_gpu
    wait_for_idle_gpu(args.need_gb, args.idle_minutes, log=print,
                      pause_roots=[args.dir] if args.dir else ())
    return 0


def cmd_provenance(args) -> int:
    from afterimage.speclab.guard import write_provenance
    path = write_provenance(args.dir, models=args.model or [], stores=args.store or [])
    print("wrote %s" % path)
    return 0


def cmd_consolidate(args) -> int:
    from afterimage.speclab.campaign import consolidate
    consolidate(pathlib.Path(args.dir))
    return 0


def cmd_hardware(args) -> int:
    from afterimage.speclab.campaign import probe_hardware
    print(json.dumps(probe_hardware(), indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    from afterimage.speclab import feedback_screen, m27, m27_llama
    p = sub.add_parser("m27", help="CPU staging for the M27 study, or explicitly start GPU measurements")
    p.add_argument("--campaign", type=pathlib.Path, default=CAMPAIGN)
    p.add_argument("--execute", action="store_true", help="run the GPU stages after CPU validation")
    p.add_argument("--m30", action="store_true", help="separate optional M30 study after M27 confirmation")
    p.set_defaults(fn=m27.run)
    p = sub.add_parser("m27-llama", help="M27 on Llama 3.1 8B: CPU staging, or explicitly start GPU measurements")
    p.add_argument("--campaign", type=pathlib.Path, default=CAMPAIGN)
    p.add_argument("--execute", action="store_true", help="run the GPU stages after CPU validation")
    p.set_defaults(fn=m27_llama.run)
    p = sub.add_parser("m05-screen", help="prepare the matched M05 screen on CPU, or start it explicitly")
    p.add_argument("--confirm", action="store_true",
                   help="run the reserved 120-prompt Qwen greedy test for the candidate selected by the screen")
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/speclab/m05-screen"))
    p.add_argument("--store", type=pathlib.Path,
                   default=STORE_14B)
    p.add_argument("--execute", action="store_true", help="collect references and time the live arms")
    p.set_defaults(fn=feedback_screen.run)

    def common(p):
        p.add_argument("--device", default="auto")
        p.add_argument("--dtype", default="auto")

    p = sub.add_parser("smoke", help="tiny random models on CPU, no downloads")
    p.add_argument("--out", default="results/speclab/smoke")
    p.add_argument("--cases", type=int, default=6)
    p.add_argument("--max-new", type=int, default=40)
    p.add_argument("--noise", type=float, default=0.35)
    p.set_defaults(fn=cmd_smoke)

    p = sub.add_parser("corpus", help="record the target's greedy text")
    p.add_argument("--reference-gpu-gib", type=int, help="bound reference weights and offload overflow to CPU")
    common(p)
    p.add_argument("--target", required=True)
    p.add_argument("--prompts", default="specbench")
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=1,
                   help="greedy references for this many prompts per decoding step")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_corpus)

    p = sub.add_parser("run", help="replay methods against a corpus (and emulate)")
    common(p)
    p.add_argument("--corpus", required=True)
    p.add_argument("--draft", required=True, action="append",
                   help="repeat for several drafters; the first is the primary")
    p.add_argument("--ngram", action="store_true", help="add the model-free n-gram source")
    p.add_argument("--target", help="resident target for emulation and cost measurement")
    p.add_argument("--topk", type=int, default=32)
    p.add_argument("--calib-frac", type=float, default=0.34)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--measure-cost", action="store_true")
    p.add_argument("--profiles", default="stream-3080-qwen14b")
    p.add_argument("--profile-json", action="append")
    p.add_argument("--no-regime", dest="regime", action="store_false")
    p.add_argument("--methods", default="default", help="'default' or ';'-separated specs")
    p.add_argument("--emulate-methods", default=";".join(EMULATE_DEFAULT))
    p.add_argument("--emulate-cases", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("quickstart", help="corpus + run on small Qwen3 models")
    common(p)
    p.add_argument("--target", default="Qwen/Qwen3-1.7B")
    p.add_argument("--draft", default="Qwen/Qwen3-0.6B")
    p.add_argument("--prompts", default="specbench:4")
    p.add_argument("--max-new", type=int, default=96)
    p.add_argument("--emulate-cases", type=int, default=4)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_quickstart)

    p = sub.add_parser("campaign", help="run a whole plan: hardware probe, all cells, report")
    p.add_argument("--plan", default="two-stage",
                   help="two-stage (screen then confirm, default) | screen | confirm | "
                        "quick | smoke | paper | path to a plan JSON")
    p.add_argument("--from", dest="source", help="screen campaign dir (for --plan confirm)")
    p.add_argument("--h19", help="H19 result JSON: measured streamed cost profile")
    p.add_argument("--keep-from", help="quick-check dir: run only the methods it kept")
    p.add_argument("--top", type=int, help="how many screened methods to confirm (8)")
    p.add_argument("--out")
    p.add_argument("--detach", action="store_true", help="keep running after the terminal closes")
    p.add_argument("--dry-run", action="store_true", help="probe and print the plan only")
    p.add_argument("--allow-offload", action="store_true",
                   help="record corpora of targets larger than free GPU memory with CPU offload")
    p.add_argument("--wait-gpu", type=float, default=0.0,
                   help="minutes to wait for free GPU memory before skipping a cell")
    p.add_argument("--only", help="run a single cell id from the plan")
    p.add_argument("--prompts", help="override the plan's prompts, e.g. specbench:20")
    p.add_argument("--temperatures", help="override, e.g. 0 or 0,1")
    p.add_argument("--max-new", type=int, help="override new tokens per prompt")
    p.set_defaults(fn=cmd_campaign)

    p = sub.add_parser("poc", help="Phase 0 quick check: H19 + every method + verdicts")
    p.add_argument("--out")
    p.add_argument("--detach", action="store_true")
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--store", default=str(STORE_14B))
    p.add_argument("--vram-budget-gb", type=float, default=8.0,
                   help="streamed regime to measure (8 GB = the laptop-class budget)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--wait-gpu-gb", type=float, default=0.0,
                   help="start only when this much GPU memory has been free for "
                        "--idle-minutes in a row (e.g. 28: wait for other work to end)")
    p.add_argument("--idle-minutes", type=int, default=10)
    p.add_argument("--extra-budgets", default="12",
                   help="H19 also at these VRAM budgets (GB, comma-separated; '' = none): "
                        "decides the co-design's pass-time model")
    p.set_defaults(fn=cmd_poc)

    p = sub.add_parser("decisive", help="stage R of the decisive test (bit-split vs published)")
    p.add_argument("dirs", nargs="+", help="run folders with decisive cells (and q14b-long)")
    p.add_argument("--h19", nargs="+", required=True, help="H19 sweeps at several budgets")
    p.add_argument("--manifest", default=str(STORE_14B / "manifest.json"))
    p.add_argument("--awq", default="Qwen/Qwen3-14B-AWQ", help="AWQ checkpoint (its bytes)")
    p.add_argument("--budgets", default="12,16,20,24")
    p.add_argument("--max-new", type=int, default=512, help="only cells with this answer length")
    p.add_argument("--escape-rate", type=float, help="measured W12 escape rate (default 1e-4)")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_decisive)

    p = sub.add_parser("decisive-final", help="stage L verdict: live calibration + pairing")
    p.add_argument("dirs", nargs="+", help="run folders with decisive cells (and q14b-long)")
    p.add_argument("--h19", nargs="+", required=True)
    p.add_argument("--manifest", default=str(STORE_14B / "manifest.json"))
    p.add_argument("--awq", default="Qwen/Qwen3-14B-AWQ")
    p.add_argument("--budgets", default="12,16,20,24")
    p.add_argument("--max-new", type=int, default=512)
    p.add_argument("--escape-rate", type=float)
    p.add_argument("--ours", required=True, help="live run of the W12 bit-split engine")
    p.add_argument("--contender", action="append", default=[],
                   help="NAME=SPEC=LIVE_DIR (spec as in compact:..., or a checkpoint)")
    p.add_argument("--live-vram-gb", type=float, default=20.0)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_decisive_final)

    p = sub.add_parser("codesign", help="M26: drafter x tree size x placement, one budget")
    p.add_argument("dir", help="quick-check directory (its cells and h19*.json)")
    p.add_argument("--h19", action="append", help="H19 sweeps (default: DIR/h19*.json)")
    p.add_argument("--manifest", default=str(STORE_14B / "manifest.json"))
    p.add_argument("--budgets", default="6,8,12,16,20", help="VRAM budgets to plan for (GB)")
    p.add_argument("--proxy-bf16-gb", type=float,
                   help="BF16 size of the high-bits proxy model (default: from its name)")
    p.add_argument("--traces-single", nargs="*", default=[],
                   help="live traces of one-token passes (speclab.py live --trace, method ar)")
    p.add_argument("--traces-tree", nargs="*", default=[],
                   help="live traces of tree passes: re-solve H6.5 for them")
    p.add_argument("--h2d", help="pinned host-to-device bandwidth JSON (for H6.5)")
    p.add_argument("--vram-budget-gb", type=float, default=8.0)
    p.add_argument("--ram-budget-gb", type=float, default=24.0)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_codesign)

    p = sub.add_parser("live", help="mode L: live tree verification on the streamed target")
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--store", default=str(STORE_14B))
    p.add_argument("--corpus", required=True, help="the target's reference text (corpus JSON)")
    p.add_argument("--draft", action="append", default=[], help="separate draft checkpoint")
    p.add_argument("--bitsplit", action="store_true", help="draft from a converted W12 store")
    p.add_argument("--methods", default="ar;specexec:k=64,b=8;cost-aware:b=16@stream-measured")
    p.add_argument("--cases", type=int, default=2, help="evaluation prompts to run live")
    p.add_argument("--calib-frac", type=float, default=0.25)
    p.add_argument("--train", action="store_true", help="fit learned methods on calibration "
                                                        "prompts first (replay)")
    p.add_argument("--fit-corpus", help="fit on this disjoint target corpus and score the entire input corpus")
    p.add_argument("--vram-budget-gb", type=float, help="target placement budget (default 8 GB)")
    p.add_argument("--total-vram-gb", type=float, help="shared allocator cap for draft and target")
    p.add_argument("--ram-budget-gb", type=float, help="target host-resident weight budget")
    p.add_argument("--workspace-gb", type=float, default=0.0, help="extra transient GPU reserve")
    p.add_argument("--subspec", help="SubSpec live: AWQ checkpoint whose layers substitute the "
                   "streamed decoder layers as wholes (standard store, total cap)")
    p.add_argument("--subspec-layers", type=int,
                   help="SubSpec: resident (shared) decoder layers; default the most that fit")
    p.add_argument("--resume", action="store_true",
                   help="keep the finished requests in --out and run only the missing ones")
    p.add_argument("--tree-workspace-nodes", type=int, default=1024,
                   help="candidate capacity used for the KV memory estimate")
    p.add_argument("--placement-plan", help="frozen H6.5 multi-state plan for a standard store")
    p.add_argument("--cost-profile", help="measured cost profile for the current configuration")
    p.add_argument("--warm-profile", action="store_true", help="measure and save the warm cost curve on fit prompts")
    p.add_argument("--max-tokens", type=int, help="limit generated tokens per prompt")
    p.add_argument("--fixed-tokens", action="store_true", help="measure equal output lengths past EOS")
    p.add_argument("--natural-eos", action="store_true",
                   help="save output IDs, stop at the model's EOS or --max-tokens independently of reference length")
    p.add_argument("--min-context", type=int, default=0,
                   help="reserve at least this context across balanced prompt blocks, including tree slots")
    p.add_argument("--reference-length", action="store_true",
                   help="time each method for that prompt's recorded length, capped by --max-tokens")
    p.add_argument("--audit-mismatches", action="store_true",
                   help="after timing, check each first greedy mismatch with a plain pass at the identical prefix")
    p.add_argument("--order-seed", type=int, help="seed the counterbalanced method order")
    p.add_argument("--preserve-corpus-order", action="store_true",
                   help="use every case in file order, including warm-ups (requires --calib-frac 0)")
    p.add_argument("--capture-trees", action="store_true", help="save inputs for paired verifier passes")
    p.add_argument("--h19", help="H19 sweep: measured profile for @stream-measured methods "
                                 "and the model-vs-measured check")
    p.add_argument("--trace", action="store_true",
                   help="save the engine's event trace per (method, prompt) for H6.5")
    p.add_argument("--cold", action="store_true",
                   help="drop the page cache before every pass (root), as H19 measured")
    p.add_argument("--no-follow", action="store_true",
                   help="stop a prompt at its first numerical tie instead of following the "
                        "target's own live text from there")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_live)

    p = sub.add_parser("w12-convert", help="convert an exact Qwen3 store on CPU and verify BF16 bits")
    p.add_argument("--store", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_w12_convert)

    p = sub.add_parser("verify-pair", help="verify identical captured prefixes and trees in both stores")
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--standard-store", required=True)
    p.add_argument("--w12-store", required=True)
    p.add_argument("--w12-host-gb", type=float,
                   help="also verify with the same nonresident W12 planes pinned in host memory")
    p.add_argument("--min-context", type=int, default=0, help="match the live run context reserve")
    p.add_argument("--requests", required=True, help="live_requests.jsonl produced with --capture-trees")
    p.add_argument("--method", required=True, help="select one method's trees from the capture")
    p.add_argument("--total-vram-gb", type=float, default=20.0)
    p.add_argument("--ram-budget-gb", type=float)
    p.add_argument("--workspace-gb", type=float, default=0.0)
    p.add_argument("--placement-plan", help="frozen H6.5 multi-state plan for the standard store")
    p.add_argument("--max-passes", type=int, default=2, help="maximum captured passes per request")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--cold", action="store_true")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_verify_pair)

    p = sub.add_parser("select-live", help="freeze the fastest live calibration method on common prompts")
    p.add_argument("--run", required=True, action="append", help="live calibration output directory")
    p.add_argument("--out", required=True, help="write the frozen selection and calibration ranking")
    p.set_defaults(fn=cmd_select_live)

    p = sub.add_parser("compare-live", help="analyse saved requests on CPU with paired timing and reference coverage")
    p.add_argument("--control", required=True, help="standard live output directory")
    p.add_argument("--candidate", required=True, help="W12 live output directory")
    p.add_argument("--control-method", required=True)
    p.add_argument("--candidate-method", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="optional JSON report path")
    p.set_defaults(fn=cmd_compare_live)

    p = sub.add_parser("status", help="progress per item (%%, bars, ETA, conditions)")
    p.add_argument("dir")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("watch", help="rewrite DIR/PROGRESS.md periodically until done")
    p.add_argument("dir")
    p.add_argument("--every", type=float, default=300.0, help="seconds between updates")
    p.add_argument("--until", help="stop when this marker file appears in DIR")
    p.set_defaults(fn=cmd_watch)

    p = sub.add_parser("pause", help="pause a run at its next safe point")
    p.add_argument("dir")
    p.add_argument("--reason")
    p.set_defaults(fn=cmd_pause)

    p = sub.add_parser("resume", help="resume a paused run")
    p.add_argument("dir")
    p.set_defaults(fn=cmd_resume)

    p = sub.add_parser("wait-gpu", help="block until the GPU is free and idle")
    p.add_argument("--need-gb", type=float, default=28.0)
    p.add_argument("--idle-minutes", type=int, default=5)
    p.add_argument("--dir", help="a run folder whose PAUSE file is honoured while waiting")
    p.set_defaults(fn=cmd_wait_gpu)

    p = sub.add_parser("provenance", help="record versions, hardware, git, model revisions")
    p.add_argument("dir")
    p.add_argument("--model", action="append")
    p.add_argument("--store", action="append")
    p.set_defaults(fn=cmd_provenance)

    p = sub.add_parser("consolidate", help="merge a campaign's cells into CSVs + REPORT.md")
    p.add_argument("dir")
    p.set_defaults(fn=cmd_consolidate)

    p = sub.add_parser("hardware", help="print what this machine offers")
    p.set_defaults(fn=cmd_hardware)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""M27 on a second model family: Llama 3.1 8B Instruct at the 13 GB limit of Qwen3-8B.

The same protocol as Qwen3-8B (m27.py), with the same prompts and checks:

* pilot: the same 12 Spec-Bench prompts, each draft once (split weights, layer
  substitution, the AWQ copy as a draft, Llama 3.2 1B as a separate draft);
* plain decoding against the split weights' tree on the longer pilot prompt of each task,
  64 tokens;
* confirmation: the same 48 frozen prompts in eight six-prompt blocks with alternating
  order, the split weights against the pilot's fastest other method, then the token audit
  against a fresh reference.

CPU staging by default. ``--execute`` starts GPU work and is reached only through the
guarded launcher (scripts/speclab-m27-llama.ps1).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from . import corpus
from .feedback_screen import digest, freeze
from .live_comparison import compare_requests, rank_calibration, read_requests
from .m27 import (LIMIT, PROMPT_HASH, PROMPTS, TREE, check_files, load, require, save,
                  snapshot, summarize, validate_prompts)

ROOT = Path("results/speclab")
OUT = ROOT / "m27-llama8b"
TARGET = "meta-llama/Llama-3.1-8B-Instruct"
AWQ = "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"
SMALL = "meta-llama/Llama-3.2-1B-Instruct"
STORE = "meta-llama-llama-3.1-8b-instruct"
CAP = 13
PILOT_SPEC = "specbench:10-12"
QWEN_PILOT = ROOT / "gen8b-20261209/heldout/cells/heldout/T0/corpus.json"
METHOD = {"split": TREE, "layer": TREE, "awq": "specexec:k=1024,b=128",
          "small": "cost-aware:b=16@stream-measured", "plain": "ar"}
GRAPH = {"split": True, "layer": True, "awq": False, "small": True, "plain": False}


def snapshot_of(name):
    """The cached snapshot folder: m27.snapshot for a sharded checkpoint (it checks the shard
    index), the folder of the single model.safetensors otherwise (Llama 3.2 1B)."""
    from huggingface_hub import try_to_load_from_cache

    if isinstance(try_to_load_from_cache(name, "model.safetensors.index.json"), str):
        return snapshot(name)
    path = try_to_load_from_cache(name, "model.safetensors")
    require(isinstance(path, str), f"missing local weights for {name}")
    return Path(path).parent


def rows_for(tokenizer, prompts):
    return [{"id": p.case_id, "task": p.task, "tokens": corpus.render(tokenizer, p)} for p in prompts]


def layer_count(store, awq_dir, workspace_gb=1.5):
    """Layer substitution keeps one layer more than the placement planner fits under the
    limit (as for Qwen3: 18 + 1 = 19 of 36), and one fewer only if the GPU runs out of memory."""
    from .subspec_live import awq_layer_bytes, choose_layers

    awq, _ = awq_layer_bytes(awq_dir)
    manifest = load(store / "manifest.json")["tensors"]
    per_layer = {}
    for key, meta in manifest.items():
        parts = key.split(".")
        if len(parts) > 3 and parts[:2] == ["model", "layers"]:
            per_layer[parts[2]] = per_layer.get(parts[2], 0) + int(meta["orig_bytes"])
    headroom = 2 * max(per_layer.values()) / 1e9 + workspace_gb + 0.5
    fit, info = choose_layers(CAP, manifest, awq, headroom)
    return {"planner": fit, "start": fit + 1, "minimum": fit - 1, "n_layers": info["n_layers"]}


def prepare(campaign):
    """Validate the cached models, the stores and their lineage, the CPU checkpoint audit and
    the tokenized inputs. Nothing here touches the GPU."""
    from transformers import AutoTokenizer

    require(digest(PROMPTS) == PROMPT_HASH, "frozen prompt list changed")
    confirm = corpus.load_prompts("jsonl:" + str(PROMPTS))
    pilot = corpus.load_prompts(PILOT_SPEC)
    qwen_ids = [c["case_id"] for c in load(QWEN_PILOT)["corpus"]]
    require(sorted(p.case_id for p in pilot) == sorted(qwen_ids),
            "the pilot prompts differ from those of Qwen3-8B")
    require(not {p.case_id for p in pilot} & {p.case_id for p in confirm}, "pilot and confirmation overlap")
    validate_prompts(confirm, {p.case_id for p in pilot})
    snap, awq, small = snapshot_of(TARGET), snapshot_of(AWQ), snapshot_of(SMALL)
    tokenizer = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    eos = load(snap / "generation_config.json")["eos_token_id"]
    eos = sorted(set([tokenizer.eos_token_id] + (eos if isinstance(eos, list) else [eos])))
    small_tok = AutoTokenizer.from_pretrained(small, local_files_only=True)
    require(small_tok.get_vocab() == tokenizer.get_vocab(), "the 1B draft has another vocabulary")
    store = Path(campaign) / STORE
    standard, split = (check_files(store / folder) for folder in ("store", "w12"))
    require(standard["model_id"] == split["model_id"] == TARGET, "wrong store")
    require(digest(store / "store/manifest.json") == split["w12_source_manifest_sha256"],
            "split model was built from another target")
    audit = load(OUT / "checkpoint.json")
    require(audit["revision"] == snap.name and audit["mismatches"] == 0 and audit["split_values"] > 0
            and audit["w12_sha256"] == digest(store / "w12/manifest.json"),
            "run the CPU checkpoint audit again before timing")
    rows = rows_for(tokenizer, confirm)
    pilot_rows = rows_for(tokenizer, pilot)
    # Llama 3.2's chat template writes today's date into the system header; 3.1's uses a fixed
    # date. Inputs that change from day to day would break the frozen inputs and references.
    text = tokenizer.decode(rows[0]["tokens"])
    require(time.strftime("%d %b %Y") not in text and time.strftime("%Y-%m-%d") not in text,
            "the chat template inserts today's date")
    require(len({tuple(r["tokens"]) for r in rows + pilot_rows}) == 60, "duplicate tokenized prompts")
    context = max(len(r["tokens"]) for r in rows + pilot_rows) + LIMIT + 1024
    OUT.mkdir(parents=True, exist_ok=True)
    jsonl = "".join(json.dumps({"id": p.case_id, "task": p.task, "prompt": p.text}) + "\n" for p in pilot)
    require(all(p.system is None for p in pilot + confirm), "a prompt has a system message")
    freeze(OUT / "pilot-prompts.jsonl", jsonl)
    freeze(OUT / "inputs.json", json.dumps(rows, indent=1) + "\n")
    freeze(OUT / "pilot-inputs.json", json.dumps(pilot_rows, indent=1) + "\n")
    layers = layer_count(store / "store", awq)
    m = {"version": 1, "target": TARGET, "revision": snap.name, "awq": AWQ, "awq_revision": awq.name,
         "small": SMALL, "small_revision": small.name, "cap_gb": CAP, "methods": METHOD,
         "max_tokens": LIMIT, "prompts": PROMPT_HASH, "pilot_spec": PILOT_SPEC, "eos": eos,
         "context": context, "store": str(store), "layers": layers,
         "source_sha256": split["w12_source_manifest_sha256"],
         "w12_sha256": digest(store / "w12/manifest.json"),
         "tokenized_sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest()}
    freeze(OUT / "protocol.json", json.dumps(m, indent=2) + "\n")
    print(f"Llama 3.1 8B: stores, audit, tokenizer and 60 prompt inputs checked. Context {context}, "
          f"layer substitution K = {layers['start']} of {layers['n_layers']} (planner {layers['planner']}).")
    return m


def gpu(command, graph=True, shell=False, log=None):
    """Only reached through the explicit execute path. Never alter a guard marker. The
    output goes to the session log and, with ``log``, to that file as well."""
    from .guard import wait_for_idle_gpu
    guard_paths = [OUT, Path(".gpu_guard")]
    if os.environ.get("GPU_GUARD_DIR"):
        guard_paths.append(Path(os.environ["GPU_GUARD_DIR"]))
    for path in guard_paths:
        for marker in ("STOP", "PAUSE"):
            require(not (path / marker).exists(), f"{path / marker} is set")
    wait_for_idle_gpu(28, idle_minutes=1, pause_roots=guard_paths)
    cmd = [str(x) for x in command]
    if not shell:
        cmd.insert(0, sys.executable)
    print("Starting", subprocess.list2cmdline(cmd), flush=True)
    env = dict(os.environ, AFTERIMAGE_GRAPH_DRAFT=str(int(graph)), AFTERIMAGE_DIRECT_IO="1",
               AFTERIMAGE_DRAFT_KERNELS="1")
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as proc, \
            (open(log, "a", encoding="utf-8") if log else open(os.devnull, "w")) as copy:
        for line in proc.stdout:
            sys.stdout.write(line)
            copy.write(line)
        sys.stdout.flush()
    return proc.returncode


def options(cfg, arm, k=None):
    base = Path(cfg["store"])
    if arm == "split":
        return ["--store", base / "w12", "--bitsplit"]
    args = ["--store", base / "store"]
    if arm == "layer":
        return args + ["--subspec", AWQ, "--subspec-layers", k]
    if arm == "awq":
        return args + ["--draft", "compact:" + AWQ + ",kind=awq"]
    if arm == "small":
        return args + ["--draft", SMALL, "--h19", OUT / "h19-12gb.json"]
    if arm == "plain":
        return args
    raise ValueError("unknown arm")


def live_args(cfg, arm, reference, dest, methods, count, limit, k=None, extra=()):
    return ["scripts/speclab.py", "live", "--corpus", reference, "--model", TARGET,
            "--methods", ";".join(methods), "--cases", count, "--calib-frac", 0,
            "--natural-eos", "--max-tokens", limit, "--min-context", cfg["context"],
            "--cold", "--workspace-gb", 1.5, "--total-vram-gb", CAP,
            "--order-seed", 29, "--resume", "--out", dest, *options(cfg, arm, k), *extra]


def validated_rows(folder, method, corpus_path, cfg):
    s = load(folder / "live_summary.json")
    md = s["metadata"]
    require(s["target"] == TARGET and s["temperature"] == 0 and md["natural_eos"]
            and md["target_store_sha256"] == cfg["source_sha256"]
            and md["context_reserve"] == cfg["context"] and md["corpus_sha256"] == digest(corpus_path)
            and md["vram_cap_gb"] == CAP and md["cache"] == "cold",
            "live provenance or placement changed")
    rows = read_requests(folder / "live_requests.jsonl", method)
    expected = {c["case_id"]: c for c in load(corpus_path)["corpus"]}
    require(rows.keys() == expected.keys(), f"missing or extra requests in {folder}")
    for key, r in rows.items():
        require(r["complete"] and not r["other_mismatches"] and not r["flags"],
                f"failed or flagged request in {folder}: {key}")
        ids = r["generated_token_ids"]
        require(ids and r["committed_tokens"] == len(ids)
                and (len(ids) == r["requested_tokens"] or ids[-1] in cfg["eos"])
                and len(ids) <= r["requested_tokens"] and not set(ids[:-1]).intersection(cfg["eos"]),
                "live output incomplete or wrong EOS policy")
        require(r["reference_sequence_match"] == (ids == expected[key]["generated_token_ids"][:r["requested_tokens"]]),
                "reference disagreement count is incorrect")
        require((r["peak_allocated_bytes"] or 0) > 0 and r["peak_allocated_bytes"] <= CAP * 1e9,
                "allocated memory exceeds the declared budget")
        require(math.isfinite(r["request_seconds"]) and r["request_seconds"] > 0, "invalid request time")
    return rows


def run_arm(cfg, arm, reference, dest, methods, limit, state, extra=()):
    """One live arm, resumable. As for Qwen3 (kernels-20261209/final_chain.sh): an arm that
    runs out of memory with graph drafting reruns in a fresh folder without CUDA graphs, and
    layer substitution then falls back one layer at a time to the planner's fit minus one.
    A failed folder is kept beside the new one."""
    count = len(load(reference)["corpus"])
    state.setdefault("graph", {})
    state.setdefault("k", cfg["layers"]["start"])
    for attempt in range(8):
        if (dest / "live_summary.json").exists():
            break
        graph, k = state["graph"].get(arm, GRAPH[arm]), state["k"]
        args = live_args(cfg, arm, reference, dest, methods, count, limit,
                         k if arm == "layer" else None, extra)
        dest.mkdir(parents=True, exist_ok=True)
        freeze(dest / "command.json", json.dumps(list(map(str, args))) + "\n")
        log = dest / "live.log"
        start = log.stat().st_size if log.exists() else 0
        rc = gpu(args, graph, log=log)
        if rc == 0 and (dest / "live_summary.json").exists():
            break
        if "OutOfMemoryError" not in log.read_text(encoding="utf-8", errors="replace")[start:]:
            raise RuntimeError(f"live {arm} failed (exit {rc}), see {log}")
        if graph:
            state["graph"][arm] = False
        elif arm == "layer" and k > cfg["layers"]["minimum"]:
            state["k"] = k - 1
        else:
            raise RuntimeError(f"live {arm} out of memory without graphs at K = {k}")
        dest.rename(dest.with_name(f"{dest.name}.oom-{attempt + 1}"))
        save(OUT / "arm-state.json", state)
    else:
        raise RuntimeError(f"live {arm} did not finish")
    save(OUT / "arm-state.json", state)
    return dest, {m: validated_rows(dest, m, reference, cfg) for m in methods}


def reference(prompts_jsonl, out):
    if not out.exists():
        tmp = out.with_name("generating-" + out.name)
        rc = gpu(["scripts/speclab.py", "corpus", "--target", TARGET, "--device", "cuda",
                  "--reference-gpu-gib", 18, "--batch", 6, "--dtype", "bfloat16",
                  "--max-new", LIMIT, "--prompts", "jsonl:" + str(prompts_jsonl), "--out", tmp])
        require(rc == 0 and tmp.exists(), "reference generation failed")
        tmp.replace(out)
    return load(out)


def check_reference(meta, inputs, eos):
    require(meta["target_model"] == TARGET and meta["temperature"] == 0, "wrong reference model")
    rows = meta["corpus"]
    require([c["case_id"] for c in rows] == [p["id"] for p in inputs], "wrong prompt order")
    for row, expected in zip(rows, inputs, strict=True):
        tokens = row["generated_token_ids"][:LIMIT]
        require(row["prompt_token_ids"] == expected["tokens"] and row["task"] == expected["task"],
                "mismatched prompt tokens or task")
        require(tokens and (len(tokens) == LIMIT or tokens[-1] in eos)
                and not set(tokens[:-1]).intersection(eos), "truncated or invalid reference")


def audit(ref, folder):
    path = folder / "agreement.json"
    if not path.exists():
        rc = gpu(["-m", "afterimage.speclab.output_audit", "--corpus", ref, "--reference-gpu-gib", 18,
                  "--run", folder, "--device", "cuda", "--mode", "teacher", "--output", path])
        require(rc == 0, "output audit failed")
    result = load(path)
    require(result["corpus_sha256"] == digest(ref)
            and result["requests_sha256"] == digest(folder / "live_requests.jsonl"), "stale offline audit")
    return result


def h19(cfg):
    path = OUT / "h19-12gb.json"
    if not path.exists():
        rc = gpu(["scripts/run_h19_candidate_sweep.py", "--model", TARGET,
                  "--store", Path(cfg["store"]) / "store", "--vram-budget-gb", 12, "--repeats", 1,
                  "--allow-dirty-tree", "--out", path], graph=False)
        require(rc == 0 and path.exists(), "pass-time sweep failed")


def pilot(cfg, state):
    ref_path = OUT / "pilot-reference.json"
    meta = reference(OUT / "pilot-prompts.jsonl", ref_path)
    check_reference(meta, load(OUT / "pilot-inputs.json"), cfg["eos"])
    rows = {}
    for arm in ("split", "layer", "awq", "small"):
        folder, got = run_arm(cfg, arm, ref_path, OUT / "pilot" / arm, [METHOD[arm]], LIMIT, state)
        rows[arm] = got[METHOD[arm]]
        state.setdefault("pilot_dirs", {})[arm] = str(folder)
    ranks = rank_calibration({(k, METHOD[k]): v for k, v in rows.items() if k != "split"})
    selection = {"ranking": ranks, "selected": ranks[0]["run"], "layer_count": state["k"],
                 "graph": state.get("graph", {}),
                 "pilot": {a: compare_requests(rows[a], rows["split"]) for a in rows if a != "split"}}
    save(OUT / "selection.json", selection)
    return selection, meta


def plain(cfg, state, meta):
    """Plain decoding against the split weights' tree on the longer pilot prompt of each task."""
    by_task = {}
    for item in meta["corpus"]:
        if item["task"] not in by_task or len(item["prompt_token_ids"]) > len(by_task[item["task"]]["prompt_token_ids"]):
            by_task[item["task"]] = item
    require(len(by_task) == 6, "need one development prompt per task")
    dev = OUT / "dev-six.json"
    freeze(dev, json.dumps(dict(meta, corpus=list(by_task.values()))) + "\n")
    _, tree = run_arm(cfg, "split", dev, OUT / "dev/split", [TREE], 64, state)
    _, ar = run_arm(cfg, "plain", dev, OUT / "dev/plain", ["ar"], 64, state)
    save(OUT / "plain_vs_tree.json", {"tree_over_plain": compare_requests(ar["ar"], tree[TREE])})


def confirmation(cfg, state, selection):
    ref = OUT / "fresh-reference.json"
    meta = reference(PROMPTS, ref)
    check_reference(meta, load(OUT / "inputs.json"), cfg["eos"])
    control = selection["selected"]
    orders = [["split", control] if i % 2 == 0 else [control, "split"] for i in range(8)]
    arms = {"split": {}, control: {}}
    for i, order in enumerate(orders):
        block = OUT / f"block-{i + 1:02d}"
        block.mkdir(parents=True, exist_ok=True)
        subref = block / "reference.json"
        freeze(subref, json.dumps(dict(meta, corpus=meta["corpus"][6 * i:6 * (i + 1)])) + "\n")
        for arm in order:
            _, data = run_arm(cfg, arm, subref, block / arm, [METHOD[arm]], LIMIT, state)
            data = data[METHOD[arm]]
            require(not (arms[arm].keys() & data.keys()), "duplicate block")
            arms[arm].update(data)
    audits = {}
    for arm in arms:
        merged = OUT / "merged" / arm
        merged.mkdir(parents=True, exist_ok=True)
        freeze(merged / "live_requests.jsonl", "".join(json.dumps(r) + "\n" for r in arms[arm].values()))
        freeze(merged / "live_summary.json", json.dumps({
            "target": TARGET, "temperature": 0, "metadata": {"corpus_sha256": digest(ref)},
            "source_blocks": 8}) + "\n")
        audits[arm] = audit(ref, merged)["results"]
    report = summarize(arms, audits, control)
    save(OUT / "confirmation.json", report)
    print("Llama 3.1 8B", report["decisions"], report["counts"], flush=True)


def execute(protocol):
    require(os.geteuid() == 0, "cold-cache measurements need the WSL root launcher")
    require(os.environ.get("GPU_SAFETY") == "1" and os.environ.get("GPU_GUARD_DIR"),
            "use the guarded PowerShell launcher for measurements")
    state = load(OUT / "arm-state.json") if (OUT / "arm-state.json").exists() else {}
    h19(protocol)
    selection, meta = pilot(protocol, state)
    plain(protocol, state, meta)
    confirmation(protocol, state, selection)


def run(args):
    if not args.execute:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    protocol = prepare(args.campaign)
    if args.execute:
        import fcntl
        with (OUT / "session.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(protocol)
    else:
        print("CPU staging complete. No model execution. GPU stages require --execute.")
    return 0

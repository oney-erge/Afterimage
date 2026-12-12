"""CPU staging and explicitly enabled measurements for the two Qwen3 M27 targets.

Run from the repository root. The default action cannot call a GPU command.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from . import corpus
from .feedback_screen import digest, freeze
from .live_comparison import compare_requests, rank_calibration, read_requests

ROOT = Path("results/speclab")
KERNELS = ROOT / "kernels-20261209"
OUT = ROOT / "m27-confirmation"
PROMPTS = OUT / "confirm-prompts.jsonl"
PROMPT_HASH = "342ff3107dbb8f34021082b251062988aca32f47bd4ce216d69f4f22c1830208"
UPSTREAM = "25366acd2bdecd4b51a9a5170b34f1b1feb98354"
PILOTS = {8: ROOT / "gen8b-20261209", 14: ROOT / "decisive-20261207"}
PROFILES = {8: PILOTS[8] / "h19-12gb.json", 14: ROOT / "poc-20261205/h19-20gb.json"}
FITS = {8: ROOT / "poc-20261205/cells/q8b-hi3t/T0/corpus.json",
        14: PILOTS[14] / "cells/d-split3t/T0/corpus.json"}
CAP = {8: 13, 14: 20}
NAMES = {"split": "ours", "layer": "subspec", "awq": "awq", "small": "d17_"}
TREE = "specexec:k=512,b=64"
METHOD = {"split": TREE, "layer": TREE, "awq": "specexec:k=1024,b=128",
          "small": "cost-aware:b=16@stream-measured"}
CHAINS = ("chain:k=8", "chain:k=16", "chain:k=32")
LIMIT = 512


def model(size):
    return f"Qwen/Qwen3-{size}B"


def pilot(size):
    return PILOTS[size] / "heldout/cells/heldout/T0/corpus.json"


def arm_path(size, arm):
    return PILOTS[size] / "live" / f"{NAMES[arm]}{CAP[size]}f"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def snapshot(name):
    from huggingface_hub import try_to_load_from_cache
    from safetensors import safe_open

    path = try_to_load_from_cache(name, "model.safetensors.index.json")
    require(isinstance(path, str), f"missing local index for {name}")
    base = Path(path).parent
    weights = load(Path(path))["weight_map"]
    for shard in sorted(set(weights.values())):
        with safe_open(base / shard, framework="pt", device="cpu") as reader:
            require(set(reader.keys()) == {k for k, v in weights.items() if v == shard},
                    f"shard index disagreement: {shard}")
    return base


def validate_prompts(prompts, exclusions):
    ids = [p.case_id for p in prompts]
    texts = [" ".join(p.text.lower().split()) for p in prompts]
    require(len(ids) == len(set(ids)) == len(set(texts)) == 48,
            "confirmation needs 48 distinct prompts and IDs")
    require(not set(ids).intersection(exclusions), "confirmation prompt leakage")
    tasks = Counter(p.task for p in prompts)
    require(len(tasks) == 6 and set(tasks.values()) == {8}, "expected eight prompts per task")
    for i in range(0, 48, 6):
        require(len({p.task for p in prompts[i:i + 6]}) == 6, "unbalanced block")


def validate_ref(meta, prompts, size, eos, limit):
    require(meta["target_model"] == model(size) and meta["temperature"] == 0, "wrong reference model")
    rows = meta["corpus"]
    require([c["case_id"] for c in rows] == [p["id"] for p in prompts], "wrong prompt order")
    for row, expected in zip(rows, prompts, strict=True):
        tokens = row["generated_token_ids"][:limit]
        require(row["prompt_token_ids"] == expected["tokens"] and row["task"] == expected["task"],
                "mismatched prompt tokens or task")
        require(tokens and (len(tokens) == limit or tokens[-1] in eos)
                and not set(tokens[:-1]).intersection(eos), "truncated or invalid reference")


def check_files(store):
    manifest = load(store / "manifest.json")
    for key, name in (("blobs", "weights.bin"), ("w12_base", "w12_base.bin")):
        end = max((b["offset"] + b["nbytes"] for x in manifest["tensors"].values()
                   for b in x.get(key, {}).values()), default=0)
        if end:
            require((store / name).stat().st_size >= end, f"truncated {name}")
    return manifest


def prepare(campaign):
    """Validate cached models, store lineage, disjoint splits and actual input lengths."""
    from transformers import AutoTokenizer

    require(digest(PROMPTS) == PROMPT_HASH, "frozen prompt list changed")
    prompts = corpus.load_prompts("jsonl:" + str(PROMPTS))
    excluded = set()
    for name in ("screen", "confirm"):
        path = ROOT / "m05-screen" / f"{name}-prompts.jsonl"
        excluded.update(p.case_id for p in corpus.load_prompts("jsonl:" + str(path)))
    for path in [*FITS.values(), pilot(8), pilot(14)]:
        excluded.update(c["case_id"] for c in load(path)["corpus"])
    validate_prompts(prompts, excluded)
    for shell in ("final_chain.sh", "run_final.sh"):
        subprocess.run(["bash", "-n", str(KERNELS / shell)], check=True)
    require((KERNELS / "run_final.sh").resolve().parent.as_posix() in
            (KERNELS / "run_final.sh").read_text(), "legacy launcher points to another checkout")
    for path in [ROOT / "poc-20261205" / f"h19{suffix}.json"
                 for suffix in ("", "-12gb", "-16gb", "-20gb")]:
        require(bool(load(path)), f"missing H19 calibration {path}")
    m = {"version": 1, "prompts": PROMPT_HASH, "cap_gb": CAP, "methods": METHOD,
         "chains": CHAINS, "max_tokens": LIMIT, "models": {}, "pilot_script": digest(KERNELS / "final_chain.sh"),
         "small_draft": snapshot("Qwen/Qwen3-1.7B").name}
    for size in (8, 14):
        name = model(size)
        snap = snapshot(name)
        awq = snapshot(name + "-AWQ")
        tokenizer = AutoTokenizer.from_pretrained(snap, local_files_only=True)
        eos = load(snap / "generation_config.json")["eos_token_id"]
        eos = sorted(set([tokenizer.eos_token_id] + (eos if isinstance(eos, list) else [eos])))
        require(tokenizer.pad_token_id in eos or tokenizer.pad_token_id is None, "inconsistent stop tokens")
        store = campaign / f"qwen-qwen3-{size}b"
        standard, split = (check_files(store / folder) for folder in ("store", "w12"))
        require(standard["model_id"] == split["model_id"] == name, "wrong store")
        require(digest(store / "store/manifest.json") == split["w12_source_manifest_sha256"],
                "split model was built from another target")
        rows = [{"id": p.case_id, "task": p.task, "tokens": corpus.render(tokenizer, p)} for p in prompts]
        require(len({tuple(r["tokens"]) for r in rows}) == 48, "duplicate tokenized prompts")
        prior = load(pilot(size))
        require(len(prior["corpus"]) == 12 and prior["target_model"] == name, "wrong pilot corpus")
        inputs = {tuple(r["tokens"]) for r in rows}
        require(all(tuple(x["prompt_token_ids"]) not in inputs for meta in (prior, load(FITS[size]))
                    for x in meta["corpus"]), "prompt overlap after tokenization")
        context = max(len(p["tokens"]) for p in rows) + LIMIT + 1024
        m["models"][str(size)] = {
            "revision": snap.name, "awq_revision": awq.name, "eos": eos, "context": context,
            "store": str(store), "source_sha256": split["w12_source_manifest_sha256"],
            "w12_sha256": digest(store / "w12/manifest.json"), "pilot_sha256": digest(pilot(size)),
            "profile": digest(PROFILES[size]), "fit": digest(FITS[size]),
            "tokenized_sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest()}
        freeze(OUT / f"inputs-{size}b.json", json.dumps(rows, indent=1) + "\n")
        print(f"{size}B: stores, shards, local tokenizer and 48 prompt inputs checked. Context {context}.")
    freeze(OUT / "protocol.json", json.dumps(m, indent=2) + "\n")
    return m


def stage_arms(size, winner):
    """Reverse each six-prompt task block. Every method pair leads equally often."""
    order = list(dict.fromkeys(("split", winner, "layer")))
    return [order if i % 2 == 0 else list(reversed(order)) for i in range(8)]


def choose_control(size):
    rows, paths = {}, {}
    expected = {row["case_id"] for row in load(pilot(size))["corpus"]}
    for arm in METHOD:
        folder = arm_path(size, arm)
        summary = load(folder / "live_summary.json")
        require(summary["target"] == model(size) and summary["temperature"] == 0
                and summary["metadata"]["vram_cap_gb"] == CAP[size]
                and summary["metadata"]["cache"] == "cold"
                and summary["metadata"]["corpus_sha256"] == digest(pilot(size)),
                f"invalid optimized pilot for {arm}")
        path = folder / "live_requests.jsonl"
        paths[arm] = digest(path)
        requests = read_requests(path, METHOD[arm])
        require(requests.keys() == expected, f"incomplete pilot {arm}")
        require(all(not r["other_mismatches"] for r in requests.values()), "pilot verifier error")
        rows[arm] = requests
    ranks = rank_calibration({(k, METHOD[k]): v for k, v in rows.items() if k != "split"})
    winner = ranks[0]["run"]
    layer_count = load(arm_path(size, "layer") / "subspec_plan.json")["resident_layers"]
    return {"ranking": ranks, "selected": winner, "inputs": paths, "layer_count": layer_count,
            "orders": stage_arms(size, winner),
            "graph": {a: a != "awq" and not arm_path(size, a).with_suffix(".nograph").exists()
                      for a in METHOD},
            "pilot": {arm: compare_requests(rows[arm], rows["split"]) for arm in rows if arm != "split"}}


def options(size, cfg, arm, selection):
    base = Path(cfg["store"])
    if arm == "split":
        return ["--store", base / "w12", "--bitsplit"]
    args = ["--store", base / "store"]
    if arm == "layer":
        return args + ["--subspec", model(size) + "-AWQ", "--subspec-layers", selection["layer_count"]]
    if arm == "awq":
        return args + ["--draft", "compact:" + model(size) + "-AWQ,kind=awq"]
    if arm == "small":
        return args + ["--draft", "Qwen/Qwen3-1.7B", "--h19", PROFILES[size]]
    if arm == "plain":          # plain streamed decoding, no drafter: the absolute baseline
        return args
    raise ValueError("unknown arm")


def live_args(size, cfg, arm, selection, reference, dest, methods, count, limit, extra=()):
    return ["scripts/speclab.py", "live", "--corpus", reference, "--model", model(size),
            "--methods", ";".join(methods), "--cases", count, "--calib-frac", 0,
            "--natural-eos", "--max-tokens", limit, "--min-context", cfg["context"],
            "--cold", "--workspace-gb", 1.5, "--total-vram-gb", CAP[size],
            "--order-seed", 29, "--resume", "--out", dest,
            *options(size, cfg, arm, selection), *extra]


def probe_args(size, cfg, folder, dest):
    base = Path(cfg["store"])
    return ["scripts/speclab.py", "verify-pair", "--model", model(size),
            "--standard-store", base / "store", "--w12-store", base / "w12",
            "--requests", folder / "live_requests.jsonl", "--method", TREE,
            "--total-vram-gb", CAP[size], "--workspace-gb", 1.5, "--min-context", cfg["context"],
            "--cold", "--w12-host-gb", 8, "--max-passes", 2, "--repeats", 2, "--out", dest]


def m30_methods():
    out = [TREE]
    for depth, width in [(48, 10), (64, 8)]:
        k = depth * width
        out += [f"specexec:k={k},b={b},dmax={depth}" for b in (64, width)]
        out.append(f"sequoia:n={k},d={depth}")
        out += [f"quota:depth={depth},width={width},mode={mode}"
                for mode in ("confidence", "pooled", "threshold", "single")]
    return out


def cpu_schedule(size, cfg, dest):
    """Stage all control alternatives before looking at any new results."""
    rows = load(OUT / f"inputs-{size}b.json")
    original = load(pilot(size))
    dev = dest / "dev-six.json"
    # Keep the longer input of each task, selected without reference to any timings.
    by_task = {}
    for item in original["corpus"]:
        task = item["task"]
        if task not in by_task or len(item["prompt_token_ids"]) > len(by_task[task]["prompt_token_ids"]):
            by_task[task] = item
    require(len(by_task) == 6, "need one development prompt per task")
    dest.mkdir(parents=True, exist_ok=True)
    freeze(dev, json.dumps(dict(original, corpus=list(by_task.values()))) + "\n")
    fit = load(FITS[size])
    train = fit["corpus"][:6]
    require(not {x["case_id"] for x in train}.intersection(x["case_id"] for x in original["corpus"]),
            "M30 fit and pilot overlap")
    freeze(dest / "fit.json", json.dumps(dict(fit, corpus=train)) + "\n")
    template = {"layer_count": 19 if size == 8 else 17}
    examples = {}
    for arm, meth in METHOD.items():
        methods = [meth, *CHAINS] if arm in ("split", "layer") else [meth]
        args = live_args(size, cfg, arm, template, dev, dest / "dev" / arm,
                         methods, 6, 64)
        examples[arm] = list(map(str, args))
    return {"size": size, "model": model(size), "blocks": [[x["id"] for x in rows[i:i + 6]]
            for i in range(0, len(rows), 6)], "order_by_winner": {
                a: stage_arms(size, a) for a in METHOD if a != "split"},
            "illustrative_commands_before_selection": examples, "optional_m30": m30_methods(),
            "diagnostic": list(map(str, probe_args(size, cfg, dest / "dev/split", dest / "probe")))}


def check_ready(size, cfg):
    artifact = load(OUT / f"checkpoint-{size}b.json")
    require(artifact["revision"] == cfg["revision"] and artifact["w12_sha256"] == cfg["w12_sha256"]
            and artifact["split_values"] > 0 and artifact["mismatches"] == 0,
            "run the CPU checkpoint audit again before timing")


def validated_rows(folder, method, corpus_path, size, cfg):
    s = load(folder / "live_summary.json")
    md = s["metadata"]
    require(s["target"] == model(size) and s["temperature"] == 0 and md["natural_eos"]
            and md["target_store_sha256"] == cfg["source_sha256"]
            and md["context_reserve"] == cfg["context"] and md["corpus_sha256"] == digest(corpus_path)
            and md["vram_cap_gb"] == CAP[size] and md["cache"] == "cold",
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
        require((r["peak_allocated_bytes"] or 0) > 0 and r["peak_allocated_bytes"] <= CAP[size] * 1e9,
                "allocated memory exceeds the declared budget")
        require(math.isfinite(r["request_seconds"]) and r["request_seconds"] > 0, "invalid request time")
    return rows


def gpu(command, graph=True, shell=False):
    """Only reached through the explicit execute path. Never alter a guard marker."""
    from .guard import wait_for_idle_gpu
    guard_paths = [OUT, KERNELS, Path(".gpu_guard")]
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
    subprocess.run(cmd, check=True, env=dict(os.environ, AFTERIMAGE_GRAPH_DRAFT=str(int(graph)),
                                            AFTERIMAGE_DIRECT_IO="1", AFTERIMAGE_DRAFT_KERNELS="1"))


def run_arm(size, cfg, arm, selection, reference, dest, methods, limit, extra=()):
    count = len(load(reference)["corpus"])
    args = live_args(size, cfg, arm, selection, reference, dest, methods, count, limit, extra)
    dest.mkdir(parents=True, exist_ok=True)
    freeze(dest / "command.json", json.dumps(list(map(str, args))) + "\n")
    if not (dest / "live_summary.json").exists():
        gpu(args, selection["graph"].get(arm, False))
    return {m: validated_rows(dest, m, reference, size, cfg) for m in methods}


def audit(reference, folder):
    path = folder / "agreement.json"
    if not path.exists():
        # teacher-forced: one forward pass per request; a disagreement beyond the near-tie
        # gap is re-checked token by token (output_audit.py)
        gpu(["-m", "afterimage.speclab.output_audit", "--corpus", reference, "--reference-gpu-gib", 18,
             "--run", folder, "--device", "cuda", "--mode", "teacher", "--output", path])
    result = load(path)
    require(result["corpus_sha256"] == digest(reference)
            and result["requests_sha256"] == digest(folder / "live_requests.jsonl"),
            "stale offline audit")
    return result


def compare_shapes(split, layer):
    """A ratio of ratios on identical prompts, normalized for actual output lengths."""
    def rate(rows):
        return sum(x["committed_tokens"] for x in rows.values()) / sum(
            x["request_seconds"] for x in rows.values())

    results = {}
    for method in CHAINS:
        groups = [split[TREE], split[method], layer[TREE], layer[method]]
        require(all(group.keys() == groups[0].keys() for group in groups), "unpaired tree comparison")
        a, b, c, d = map(rate, groups)
        results[method] = {"split_tree_over_chain": a / b, "layer_tree_over_chain": c / d,
                           "tree_split_over_layer": a / c, "chain_split_over_layer": b / d,
                           "ratio_of_ratios": (a / b) / (c / d),
                           "same_length_cases": sum(len({row[k]["committed_tokens"] for row in groups}) == 1
                                                    for k in groups[0])}
    return results


def diagnostics(size, cfg, selection, dest):
    ref = dest / "dev-six.json"
    folder = dest / "dev/split"
    methods = [TREE, *CHAINS]
    rows = run_arm(size, cfg, "split", selection, ref, folder, methods, 64,
                   ("--capture-trees", "--audit-mismatches"))
    save(dest / "chain_vs_tree.json", {m: compare_requests(rows[m], rows[TREE]) for m in CHAINS})
    audit(ref, folder)
    for arm in selection["orders"][0]:
        if arm != "split":
            where = dest / "dev" / arm
            rival = run_arm(size, cfg, arm, selection, ref, where,
                            methods if arm == "layer" else [METHOD[arm]], 64)
            if arm == "layer":
                save(dest / "shape_by_layout.json", compare_shapes(rows, rival))
            audit(ref, where)
    # plain streamed decoding at the same cap and prompts: the speed-up over ordinary decoding
    plain = run_arm(size, cfg, "plain", selection, ref, dest / "dev" / "plain", ["ar"], 64)["ar"]
    save(dest / "plain_vs_tree.json", {"tree_over_plain": compare_requests(plain, rows[TREE])})
    # A failed verifier call can leave an incomplete directory. Retain it and try a new one.
    path = dest / "probe"
    attempt = 0
    while path.exists() and not (path / "verifier_pair.json").exists():
        attempt += 1
        path = dest / f"probe-{attempt}"
    if not path.exists():
        gpu(probe_args(size, cfg, folder, path))
    v = load(path / "verifier_pair.json")
    require(v["paired_passes"] and not (v["logit_mismatches"] or v["flagged_pairs"]
            or v["storage"]["logit_mismatches"] or v["storage"]["flagged_pairs"]),
            "fixed-tree verifier check failed, inspect the paired records")
    save(dest / "storage.json", v["storage"])


def summarize(arms, audits, winner):
    ids = set(arms["split"])
    require(len(ids) == 48 and all(set(a) == ids for a in arms.values()), "unbalanced confirmation")
    summary = {"selected": winner, "decisions": {}, "comparisons": {}, "counts": {}}
    for name, rows in arms.items():
        audit_rows = audits[name]
        require(len(audit_rows) == 48 and {r["case_id"] for r in audit_rows} == ids,
                "missing or repeated audit request")
        require(all(a["checked"] == rows[a["case_id"]]["committed_tokens"]
                    and a["reference_sequence_match"] == rows[a["case_id"]]["reference_sequence_match"]
                    and a["complete"] for a in audit_rows), "incomplete token audit")
        summary["counts"][name] = {
            "requests": len(ids), "checked": sum(a["checked"] for a in audit_rows),
            "complete_matches": sum(a["reference_sequence_match"] for a in audit_rows),
            "same_prefix_mismatches": sum(a["mismatches"] for a in audit_rows),
            "peak_allocated": max(r["peak_allocated_bytes"] for r in rows.values())}
        if name == "split":
            continue
        comparison = compare_requests(rows, arms["split"], seed=0)
        summary["comparisons"][name] = comparison
        all_rows = comparison["output_length_sensitivity"]
        require(set(all_rows["cases"]) == ids, "missing all-request timing")
        ci = comparison["latency_reduction_ci95"]
        ratio = (comparison["control_s_per_token"] / comparison["candidate_s_per_token"]
                 if comparison["paired_cases"] else None)
        interval = [1 / (1 - r) for r in ci] if ci else None
        summary["decisions"][name] = {
            "equal_length_pairs": len(comparison["paired_cases"]), "throughput_ratio": ratio,
            "paired_interval": interval, "strong_timing": bool(interval and ratio >= 1.25 and interval[0] >= 1.10),
            "all_request_ratio": all_rows["speedup"], "all_request_interval": all_rows["speedup_ci95"]}
    summary["full_agreement"] = all(x["complete_matches"] == 48 and x["same_prefix_mismatches"] == 0
                                    for x in summary["counts"].values())
    return summary


def confirmation(size, cfg, selection, dest):
    ref = dest / "fresh-reference.json"
    if not ref.exists():
        tmp = dest / "generating.json"
        # one six-prompt block per decoding step: the offloaded reference moves its weights
        # once per step for six prompts instead of one
        gpu(["scripts/speclab.py", "corpus", "--target", model(size), "--device", "cuda",
             "--reference-gpu-gib", 18, "--batch", 6,
             "--dtype", "bfloat16", "--max-new", LIMIT, "--prompts", "jsonl:" + str(PROMPTS),
             "--out", tmp])
        tmp.replace(ref)
    meta = load(ref)
    validate_ref(meta, load(OUT / f"inputs-{size}b.json"), size, cfg["eos"], LIMIT)
    arms = {name: {} for name in selection["orders"][0]}
    audits = {name: [] for name in arms}
    for i, order in enumerate(selection["orders"]):
        block = dest / f"block-{i + 1:02d}"
        block.mkdir(parents=True, exist_ok=True)
        subref = block / "reference.json"
        freeze(subref, json.dumps(dict(meta, corpus=meta["corpus"][6 * i:6 * (i + 1)])) + "\n")
        for arm in order:
            method = METHOD[arm]
            data = run_arm(size, cfg, arm, selection, subref, block / arm, [method], LIMIT)[method]
            require(not (arms[arm].keys() & data.keys()), "duplicate block")
            arms[arm].update(data)
    # Audit after the timings. A single model load per method checks all eight blocks.
    for arm in arms:
        merged = dest / "merged" / arm
        merged.mkdir(parents=True, exist_ok=True)
        freeze(merged / "live_requests.jsonl", "".join(json.dumps(row) + "\n" for row in arms[arm].values()))
        freeze(merged / "live_summary.json", json.dumps({
            "target": model(size), "temperature": 0, "metadata": {"corpus_sha256": digest(ref)},
            "source_blocks": 8}) + "\n")
        audits[arm] = audit(ref, merged)["results"]
    report = summarize(arms, audits, selection["selected"])
    save(dest / "confirmation.json", report)
    print(size, "B", report["decisions"], report["counts"], flush=True)


def execute(protocol, optional=False):
    """Run the frozen pilot, then the diagnostics, then independent confirmation."""
    require(os.geteuid() == 0, "cold-cache measurements need the WSL root launcher")
    require(os.environ.get("GPU_SAFETY") == "1" and os.environ.get("GPU_GUARD_DIR"),
            "use the guarded PowerShell launcher for measurements")
    for size in (8, 14):
        check_ready(size, protocol["models"][str(size)])
    if not optional and not (KERNELS / "final.done").exists():
        gpu(["bash", KERNELS / "run_final.sh"], shell=True)
    require((KERNELS / "final.done").is_file(), "optimized pilot has no verdict")
    selections = {}
    for size in (8, 14):
        dest = OUT / f"{size}b"
        selection = choose_control(size)
        freeze(dest / "selection.json", json.dumps(selection, indent=2, allow_nan=False) + "\n")
        selections[size] = selection
    for size in (8, 14):
        cfg = protocol["models"][str(size)]
        dest = OUT / f"{size}b"
        if optional:
            require((dest / "confirmation.json").exists(), "complete primary study before M30")
            methods = m30_methods()
            rows = run_arm(size, cfg, "split", selections[size], pilot(size), dest / "m30",
                           methods, LIMIT, ["--train", "--fit-corpus", dest / "fit.json"])
            save(dest / "m30/comparisons.json", {m: compare_requests(rows[TREE], rows[m])
                                                  for m in methods if m != TREE})
        else:
            diagnostics(size, cfg, selections[size], dest)
    if not optional:
        for size in (8, 14):
            confirmation(size, protocol["models"][str(size)], selections[size], OUT / f"{size}b")


def run(args):
    if not args.execute:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    protocol = prepare(args.campaign)
    for size in (8, 14):
        cfg = protocol["models"][str(size)]
        dest = OUT / f"{size}b"
        schedule = cpu_schedule(size, cfg, dest)
        check_ready(size, cfg)
        freeze(dest / "schedule-v2.json", json.dumps(schedule, indent=2) + "\n")
    if args.execute:
        import fcntl
        with (OUT / "session.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(protocol, optional=args.m30)
    else:
        print("CPU staging complete. No model execution. GPU stages require --execute.")
    return 0

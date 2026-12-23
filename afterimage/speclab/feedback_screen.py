"""Matched M05 screen. Preparing the manifest and checking inputs use only CPU."""

import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from collections import defaultdict

from . import corpus
from .cost import CostProfile
from .planners import make_planner


ROOT = Path("results/speclab")
PILOT = ROOT / "poc-20261205/cells/q14b-long/T0"
TUNING = ROOT / "decisive-20261207/heldout/cells/heldout/T0/corpus.json"
TARGET, DRAFT = "Qwen/Qwen3-14B", "Qwen/Qwen3-1.7B"
COMMON = "belief:k=512,b=64,width=8,dmax=24,calls=32,learn=path"
ARMS = {
    "raw": COMMON + ",online=0",
    "frozen": COMMON + ",model=depth,online=0",
    "rolling": COMMON + ",update=rolling",
    "M20": COMMON + ",model=mlp,online=0",
    "cost": "cost-aware:b=16@stream-measured",
    "M05": COMMON,
}
BASELINES = {f"SpecExec-{n}": f"specexec:k={n},b={n // 8}" for n in (256, 512, 1024)}
BASELINES["Sequoia"] = "sequoia-hw@stream-measured"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, text):
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Inputs changed since {path} was frozen; use a new output directory")
    else:
        with path.open("x", encoding="utf-8") as f:
            f.write(text)


def partition(seen, prompts):
    by_task = defaultdict(list)
    for p in prompts:
        if p.case_id not in seen:
            by_task[p.task].append(p)
    screen, confirm = [], []
    if len(by_task) != 6:
        raise ValueError("expected six Spec-Bench tasks")
    for task, items in sorted(by_task.items()):
        items.sort(key=lambda p: p.case_id)
        random.Random("feedback-screen-1|" + task).shuffle(items)
        if len(items) < 30:
            raise ValueError(f"{task} has fewer than 30 unused prompts")
        screen.extend(items[:10])
        confirm.extend(items[10:30])
    if len({p.case_id for p in screen + confirm}) != 180:
        raise ValueError("duplicate prompt IDs")
    return screen, confirm


def other_campaign_ids(root, out):
    """Exclude collected references and prompt reservations outside this campaign."""
    seen = set()
    out = out.resolve()
    for path in root.rglob("*.json"):
        if (path.name != "corpus.json" and path.parent.name != "corpora"
                and not path.name.endswith("-reference.json")):
            continue
        if not path.resolve().is_relative_to(out):
            _, cases = corpus.load_corpus(path)
            seen.update(c.case_id for c in cases)
    for path in root.rglob("*-prompts.jsonl"):
        if not path.resolve().is_relative_to(out):
            seen.update(p.case_id for p in corpus.load_prompts("jsonl:" + str(path)))
    return seen


def planner_split(out, seen, prompts):
    manifest_path = out / "manifest.json"
    if not manifest_path.is_file():
        return partition(seen, prompts)
    # New, unrelated experiments may have changed the pool since the first draw.
    # Rebuild the rows in their frozen order so freeze() still checks the text.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reserved = set(manifest["screen"] + manifest["confirm"])
    if (len(manifest["screen"]), len(manifest["confirm"]), len(reserved)) != (60, 120, 180):
        raise ValueError("Expected 60 screen and 120 confirmation IDs with no duplicates")
    overlap = sorted(reserved & seen)
    if overlap:
        raise ValueError(f"Frozen planner prompts also appear in another campaign: {', '.join(overlap)}")
    by_id = {p.case_id: p for p in prompts}
    return ([by_id[i] for i in manifest["screen"]], [by_id[i] for i in manifest["confirm"]])


def prepare(out, store):
    from huggingface_hub import try_to_load_from_cache
    out.mkdir(parents=True, exist_ok=True)
    revisions = {}
    for model in (TARGET, DRAFT):
        index_path = try_to_load_from_cache(model, "model.safetensors.index.json")
        if not isinstance(index_path, str):
            raise FileNotFoundError(f"no cached weight index for {model}")
        snap = Path(index_path).parent
        index = json.loads(Path(index_path).read_text())
        for name in set(index["weight_map"].values()) | {"config.json", "tokenizer.json"}:
            if not (snap / name).is_file():
                raise FileNotFoundError(snap / name)
        revisions[model] = snap.name
    fit_meta, fit = corpus.load_corpus(PILOT / "corpus.json")
    tune_meta, tune = corpus.load_corpus(TUNING)
    if (len(fit), len(tune)) != (24, 12) or {c.case_id for c in fit} & {c.case_id for c in tune}:
        raise ValueError("expected the disjoint 24 pilot and 12 tuning prompts")
    if any(m["target_model"] != TARGET or m["temperature"] != 0 for m in (fit_meta, tune_meta)):
        raise ValueError("training and tuning must use greedy Qwen3-14B references")
    seen = other_campaign_ids(ROOT, out)
    screen, confirm = planner_split(out, seen, corpus.load_prompts("specbench"))
    for stage, prompts in (("screen", screen), ("confirm", confirm)):
        rows = [json.dumps({"id": p.case_id, "task": p.task, "prompt": p.text}, ensure_ascii=False)
                for p in prompts]
        freeze(out / f"{stage}-prompts.jsonl", "\n".join(rows) + "\n")
    profiles = json.loads((PILOT / "run/summary.json").read_text())["eval"]["profiles"]
    profile = next(p for p in profiles if p["name"] == "stream-measured")
    freeze(out / "pilot-cost.json", json.dumps(profile, indent=2) + "\n")
    freeze(out / "calibration-baselines.json", json.dumps(BASELINES, indent=2) + "\n")
    for spec in (ARMS | BASELINES).values():
        planner = make_planner(spec, {profile["name"]: CostProfile.from_json(profile)})
        if planner.name != spec:
            raise ValueError(f"method {spec} would be recorded as {planner.name}")
    manifest = {"protocol": 1, "arms": ARMS, "model_revisions": revisions,
                "store_manifest_sha256": digest(store / "manifest.json"),
                "fit_sha256": digest(PILOT / "corpus.json"), "tune_sha256": digest(TUNING),
                "prompts_sha256": digest(out / "screen-prompts.jsonl"),
                "profile_sha256": digest(out / "pilot-cost.json"),
                "screen": [p.case_id for p in screen], "confirm": [p.case_id for p in confirm],
                "max_new": 128, "order_seed": 29, "cache": "warm", "target_gb": 8, "total_gb": 14}
    freeze(out / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def command(*args):
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    subprocess.run([sys.executable, "scripts/speclab.py", *map(str, args)], env=env, check=True)


def time_arms(out, store, stage, reference, arms, count, manifest, cost_file=None):
    # A failed attempt is preserved. Completed attempts are reused on restart.
    attempts = sorted(out.glob(f"{stage}-[0-9][0-9][0-9]"))
    for attempt in attempts:
        summary = attempt / "live_summary.json"
        if summary.is_file():
            info = json.loads(summary.read_text())
            if set(info["methods"]) != set(arms) or any(
                    m["cases"] != count for m in info["methods"].values()):
                continue
            return attempt
    attempt = out / f"{stage}-{len(attempts) + 1:03}"
    command("live", "--corpus", reference, "--cases", count, "--store", store,
            "--model", TARGET, "--draft", DRAFT, "--train", "--fit-corpus", PILOT / "corpus.json",
            "--calib-frac", 0, "--order-seed", manifest["order_seed"], "--max-tokens", manifest["max_new"],
            "--reference-length", "--audit-mismatches", "--vram-budget-gb", manifest["target_gb"],
            "--total-vram-gb", manifest["total_gb"], "--methods", ";".join(arms),
            *(["--cost-profile", cost_file] if cost_file else ["--warm-profile"]), "--out", attempt)
    info = json.loads((attempt / "live_summary.json").read_text())
    if set(info["methods"]) != set(arms) or any(m["cases"] != count for m in info["methods"].values()):
        raise RuntimeError(f"missing methods or requests in {attempt}")
    return attempt


def paired_stage(out, store, stage, reference, arms, count, manifest, cost_file=None):
    from .live_comparison import read_requests

    first = time_arms(out, store, stage, reference, arms, count, manifest, cost_file)
    attempts = [first]
    rows = {m: read_requests(first / "live_requests.jsonl", m) for m in arms}
    flagged = {case for arm in rows.values() for case, row in arm.items() if row["flags"]}
    errors = {case for arm in rows.values() for case, row in arm.items() if row["other_mismatches"]}
    retry_ids = flagged - errors
    if retry_ids:
        subset = json.loads(reference.read_text())
        subset["corpus"] = [c for c in subset["corpus"] if c["case_id"] in retry_ids]
        retry_ref = out / f"{stage}-flagged-reference.json"
        freeze(retry_ref, json.dumps(subset))
        retry = time_arms(out, store, stage + "-retry", retry_ref, arms, len(retry_ids), manifest,
                          cost_file or first / "warm-cost.json")
        attempts.append(retry)
        for m in arms:
            rows[m].update(read_requests(retry / "live_requests.jsonl", m))
    return attempts, rows


def run(args):
    from .live_comparison import compare_requests, rank_calibration
    out, store = args.out, args.store
    manifest = prepare(out, store)
    print(f"Verified {out / 'manifest.json'}: 24 fit, 12 tuning, 60 screen, 120 reserved.")
    if not args.execute:
        return 0
    stage = "confirm" if args.confirm else "screen"
    candidates = ARMS | BASELINES
    controls = [value for key, value in candidates.items() if key != "M05"]
    selected_path = out / "selected.json"
    if stage == "confirm":
        screen_path = out / "screen-result.json"
        screened = json.loads(screen_path.read_text()) if screen_path.is_file() else {}
        if screened.get("confirmation_candidate") not in ("M05", "M20"):
            raise SystemExit("Confirmation requires a completed screen with an eligible candidate.")
        if not selected_path.is_file():
            raise SystemExit("The screen's frozen control selection is missing.")
    if not selected_path.is_file():
        attempts, tuning = paired_stage(out, store, "tune", TUNING, controls, 12, manifest)
        ranking = rank_calibration({(str(attempts[0]), m): rows for m, rows in tuning.items()})
        if len(ranking[0]["cases"]) != 12:
            raise ValueError("Control selection requires all 12 eligible tuning pairs.")
        freeze(selected_path, json.dumps(ranking, indent=2) + "\n")
    ranking = json.loads(selected_path.read_text())
    selection = ranking[0]
    winner = selection["method"]
    names = {method: name for name, method in candidates.items()}
    best = names[winner]
    m20_control = next(names[r["method"]] for r in ranking if r["method"] != ARMS["M20"])
    if stage == "confirm" and (screened["selected_control"], screened["m20_control"]) != (best, m20_control):
        raise ValueError("Confirmation controls differ from the frozen screen controls.")
    ref = out / f"{stage}-reference.json"
    if not ref.is_file():
        from scripts.speclab import _check_live_gpu
        _check_live_gpu(30.0)
        partial = out / f"{stage}-reference.partial.json"
        command("corpus", "--target", TARGET, "--device", "cuda", "--dtype", "bfloat16",
                "--reference-gpu-gib", 18,
                "--prompts", "jsonl:" + str(out / f"{stage}-prompts.jsonl"),
                "--max-new", manifest["max_new"], "--out", partial)
        partial.replace(ref)
    meta, cases = corpus.load_corpus(ref)
    if (meta["target_model"] != TARGET or meta["temperature"] != 0
            or [c.case_id for c in cases] != manifest[stage] or any(not c.ref_ids for c in cases)):
        raise ValueError(f"reference corpus does not match the frozen {stage}")
    arms = ARMS if stage == "screen" else {k: ARMS[k] for k in ("M05", "M20", "rolling")}
    arms = arms | {best: winner, m20_control: candidates[m20_control]}
    attempts, requests = paired_stage(out, store, stage, ref, list(arms.values()),
                                      len(cases), manifest, Path(selection["run"]) / "warm-cost.json")
    rows = {k: requests[v] for k, v in arms.items()}
    comparisons = {k: compare_requests(r, rows["M05"], seed=29) for k, r in rows.items() if k != "M05"}
    primary, rolling = comparisons[best], comparisons["rolling"]
    expected = set(manifest[stage])
    complete = all(set(r["paired_cases"]) == expected for r in (primary, rolling))
    exact = all(r["exact_on_paired_requests"] for r in (primary, rolling))
    audit = [row for path in attempts
             for row in json.loads((path / "live_summary.json").read_text())["same_prefix_audit"]]
    errors = any(r["verifier_errors"] for r in comparisons.values()) or any(
        r["plain_gap_to_tree_token"] > 0.5 for r in audit)
    beats_rolling = bool(rolling["latency_reduction_ci95"] and rolling["latency_reduction_ci95"][0] > 0)
    passes = bool(complete and not errors and primary["passes_latency_gate"] and beats_rolling)
    m20 = comparisons["M20"]
    m20_complete = set(m20["paired_cases"]) == expected
    m20_ci = m20["latency_reduction_ci95"]
    frozen_vs_control = compare_requests(rows[m20_control], rows["M20"], seed=29)
    all_pairs = complete and m20_complete and set(frozen_vs_control["paired_cases"]) == expected
    valid = all_pairs and not errors
    m20_passes = bool(valid and frozen_vs_control["passes_latency_gate"])
    report = {"selected_control": best, "m20_control": m20_control,
              "m20_vs_control": frozen_vs_control, "comparisons": comparisons, "same_prefix_audit": audit,
              f"{stage}_attempts": [str(path) for path in attempts],
              "all_primary_pairs": complete, "exact_on_primary_pairs": exact,
              "verifier_errors": errors, "needs_paired_reruns": not all_pairs,
              "m05_beats_m20": bool(m20_complete and not errors and m20_ci and m20_ci[0] > 0),
              "all_m20_pairs": m20_complete}
    if stage == "screen":
        report["advance"] = passes
        report["m20_vs_cost"] = compare_requests(rows["cost"], rows["M20"], seed=29)
        candidate = None
        if valid and passes:
            candidate = "M05"
        elif m20_passes:
            candidate = "M20"
        report["confirmation_candidate"] = candidate
    else:
        candidate = screened["confirmation_candidate"]
        report["confirmation_candidate"] = candidate
        report["qwen_greedy_confirmed"] = bool(valid and (passes if candidate == "M05" else m20_passes))
    result_path = out / f"{stage}-result.json"
    freeze(result_path, json.dumps(report, indent=2) + "\n")
    print(f"Confirmation candidate: {report['confirmation_candidate']}. See {result_path}")
    return 0

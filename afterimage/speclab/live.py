"""Mode L (live): speculative decoding with real tree verification on the streamed target.

One target pass runs over ``committed text + tree tokens`` with a 4D mask in which
every tree token sees the whole committed text and its own ancestors, and position
ids ``prefix_len + depth - 1``. The pass returns the target's distribution after the
committed text (which decides the first new token) and after every tree node (which
decides acceptance below it). No KV cache: the committed text is recomputed every
pass, which is exactly what the H19 sweep timed, so measured live time and the
H19-based cost model describe the same pass. On a weight-streamed target the pass
time is dominated by streaming the weights, not by those extra positions.

Exactness is checked, not assumed: every committed token is compared with the
target's reference text (recorded with an incremental KV cache). The run stops at
the first difference and records the logit gap, as emulation does; a gap of a few
BF16 ulps is a numerical tie between two computation orders, not a verifier error.
tests/test_speclab_live.py checks the masked pass bit for bit against an in-memory
forward with the same mask (GPU) and the whole loop against greedy generation (CPU).

Each request has fresh draft caches advanced by the verifier's committed tokens.
Reference continuations are supplied separately for correctness checks.
"""
from __future__ import annotations

import json
import os
import pathlib
import random
import time

import numpy as np
import torch

from .models import choose, tree_ancestor_mask, tree_attention_mask
from .oracle import LiveModelOracle, LiveNgramOracle
from .replay import Feedback, _plan, _primary, _record
from .tree import ROOT, DraftTree

STAT_FIELDS = ("io_seconds", "decode_seconds", "compute_seconds", "h2d_seconds",
               "bytes_read", "storage_extent_bytes", "h2d_bytes")


def full_tree_mask(prefix_len: int, parents: list[int], device, dtype) -> torch.Tensor:
    """Additive mask [1, 1, N, N], N = prefix_len + len(parents): causal over the
    prefix; each tree token sees the whole prefix, its ancestors and itself."""
    N = prefix_len + len(parents)
    mask = torch.full((N, N), torch.finfo(dtype).min, dtype=dtype)
    if os.environ.get("AFTERIMAGE_FAST_VERIFY_MASK") == "0":
        causal = torch.ones(prefix_len, prefix_len, dtype=torch.bool).tril()
        mask[:prefix_len, :prefix_len].masked_fill_(causal, 0)
        if parents:
            mask[prefix_len:] = tree_attention_mask(parents, prefix_len, prefix_len, "cpu",
                                                     dtype)[0, 0]
        return mask.to(device)[None, None]

    mask[:prefix_len, :prefix_len].triu_(diagonal=1)
    if parents:
        mask[prefix_len:, :prefix_len] = 0
        mask[prefix_len:, prefix_len:].masked_fill_(tree_ancestor_mask(parents), 0)
    return mask.to(device)[None, None]


def tree_inputs(prefix: list[int], tree: DraftTree, device, dtype):
    P = len(prefix)
    ids = torch.tensor([list(prefix) + list(tree.tokens)], device=device)
    pos = torch.tensor([list(range(P)) + [P + d - 1 for d in tree.depths]], device=device)
    return ids, full_tree_mask(P, list(tree.parents), device, dtype), pos


class LiveTarget:
    """A target that verifies one tree per pass. ``forward(ids, attention_mask=,
    position_ids=)`` returns logits [1, N, vocab]; ``stats`` (optional) is an object
    with the streaming engine's counters (io/decode/compute seconds, bytes read)."""

    def __init__(self, forward, device, dtype, name: str = "target", stats=None,
                 n_layers: int | None = None):
        self.forward, self.device, self.dtype = forward, device, dtype
        self.name, self.stats, self.n_layers = name, stats, n_layers
        try:   # can the forward compute logits for the last positions only?
            import inspect
            self._keep = "logits_to_keep" in inspect.signature(forward).parameters
        except (TypeError, ValueError):
            self._keep = False
        self.passes = 0
        # called before every (untimed) pass: e.g. drop the page cache, so live passes
        # read cold as the H19 sweep did (speclab.py live --cold), or wait out a pause
        self.before_pass = None
        # called after every pass, outside the timed window; its dict joins the pass's
        # record (GPU temperature, clock, throttle reasons, memory: guard.py)
        self.after_pass = None

    @classmethod
    def from_engine(cls, engine, name: str | None = None) -> "LiveTarget":
        """The streamed engine (afterimage.runtime.streaming_engine)."""
        return cls(engine.forward_logits, torch.device(engine.device), torch.bfloat16,
                   name=name or getattr(engine, "model_id", "streamed-target"),
                   stats=engine.stats, n_layers=getattr(engine, "n_layers", None))

    @classmethod
    def from_hf(cls, model, name: str = "target") -> "LiveTarget":
        """A resident Hugging Face model (tests, and resident live runs)."""
        prm = next(model.parameters())

        def forward(ids, attention_mask=None, position_ids=None, logits_to_keep=0):
            with torch.no_grad():
                return model(input_ids=ids, attention_mask=attention_mask,
                             position_ids=position_ids, use_cache=False,
                             logits_to_keep=logits_to_keep).logits
        return cls(forward, prm.device, prm.dtype, name=name,
                   n_layers=getattr(model.config, "num_hidden_layers", None))

    def _snapshot(self) -> dict:
        if self.stats is None:
            return {}
        return {f: float(getattr(self.stats, f, 0.0) or 0.0) for f in STAT_FIELDS}

    def tree_pass(self, prefix: list[int], tree: DraftTree):
        """(root logits [vocab], node logits [n, vocab], seconds, engine counters)."""
        ids, mask, pos = tree_inputs(prefix, tree, self.device, self.dtype)
        if self.before_pass is not None:
            self.before_pass()
        before = self._snapshot()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        # only the root (last prefix position) and the tree nodes are read: computing the
        # head for the whole prefix too cost 0.6 GB at a 1,400-token prompt
        keep = {"logits_to_keep": len(tree.tokens) + 1} if self._keep else {}
        logits = self.forward(ids, attention_mask=mask, position_ids=pos, **keep)[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        seconds = time.perf_counter() - t0
        after = self._snapshot()
        self.passes += 1
        P = len(prefix)
        delta = {k: after[k] - before.get(k, 0.0) for k in after}
        if self.after_pass is not None:
            delta.update(self.after_pass() or {})
        if keep:
            return logits[0], logits[1:], seconds, delta
        return logits[P - 1], logits[P:], seconds, delta


def walk(tree: DraftTree, first: int, choice: list[int]) -> tuple[list[int], int, list[int]]:
    """Commit: the target's first token, then down the tree while the token the target
    chose is a child. Returns (committed tokens, accepted, nodes on the path)."""
    committed, path, node = [first], [], ROOT
    while True:
        child = tree.child(node, committed[-1])
        if child is None:
            return committed, len(path), path
        node = child
        path.append(node)
        committed.append(choice[node])


def warm_cost_profile(target, draft, fit_cases):
    """Measure the warm target curve on two training prefixes and time draft batches."""
    from .cost import CostProfile, monotone

    lengths = sorted(fit_cases, key=lambda c: len(c.prompt_ids))
    prefixes = [lengths[i].prompt_ids[:256] for i in (len(lengths) // 4, len(lengths) // 2)]
    grid = [1, 8, 32, 64, 128, 256, 512, 1025]
    # Use a shallow tree to include the same tree attention path as a live request.
    seconds = []
    for n in grid:
        tree = DraftTree()
        for i in range(n - 1):
            tree.add((i - 1) // 4, i % 4 + 1)
        samples = []
        for prefix in prefixes:
            target.tree_pass(prefix, tree)
            samples.extend(target.tree_pass(prefix, tree)[2] for _ in range(3))
        seconds.append(float(np.median(samples)))
    batches = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    ctx = draft.prefill(prefixes[0], len(prefixes[0]))
    return CostProfile(name="stream-measured", kind="measured", target_n=grid,
                       target_s=monotone(seconds), draft_m=batches,
                       draft_s=monotone([draft.time_pass(ctx, n) for n in batches]),
                       notes="Warm streamed target, two fit prefixes, three timed repeats per shape.")


def live_case(planner, oracles, target: LiveTarget, prompt_ids: list[int], case_id: str,
              task: str = "", max_tokens: int | None = None, temperature: float = 0.0,
              seed: int = 0, on_pass=None, follow=None, tie_gap: float = 0.5,
              eos_ids=(), *, reference=None, continue_ties: bool = True,
              fixed_tokens: bool = False, capture=None, on_mismatch=None,
              natural_eos: bool = False, output_ids: list[int] | None = None) -> list:
    """Generate ``prompt``'s answer with ``planner`` choosing every tree and ``target``
    verifying it. Oracles must be built over the reference text of the same target
    (the drafters read the committed text from them; while the run is exact, the
    committed text is the reference).

    ``follow``: an oracle factory ``f(generated) -> oracles`` over ``prompt + generated``.
    With it, a stop at a numerical tie (logit gap <= ``tie_gap``) does not end the run:
    the target's own live text is followed from there (the drafters are rebuilt over it
    after every pass) up to the same number of tokens or an end-of-text token, and those
    passes record ``exact=None`` (the reference no longer describes them). A mismatch
    that is not a tie still ends the run: that would be a verifier error."""
    online = reference is not None
    ref = reference if online else _primary(oracles).ref
    ref = ref if max_tokens is None else ref[:max_tokens]
    if natural_eos and (not online or fixed_tokens or not eos_ids or not max_tokens or max_tokens < 1):
        raise ValueError("natural EOS requires online decoding, EOS IDs and a positive cap")
    limit = max_tokens if (fixed_tokens or natural_eos) and max_tokens is not None else len(ref)
    planner.reset(case_id)
    records = []
    pos, catchup = 0, 1
    generated: list[int] = [] if output_ids is None else output_ids
    if generated:
        raise ValueError("output_ids must start empty")
    diverged = False
    while pos < limit:
        tree, ctx, planner_s = _plan(planner, oracles, pos, records, catchup, case_id, "full")
        for o in (oracles.values() if isinstance(oracles, dict) else [oracles]):
            end_tree = getattr(o, "end_tree", None)   # free the drafted tree's KV before
            if end_tree is not None:                   # the target pass needs the memory
                end_tree()
        prefix = list(prompt_ids) + generated
        root_logits, node_logits, target_s, counters = target.tree_pass(prefix, tree)
        if capture is not None:
            capture(prefix, tree)
        first = choose(root_logits, temperature, seed, pos)
        choice = (node_logits.argmax(dim=-1).tolist() if temperature <= 0 else
                  [choose(node_logits[i], temperature, seed, pos + tree.depths[i])
                   for i in range(len(tree))])
        committed, accepted, path = walk(tree, first, choice)
        committed = committed[: limit - pos]
        accepted = min(accepted, len(committed))
        ended = next((k for k, t in enumerate(committed) if t in eos_ids), None)
        if (online or diverged) and ended is not None:
            committed, accepted = committed[: ended + 1], min(accepted, ended + 1)
        notes = {k: round(v, 6) if isinstance(v, float) else v for k, v in counters.items()}
        if diverged:
            exact, replay_acc = None, None
            notes["after_tie"] = True
        else:
            known = list(ref[pos: pos + len(committed)])
            exact = committed[:len(known)] == known if known else None
            replay_acc = tree.accepted_length(ref[pos:])
        if exact is False:
            i = next(k for k, (a, b) in enumerate(zip(committed, ref[pos:])) if a != b)
            logits = root_logits if i == 0 else node_logits[path[i - 1]]
            gap = float(logits.max().float() - logits[ref[pos + i]].float())
            if not np.isfinite(gap):
                gap = None
            notes["mismatch_offset"] = i
            notes["mismatch_logit_gap"] = gap
            notes["reference_token"] = ref[pos + i]
            notes["committed_token"] = committed[i]
            if on_mismatch is not None:
                on_mismatch(prefix + committed[:i], committed[i], ref[pos + i], gap)
        notes["reference_tokens_checked"] = (notes["mismatch_offset"] + 1 if exact is False else
                                             min(len(committed), len(ref) - pos) if exact else 0)
        rec = _record(planner, case_id, task, pos, tree, ctx, planner_s, accepted=accepted,
                      committed=len(committed), mode="L", target_seconds=target_s,
                      replay_accepted=replay_acc, exact=exact)
        rec.notes.update(notes)
        records.append(rec)
        if on_pass is not None:
            on_pass(rec)
        labels = [tree.tokens[i] == (first if par == ROOT else choice[par])
                  if tree.depths[i] - 1 < limit - pos else None
                  for i, par in enumerate(tree.parents)]
        planner.observe(ctx, Feedback(pos, tree, accepted, committed, labels, "full"))
        # Keep the final committed block even if a mismatch ends this request.
        generated += committed
        if exact is False:
            tie = notes["mismatch_logit_gap"] is not None and \
                notes["mismatch_logit_gap"] <= tie_gap
            if not tie or (not continue_ties if online else follow is None):
                break
            diverged = True
        pos += len(committed)
        catchup = len(committed)
        if (online or diverged) and ended is not None:
            break
        if online:
            for oracle in oracles.values():
                oracle.commit(committed)
        elif diverged:
            for o in (oracles.values() if isinstance(oracles, dict) else [oracles]):
                o.release()
            oracles = follow(list(generated))
    return records


def summarize_live(records: list[dict], profile=None, tie_gap: float = 0.5,
                   requests=()) -> dict:
    """Per method: measured seconds per token (target + draft + planner), tokens per
    pass, exactness, and (with a cost profile) the model's prediction for the same
    passes, so live time can be checked against the cost model (PLAN.md Phase 4:
    within 15 %)."""
    from .metrics import pass_seconds
    out: dict = {}
    for r in records:
        m = out.setdefault(r["method"], {"passes": 0, "tokens": 0, "target_s": 0.0,
                                         "draft_s": 0.0, "planner_s": 0.0, "exact": True,
                                         "cases": set(), "predicted_s": 0.0, "bytes": 0.0,
                                         "tie_stops": 0, "other_mismatches": 0,
                                         "flagged_passes": 0, "reference_tokens_checked": 0})
        m["passes"] += 1
        m["flagged_passes"] += bool((r.get("notes") or {}).get("flags"))
        m["tokens"] += r["committed"]
        m["reference_tokens_checked"] += (r.get("notes") or {}).get(
            "reference_tokens_checked", r["committed"] if r["exact"] else 0)
        m["target_s"] += r["target_seconds"] or 0.0
        m["draft_s"] += r["oracle_seconds"]
        m["planner_s"] += r["planner_seconds"]
        if r["exact"] is None:          # followed the live text after a tie
            if (r.get("notes") or {}).get("after_tie"):
                m["after_tie_passes"] = m.get("after_tie_passes", 0) + 1
        else:
            m["exact"] &= bool(r["exact"])
        if r["exact"] is False:
            gap = (r.get("notes") or {}).get("mismatch_logit_gap")
            # a numerical tie between the reference's computation order (incremental
            # cache) and the pass's (full recompute), as in emulation: not a verifier error
            if gap is not None and gap <= tie_gap:
                m["tie_stops"] += 1
            else:
                m["other_mismatches"] += 1
        m["cases"].add(r["case_id"])
        m["bytes"] += (r.get("notes") or {}).get("bytes_read", 0.0)
        if profile is not None:
            m["predicted_s"] += sum(pass_seconds(r, profile))
    for request in requests:
        if request["method"] in out:
            m = out[request["method"]]
            m["request_seconds"] = m.get("request_seconds", 0.0) + request["request_seconds"]
    for m in out.values():
        total = m["target_s"] + m["draft_s"] + m["planner_s"]
        m["cases"] = len(m["cases"])
        m["s_per_token"] = total / max(m["tokens"], 1)
        if "request_seconds" in m:
            m["request_s_per_token"] = m["request_seconds"] / max(m["tokens"], 1)
        m["tokens_per_pass"] = m["tokens"] / max(m["passes"], 1)
        m["target_share"] = m["target_s"] / total if total else None
        m["gb_per_pass"] = m["bytes"] / max(m["passes"], 1) / 1e9
        if profile is not None and total:
            m["model_over_measured"] = m["predicted_s"] / total
    return out


def run_live(out_dir: pathlib.Path, target: LiveTarget, draft_lms, cases, method_specs,
             profiles: dict, temperature: float = 0.0, seeds: dict | None = None,
             max_tokens: int | None = None, ngram: bool = False, calib_cases=(),
             trace_engine=None, log=print, follow_ties: bool = True,
             eos_ids=(), fixed_tokens: bool = False, order_seed: int | None = None,
             capture_trees: bool = False, metadata: dict | None = None,
             audit_mismatches: bool = False, resume: bool = False,
             natural_eos: bool = False) -> dict:
    """Live runs of ``method_specs`` on ``cases``. ``profiles`` (name -> CostProfile)
    resolve ``@profile`` specs and give the model prediction; learned methods are fitted
    on ``calib_cases`` first (replay, no target). With ``trace_engine`` (the streamed
    engine, built with trace_events=True) the event trace of every (method, prompt)
    is saved for tree-aware placement planning (codesign.py)."""
    from .guard import conditions, ready_for_timing, spill_flags, wait_if_paused
    from .planners import make_planner
    from .run import calibrate, release, source_name, train_planners
    if natural_eos:
        if fixed_tokens or not eos_ids or not max_tokens or max_tokens < 1 or temperature != 0:
            raise ValueError("natural EOS requires greedy decoding, EOS IDs and a positive cap")
        for case in cases:
            ref = case.ref_ids[:max_tokens]
            if not ref or (len(ref) < max_tokens and ref[-1] not in eos_ids) or any(
                    token in eos_ids for token in ref[:-1]):
                raise ValueError(f"{case.case_id}: reference must end at EOS or the shared cap")
    out_dir.mkdir(parents=True, exist_ok=True)
    roots = [out_dir, out_dir.parent]  # `speclab.py pause` on the run or its campaign
    outer = target.before_pass
    instrumentation_s = 0.0

    def before():
        nonlocal instrumentation_s
        start = time.perf_counter()
        wait_if_paused(roots, log)
        if outer is not None:
            outer()
        instrumentation_s += time.perf_counter() - start

    # memory other programs hold now, with the models loaded: the baseline for an intruder
    foreign_base = conditions().get("foreign_gib")

    def after():
        nonlocal instrumentation_s
        start = time.perf_counter()
        snap = conditions()
        keep = {k: snap.get(k) for k in ("temperature_c", "sm_clock_mhz", "power_w",
                                         "throttle_reasons", "memory_used_mib", "foreign_gib")}
        flags = spill_flags(snap, foreign_base=foreign_base)
        instrumentation_s += time.perf_counter() - start
        return {"gpu": keep, **({"flags": flags} if flags else {})}
    target.before_pass, target.after_pass = before, after
    planners = [make_planner(s, profiles) for s in method_specs]
    if calib_cases:
        calib = calibrate(draft_lms[0], list(calib_cases), max_tokens)
        for p in planners:
            p.fit(calib)
        train_planners(planners, draft_lms, list(calib_cases), max_tokens, ngram, log)
    records, requests = [], []
    trace_path, request_path = out_dir / "live_traces.jsonl", out_dir / "live_requests.jsonl"
    done: set = set()
    if resume and request_path.exists():
        # keep every finished request and its passes; a request cut off mid-way (pause,
        # crash) left passes without a request line: drop them and run it again
        requests = [json.loads(line) for line in
                    request_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if any(bool(r.get("natural_eos")) != natural_eos or
               (natural_eos and (r["requested_tokens"] != max_tokens or
                                 r.get("eos_ids") != sorted(eos_ids))) for r in requests):
            raise ValueError("cannot resume with a different EOS policy or cap")
        done = {(r["method"], r["case_id"]) for r in requests}
        if trace_path.exists():
            records = [r for r in (json.loads(line) for line in trace_path.read_text(
                encoding="utf-8").splitlines() if line.strip())
                if (r["method"], r["case_id"]) in done]
        for path, rows in ((trace_path, records), (request_path, requests)):
            tmp = path.with_name(path.name + ".resume")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            os.replace(tmp, path)
        log("[live] resuming: %d finished requests kept, %d passes" % (len(requests),
                                                                        len(records)))
    mismatch_prefixes = {}
    if audit_mismatches and temperature != 0:
        raise ValueError("same-prefix greedy audit requires temperature zero")
    seeds = seeds or {}
    trace_dir = out_dir / "traces"
    rng = random.Random(order_seed)
    order = list(planners)
    if order_seed is not None:
        rng.shuffle(order)
    mode = "a" if done else "w"
    with (trace_path.open(mode, encoding="utf-8") as f,
          request_path.open(mode, encoding="utf-8") as request_file):
        for case_index, case in enumerate(cases):
            offset = case_index % len(order) if order_seed is not None and order else 0
            for planner in order[offset:] + order[:offset]:
                if getattr(planner, "training_failed", False):
                    continue
                if (planner.name, case.case_id) in done:
                    continue
                instrumentation_s = 0.0
                before_flags = []
                initially_allocated = peak_allocated_bytes = peak_reserved_bytes = None
                if target.device.type == "cuda":  # cool, unthrottled, no other load
                    cond = ready_for_timing(0.0, log=log, pause_roots=roots, idle_s=30.0,
                                            max_wait_s=6 * 3600, foreign_base=foreign_base)
                    before_flags = cond.get("flags", [])
                    if before_flags:
                        log("[live] conditions before %s %s: %s" % (
                            case.case_id, planner.name, "; ".join(before_flags)))
                    torch.cuda.reset_peak_memory_stats(target.device)
                    initially_allocated = torch.cuda.memory_allocated(target.device)
                if trace_engine is not None:
                    trace_engine.quiesce_prefetch()
                    trace_engine.reset_measurement_trace()
                t0 = time.perf_counter()
                emission_times, trees = [], []
                output_ids = [] if natural_eos or capture_trees else None
                oracles = {source_name(lm): LiveModelOracle(lm, case.prompt_ids)
                           for lm in draft_lms if planner.family != "ar"}
                if ngram or not oracles:
                    oracles["ngram"] = LiveNgramOracle(case.prompt_ids)

                def emitted(rec):
                    emission_times.append((time.perf_counter() - t0 - instrumentation_s,
                                           rec.committed))

                def capture(prefix, tree):
                    trees.append({"prefix": prefix, "tokens": list(tree.tokens),
                                  "parents": list(tree.parents)})

                def remember(prefix, chosen, expected, gap):
                    mismatch_prefixes.setdefault(tuple(prefix), []).append(
                        {"case_id": case.case_id, "method": planner.name, "tree_token": chosen,
                         "reference_token": expected, "tree_gap": gap})

                try:
                    recs = live_case(planner, oracles, target, case.prompt_ids, case.case_id,
                                     case.task, max_tokens, temperature,
                                     seeds.get(case.case_id, 0), on_pass=emitted,
                                     eos_ids=() if fixed_tokens else eos_ids,
                                     reference=case.ref_ids, continue_ties=follow_ties,
                                     fixed_tokens=fixed_tokens,
                                     natural_eos=natural_eos, output_ids=output_ids,
                                     capture=capture if capture_trees else None,
                                     on_mismatch=remember if audit_mismatches else None)
                finally:
                    release(oracles)
                elapsed = time.perf_counter() - t0
                if target.device.type == "cuda":
                    peak_allocated_bytes = torch.cuda.max_memory_allocated(target.device)
                    peak_reserved_bytes = torch.cuda.max_memory_reserved(target.device)
                if trace_engine is not None:
                    trace_dir.mkdir(exist_ok=True)
                    safe = "".join(ch if ch.isalnum() else "_" for ch in planner.name)
                    trace_engine.trace.save(trace_dir / ("%s__%s.json" % (safe, case.case_id)))
                for r in recs:
                    f.write(json.dumps(r.to_json()) + "\n")
                    records.append(r.to_json())
                tok = sum(r.committed for r in recs)
                requested = max_tokens if fixed_tokens or natural_eos else len(case.ref_ids[:max_tokens])
                flags = sorted(set(before_flags).union(
                    flag for rec in recs for flag in rec.notes.get("flags", ())))
                request = {"method": planner.name, "case_id": case.case_id, "task": case.task,
                           "requested_tokens": requested, "committed_tokens": tok,
                           "request_wall_seconds": elapsed,
                           "instrumentation_seconds": instrumentation_s,
                           "request_seconds": max(0.0, elapsed - instrumentation_s),
                           "time_to_first_token_seconds": emission_times[0][0] if recs else None,
                           "emissions": emission_times,
                           "initial_allocated_bytes": initially_allocated,
                           "peak_allocated_bytes": peak_allocated_bytes,
                           "peak_reserved_bytes": peak_reserved_bytes,
                           "peak_driver_used_mib_sampled": max(
                               (r.notes.get("gpu", {}).get("memory_used_mib") or 0 for r in recs),
                               default=0) or None,
                           "flags": flags, "complete": tok == requested,
                           "reference_tokens_checked": sum(
                               r.notes["reference_tokens_checked"] for r in recs),
                           "reference_divergences": sum(r.exact is False for r in recs),
                           "other_mismatches": sum(
                               r.exact is False and (r.notes["mismatch_logit_gap"] is None or
                                                     r.notes["mismatch_logit_gap"] > 0.5) for r in recs),
                           "bytes_read": sum(r.notes.get("bytes_read", 0) for r in recs)}
                if output_ids is not None:
                    request["generated_token_ids"] = output_ids
                    request["reference_sequence_match"] = output_ids == list(case.ref_ids[:max_tokens])
                if natural_eos:
                    reached_eos = bool(output_ids and output_ids[-1] in eos_ids)
                    request.update(natural_eos=True, eos_ids=sorted(eos_ids),
                                   complete=(reached_eos or tok == requested),
                                   end_reason="eos" if reached_eos else "cap" if tok == requested else "abort")
                if capture_trees:
                    request["trees"] = trees
                requests.append(request)
                request_file.write(json.dumps(request) + "\n")
                request_file.flush()
                f.flush()
                checked = [r for r in recs if r.exact is not None]
                log("[live] %s %s: %d tokens in %d passes, %.1f s, exact %s%s"
                    % (case.case_id, planner.name, tok, len(recs), request["request_seconds"],
                       bool(checked) and all(r.exact for r in checked),
                       "; followed the live text after a tie for %d passes"
                       % (len(recs) - len(checked)) if len(checked) < len(recs) else ""))
    # the model check needs this machine's measured stream (H19), never an assumed profile
    prof = profiles.get("stream-measured")
    summary = summarize_live(records, prof, requests=requests)
    result = {"schema_version": 2, "target": target.name, "temperature": temperature,
              "metadata": metadata or {},
              "profile": prof.name if prof else None, "methods": summary}
    if audit_mismatches:
        # Separate forwards after all timed requests. Multiple arms may reach the same prefix.
        audit = []
        for prefix, rows in mismatch_prefixes.items():
            logits, _, _, _ = target.tree_pass(list(prefix), DraftTree())
            plain = int(logits.argmax())
            top = logits.float().topk(2).values
            for row in rows:
                audit.append({**row, "prefix_tokens": len(prefix), "plain_token": plain,
                              "plain_top_two_gap": float(top[0] - top[1]),
                              "plain_gap_to_tree_token": float(logits[plain].float()
                                                               - logits[row["tree_token"]].float())})
        result["same_prefix_audit"] = audit
    (out_dir / "live_summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    lines = ["# Live runs on %s" % target.name, "",
             "| Method | Prompts | Tokens/pass | Request s/token | Pass s/token | Target share | "
             "GB/pass | Model/measured pass time | Reference agreement | Flagged passes |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for name, m in sorted(summary.items(), key=lambda kv: kv[1]["request_s_per_token"]):
        exact = ("%d mismatch(es)" % m["other_mismatches"] if m["other_mismatches"] else
                 "%d near-tie divergence(s)" % m["tie_stops"] if m["tie_stops"] else
                 "%d of %d tokens checked" % (m["reference_tokens_checked"], m["tokens"]))
        lines.append("| %s | %d | %.2f | %.3f | %.3f | %s | %.2f | %s | %s | %d of %d |" % (
            name, m["cases"], m["tokens_per_pass"], m["request_s_per_token"], m["s_per_token"],
            "%.2f" % m["target_share"] if m["target_share"] is not None else "-",
            m["gb_per_pass"],
            "%.3f" % m["model_over_measured"] if "model_over_measured" in m else "-", exact,
            m["flagged_passes"], m["passes"]))
    lines += ["", "Request time includes online draft prefill and cache updates, tree preparation, "
              "verification and token selection. Instrumentation and cache-drop time are recorded "
              "separately in live_requests.jsonl. Review completion and flags before pairing requests.",
              "", "The reference checker records the first divergence. Timing may continue along the "
              "live prefix after a near-tie (logit gap <= 0.5). Those later tokens are unchecked."]
    (out_dir / "LIVE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("wrote %s" % (out_dir / "LIVE.md"))
    return result

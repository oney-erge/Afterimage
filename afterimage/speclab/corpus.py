"""Prompt sets and target corpora.

A target corpus records, once per prompt, the target model's greedy
continuation. Every replayed method is then scored against it. The format is
compatible with scripts/run_h21_collect_target_corpus.py output (key
``corpus``), so corpora recorded on the streamed target can be reused.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import random
import urllib.request

SPEC_BENCH_URL = ("https://raw.githubusercontent.com/hemingkx/Spec-Bench/main/"
                  "data/spec_bench/question.jsonl")
MT_BENCH_CATEGORIES = {"writing", "roleplay", "reasoning", "math", "coding",
                       "extraction", "stem", "humanities"}
CACHE_DIR = pathlib.Path.home() / ".cache" / "afterimage" / "speclab"


@dataclasses.dataclass
class Prompt:
    case_id: str
    task: str
    text: str
    system: str | None = None


@dataclasses.dataclass
class Case:
    case_id: str
    task: str
    prompt_ids: list[int]
    ref_ids: list[int]


def spec_bench_prompts(per_task: int | None = None, seed: int = 0,
                       start: int | None = None, stop: int | None = None) -> list[Prompt]:
    """Spec-Bench's 480 questions (first turn), grouped into its six tasks.

    ``per_task``: a random sample of that many per task (as before). ``start``/``stop``:
    items start..stop-1 of a fixed per-task shuffle (seed 1234), so ranges such as
    0-10 (screen) and 10-30 (confirm) are disjoint by construction."""
    path = CACHE_DIR / "spec_bench_question.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(SPEC_BENCH_URL, headers={"User-Agent": "speclab/0.1"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            path.write_bytes(resp.read())
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    by_task: dict[str, list[Prompt]] = {}
    for row in rows:
        cat = row["category"]
        task = "mt_bench" if cat in MT_BENCH_CATEGORIES else cat
        by_task.setdefault(task, []).append(
            Prompt("specbench-%s" % row["question_id"], task, row["turns"][0]))
    out = []
    rng = random.Random(seed)
    for task in sorted(by_task):
        items = by_task[task]
        if start is not None:
            order = sorted(items, key=lambda p: p.case_id)
            random.Random("%s|1234" % task).shuffle(order)
            items = sorted(order[start:stop], key=lambda p: p.case_id)
        elif per_task is not None and per_task < len(items):
            items = sorted(rng.sample(items, per_task), key=lambda p: p.case_id)
        out.extend(items)
    return out


def afterimage_prompts(split: str = "paper_generation") -> list[Prompt]:
    from afterimage.bench.prompt_suite import _SYSTEM_TEXT, prompt_cases
    return [Prompt(c.id, c.semantic_bucket, c.user_text, _SYSTEM_TEXT)
            for c in prompt_cases(split)]


def load_prompts(spec: str) -> list[Prompt]:
    """``specbench``, ``specbench:N`` (N per task, random), ``specbench:A-B`` (items A..B-1
    per task of a fixed shuffle: disjoint ranges never share a prompt),
    ``afterimage:SPLIT`` or ``jsonl:PATH`` with fields id, task, prompt."""
    kind, _, arg = spec.partition(":")
    if kind == "specbench":
        if "-" in arg:
            a, b = arg.split("-", 1)
            return spec_bench_prompts(start=int(a), stop=int(b))
        return spec_bench_prompts(int(arg) if arg else None)
    if kind == "afterimage":
        return afterimage_prompts(arg or "paper_generation")
    if kind == "jsonl":
        rows = [json.loads(x) for x in pathlib.Path(arg).read_text(encoding="utf-8")
                .splitlines() if x.strip()]
        return [Prompt(str(r["id"]), r.get("task", ""), r["prompt"]) for r in rows]
    raise ValueError("unknown prompt spec %r" % spec)


def render(tokenizer, prompt: Prompt) -> list[int]:
    messages = [{"role": "user", "content": prompt.text}]
    if prompt.system:
        messages.insert(0, {"role": "system", "content": prompt.system})
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    try:
        text = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        text = tokenizer.apply_chat_template(messages, **kwargs)
    return tokenizer(text, add_special_tokens=False).input_ids


def case_seed(case_id: str, base_seed: int) -> int:
    """Stable per-prompt noise seed (independent of prompt order)."""
    digest = hashlib.sha256(("%s|%d" % (case_id, base_seed)).encode()).digest()
    return int.from_bytes(digest[:6], "little")


def collect(target_lm, tokenizer, prompts: list[Prompt], max_new_tokens: int,
            log=print, temperature: float = 0.0, base_seed: int = 0,
            checkpoint=None, batch: int = 1) -> dict:
    eos = set()
    for attr in ("eos_token_id", "pad_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int):
            eos.add(val)
    gen_cfg = getattr(target_lm.model, "generation_config", None)
    if gen_cfg is not None and gen_cfg.eos_token_id is not None:
        ids = gen_cfg.eos_token_id
        eos.update(ids if isinstance(ids, list) else [ids])
    cases = []
    if batch > 1 and temperature <= 0:
        for start in range(0, len(prompts), batch):
            if checkpoint is not None:
                checkpoint()
            group = prompts[start:start + batch]
            ids = [render(tokenizer, p) for p in group]
            refs = target_lm.greedy_batch(ids, max_new_tokens, eos)
            for j, (p, prompt_ids, ref) in enumerate(zip(group, ids, refs)):
                cases.append({"case_id": p.case_id, "task": p.task,
                              "seed": case_seed(p.case_id, base_seed),
                              "prompt_token_ids": prompt_ids, "generated_token_ids": ref})
                log("[corpus %d/%d] %s (%s): %d prompt, %d generated tokens"
                    % (start + j + 1, len(prompts), p.case_id, p.task, len(prompt_ids), len(ref)))
        return {"schema": "speclab-corpus-2", "target_model": target_lm.name,
                "decoding_mode": "greedy", "temperature": temperature, "base_seed": base_seed,
                "max_new_tokens": max_new_tokens, "reference_batch": batch, "corpus": cases}
    for i, p in enumerate(prompts):
        if checkpoint is not None:
            checkpoint()
        prompt_ids = render(tokenizer, p)
        seed = case_seed(p.case_id, base_seed)
        ref = target_lm.greedy(prompt_ids, max_new_tokens, eos, temperature=temperature,
                               seed=seed)
        cases.append({"case_id": p.case_id, "task": p.task, "seed": seed,
                      "prompt_token_ids": prompt_ids, "generated_token_ids": ref})
        log("[corpus %d/%d] %s (%s): %d prompt, %d generated tokens"
            % (i + 1, len(prompts), p.case_id, p.task, len(prompt_ids), len(ref)))
    return {"schema": "speclab-corpus-2", "target_model": target_lm.name,
            "decoding_mode": "greedy" if temperature <= 0 else "noise-coupled sampling",
            "temperature": temperature, "base_seed": base_seed,
            "max_new_tokens": max_new_tokens, "corpus": cases}


def load_corpus(path: str | pathlib.Path) -> tuple[dict, list[Case]]:
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    cases = [Case(c["case_id"], c.get("task", ""), list(c["prompt_token_ids"]),
                  list(c["generated_token_ids"])) for c in data["corpus"]]
    return data, cases


def split(cases: list[Case], calib_frac: float, seed: int = 0, *,
          preserve_order: bool = False) -> tuple[list[Case], list[Case]]:
    """Stratify by task unless a complete evaluation schedule is supplied."""
    if preserve_order:
        if calib_frac != 0:
            raise ValueError("--preserve-corpus-order requires --calib-frac 0")
        if len({c.case_id for c in cases}) != len(cases):
            raise ValueError("an ordered schedule requires unique case IDs")
        return [], list(cases)
    rng = random.Random(seed)
    by_task: dict[str, list[Case]] = {}
    for c in cases:
        by_task.setdefault(c.task, []).append(c)
    calib, evaluation = [], []
    for task in sorted(by_task):
        items = sorted(by_task[task], key=lambda c: c.case_id)
        rng.shuffle(items)
        k = int(round(calib_frac * len(items)))
        if calib_frac > 0 and k == 0 and len(items) > 1:
            k = 1
        calib += items[:k]
        evaluation += items[k:]
    return calib, evaluation

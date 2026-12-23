# Afterimage Repository Instructions

Afterimage is a lossless weight-streaming runtime and research workbench for
running supported BF16 language models under limited GPU memory. Package code
lives under `afterimage/` (a flat layout, not `src/`); tests and benchmark
evidence must distinguish measured results from projections.

For work on a paper, start with `paper/README.md` when the local manuscript
workspace is available. It lists each paper's folder and latest draft and the
rules for drafts, archives and figure code. For the speculative-decoding paper,
`paper/paper2-split-weights/PLAN.md` gives the current experiment order and
links to the evidence for each comparison. The manuscript workspace is
gitignored.

## Focused commands

Lifecycle owners and recovery are documented in `docs/STATE_MACHINES.md`.

- Lint and focused tests: use the commands documented in `README.md` and
  `pyproject.toml` for the changed subsystem.
- Native application: `./run.sh` or `.\run.ps1`
- Docker application: `./run.sh docker` or `.\run.ps1 docker`

Do not generalize model-family, CUDA, ROCm, latency, or memory claims beyond
observed evidence. Preserve locked dependencies, model caches, generated
artifacts, and unrelated worktree changes.


## Performance work and benchmarks

Timed results must measure the method, never slow code around it. Before any
timed run (benchmark, live comparison, paper number):

- Profile one step end to end (torch.profiler plus host timing) and compare
  each part with its hardware bound: bytes read / storage bandwidth, bytes
  touched / GPU memory bandwidth, FLOPs / tensor throughput. A part more than
  about 2x from its bound is an implementation problem to fix first, or to
  record with its reason.
- Common causes found in this repository: materialising dequantized weights
  before a matmul (fuse the dequantization into the matmul kernel); buffered
  reads of streamed weights (the page cache capped reads at about a third of
  the SSD; use O_DIRECT into pinned memory); per-kernel launch overhead in
  small eager steps (CUDA graphs, fused kernels); attention over masked-out
  cache slots; re-feeding work a cache could keep; planners whose candidate
  sets grow without bound.
- Apply every speed-up to all compared methods where it applies, and test it
  for equal outputs (bit-exact for verification paths, equal up to summation
  order for drafts) before timing.
- Keep a switch for each optimisation (`AFTERIMAGE_DIRECT_IO`,
  `AFTERIMAGE_DRAFT_KERNELS`, `AFTERIMAGE_GRAPH_DRAFT`) so the old path stays
  measurable.

## Git and Handoff

- Keep commits focused and use the configured repository-owner identity.
- The repository owner is the only author and contributor. Never add an
  assistant, AI tool or bot as author, committer or co-author, and never add
  co-author trailers, session links, "Generated with" lines or other tool
  attribution to commits, branches, tags, pull requests (titles, descriptions,
  comments), release notes, code comments or docs. Naming a tool the product
  integrates with is fine; crediting a tool for the work is not.


## Install and run contract

- Keep `run.bat`, `run.ps1`, `run.command`, and `run.sh` as the stable
  user entry points. They must keep the same `run`, `doctor`, `repair`,
  `docker`, `logs`, and `stop` actions where the application supports them.
- Use the `native-app-delivery` Codex skill when changing first-run setup,
  repair, Docker, or launcher behavior. That is an internal workflow name and
  must not appear in product copy or the public README.
- Keep shared install mechanics in `scripts/install-utils.ps1` and
  `scripts/install-utils.sh`. Preserve idempotent reruns, bounded transient
  retries, install locking, disk checks, user state, and `.setup/install.log`.
  These files come from the shared launcher kit: change them there, then run
  `uvx copier update --defaults -a .copier-answers.launcher-kit.yml`.
- Verify launcher changes with PowerShell parsing, `bash -n`, the focused
  delivery audit, and `docker compose config`. Do not run the full application
  test suite unless the change affects application behavior.

# lpbench

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**In plain English:** Linear programming (LP) solvers find the best way to allocate limited resources across thousands of constraints—used in logistics, energy grids, finance, and scheduling. Most published solver benchmarks simply run each solver once, trust its `"optimal"` label, and report a single average speed number. That hides two big problems: different solvers use different internal tolerances for what counts as `"optimal"`, and small changes in how you score failures or order the rows of a problem can flip which solver looks fastest.

`lpbench` is a reproducible CPU benchmark of `pip install`-able open-source LP solvers (**HiGHS**, **OR-Tools**, and **SCIP / SoPlex**) across 206 Netlib and MIPLIB 2017 LP relaxations that independently verifies every claimed optimum against exact references and puts bootstrap confidence intervals on every ranking:
- **The top three solvers are statistically tied:** `highs-dsimplex` (`0.211 s`), `ortools-glop` (`0.213 s`), and `highs-ipx` (`0.226 s`) sit within 7% of each other by shifted geometric mean, and every pairwise 95% confidence interval covers 1—their order flips depending on the test suite, shift, or failure penalty.
- **First-order PDLP solvers fail strict `1e-6` checks without tolerance headroom:** Checked at the exact requested `1e-6` tolerance, **28%–52%** of PDLP `"optimal"` claims fail independent verification (dropping to 6%–10% at `1e-5`), whereas simplex and interior-point solvers keep 10–100× tighter internal defaults and pass **0** failures.
- **Benchmark design moves rankings:** Trusting solver status, switching to Netlib only, changing the SGM shift to 10 s, or loosening verification to `1e-4` all change Holm-significant pairwise solver orderings.

<details>
<summary>Key terms (plain English)</summary>

- **Linear Programming (LP):** Finding the minimum or maximum of a linear objective subject to linear equality and inequality constraints.
- **Simplex, Interior-Point (IPX), and PDLP:** Three major algorithm families for solving LPs—simplex walks along corners of the feasible region, interior-point cuts through the middle, and PDLP uses first-order gradient-like updates.
- **Shifted Geometric Mean (SGM):** A standard benchmark average that adds a constant shift (e.g., 1 s or 10 s) before taking a geometric mean so tiny sub-millisecond problems don't dominate the ratio.
- **Independent KKT verification:** Checking a solver's returned solution directly against the original problem constraints and exact reference objective at one shared tolerance, instead of trusting the solver's `"optimal"` flag.
- **Bootstrap confidence interval & rank probability:** Resampling the benchmark instances 10,000 times to measure how uncertain each solver's average speed and `#1` ranking really are.
- **Performance profile:** A curve showing what fraction of problems each solver finishes within a given multiple of the fastest solver's time.

</details>

---

## Technical Overview

An honest, reproducible CPU benchmark of `pip install`-able open-source LP solvers: **HiGHS**
(dual simplex, IPX, PDLP, HiPDLP), **OR-Tools** (GLOP, PDLP), and **SCIP / SoPlex**, tested on
Netlib and size-capped MIPLIB 2017 LP relaxations. Every reported optimum is verified
independently against original problem data and exact reference values, and every ranking
carries bootstrap uncertainty intervals and sensitivity checks.

![Solver speed and independent verification across 206 LPs](docs/results/quick-main/sgm_and_verification.png)

## Why lpbench

Most LP benchmarks report solved counts and a single shifted geometric mean from one ordering
per instance, taking each solver's `"optimal"` status on trust. lpbench instead:

- **verifies every claimed optimum** independently on the original problem data (relative
  primal residual, dual residual, duality gap at one common tolerance) and against exact
  reference optima: Koch (2004) for all 92 Netlib LPs, and rational-arithmetic certificates
  from [certkkt](https://github.com/h-a-forster/certkkt) for 113 of 114 MIPLIB relaxations
  (three-solver consensus for the remaining one);
- **measures performance variability** across row and column permutations, separating
  algorithmic (iteration-count) variability from run-time variability and repeated-run
  machine noise;
- **quantifies uncertainty**: 10,000-resample bootstrap intervals (percentile, Bonferroni, BCa,
  and two-level) on shifted geometric means and ratios, simultaneous 95% confidence bands on
  performance profiles, bootstrap rank probabilities, and Holm-adjusted pairwise tests;
- **tests what changes the ranking**: trusting solver status, verification tolerance, SGM
  shift, failure penalty (PAR1 vs PAR2), time limit, suite, permutation, size tertile, and
  CPU vs wall time;
- **runs cleanly**: one solver thread per process, one solver family per worker process, hard
  wall-clock deadlines with kill-and-respawn, atomic per-unit checkpoints, resumable runs, and
  deterministic, byte-identical reports and figures.

**Scope:** one CPU machine, one thread per solve, pinned PyPI wheel versions. lpbench makes no
claims about GPU solvers, multi-threaded scaling, or commercial solvers.

## Quick study at a glance

206 instances (92 Netlib, 114 MIPLIB 2017 LP relaxations with `nnz <= 1e5`), 7 configs, 10 s
wall-clock limit per solve. Headline main-grid results below come from `configs/quick-main.toml`
on **`highspy 1.16.0`** with exact `certkkt` MIPLIB references (113/114 exact, 1 consensus;
1,442 solves in 11.7 min; [docs/results/quick-main/summary.md](docs/results/quick-main/summary.md)).
The earlier full `quick` study on `highspy 1.15.1` (2,388 solves, adding the `eps1e-4`,
permutation, and machine-noise blocks) stays in
[docs/results/quick/summary.md](docs/results/quick/summary.md); full write-up in
[REPORT.md](REPORT.md).

| Config | Verified at `1e-6` (of 206) | Claimed optimal, failed `1e-6` | SGM, CPU s [95% CI] | P(rank 1) |
|---|---:|---:|---|---:|
| `highs-dsimplex` | 201 | 0 | 0.211 [0.143, 0.295] | 0.475 |
| `ortools-glop` | 205 | 0 | 0.213 [0.149, 0.288] | 0.364 |
| `highs-ipx` | 206 | 0 | 0.226 [0.173, 0.285] | 0.161 |
| `scip-soplex` *(presolve off)* | 201 | 0 | 0.335 [0.243, 0.443] | 0 |
| `ortools-pdlp` | 121 | 47 | 2.45 [1.99, 2.98] | 0 |
| `highs-pdlp` | 87 | 84 | 3.53 [2.90, 4.28] | 0 |
| `highs-hipdlp` | 77 | 83 | 3.83 [3.16, 4.59] | 0 |

Key takeaways:

- **The top three cannot be ordered with confidence.** `highs-dsimplex`, `ortools-glop`, and
  `highs-ipx` sit within 7% of each other by SGM; every pairwise SGM-ratio 95% CI covers 1,
  and their ordering changes with the suite, SGM shift, failure penalty, and run.
- **Tolerance headroom explains most PDLP verification failures.** Checked at the exact
  requested tolerance `1e-6` (zero headroom), 49% (`highs-pdlp`), 52% (`highs-hipdlp`), and
  28% (`ortools-pdlp`) of `"optimal"` claims fail lpbench's check, while simplex and IPX keep
  defaults 10-100x tighter. One decade looser (`1e-5`), failure rates drop to 9%, 10%, and
  6%; nearly all pass at `1e-4`. One OR-Tools PDLP `"optimal"` answer (`x = 0` on `trento1`)
  passes the relative KKT residual check even at `1e-8` and is caught only by the reference
  objective.
- **Methodology choices move rankings.** Switching to Netlib only (`tau = 0.81`), trusting
  solver status (`tau = 0.81`), changing the SGM shift to 10 s (`tau = 0.71`), or verifying at
  `1e-4` (`tau = 0.81`) all flip Holm-significant pairwise orderings.
- **HiGHS 1.16.0 PDLP updates.** On Windows with `highspy 1.15.1`, HiGHS PDLP stopped after a
  tiny fraction of any finite `time_limit`
  ([docs/repros/highs-pdlp-time-limit.md](docs/repros/highs-pdlp-time-limit.md)); the 1.15.1
  quick study enforced that limit externally. HiGHS 1.16.0 fixes it, lpbench passes
  `time_limit` directly to the library, and HiGHS PDLP/HiPDLP `"Unknown"` (`NUMERICAL`)
  downgrades dropped from 18/13 (1.15.1) to 11/7 (1.16.0).

![Performance profiles with simultaneous 95% bootstrap bands](docs/results/quick-main/performance_profiles.png)

![Verification tolerance headroom and ranking sensitivity](docs/results/quick-main/verification_and_sensitivity.png)

> **Caveats:** these results hold for small instances (`nnz <= 1e5`) and a 10 s limit on one
> shared Windows CPU machine; they say nothing about first-order methods at large scale or on
> GPUs. Figures above can be regenerated directly from the committed `results.json` via
> `uv run python scripts/render_figures.py`.

## Install

Not on PyPI. Clone the repository and let [uv](https://docs.astral.sh/uv/) create the
environment with the pinned solver versions from `uv.lock`:

```sh
git clone https://github.com/h-a-forster/lpbench
cd lpbench
uv sync
uv run lpbench versions
```

Requires Python 3.11+ (Python 3.13 is the canonical study environment).

## Quick start

```sh
uv run lpbench fetch --config quick      # Netlib + MIPLIB from netlib.org / miplib.zib.de, checksummed
uv run lpbench prepare --config quick    # canonical LPs and MPS files in cache/
uv run lpbench reference --config quick  # optional: recompute MIPLIB consensus values
uv run lpbench exact --config quick      # optional: recompute exact certkkt references (~1 h)
uv run python scripts/run_study.py --config pilot --out runs/pilot   # ~2 min, for the projection
uv run lpbench plan --config quick --pilot runs/pilot                # unit counts, projected wall time
uv run python scripts/run_study.py --config quick --out runs/quick --pilot runs/pilot   # resumable
uv run lpbench status runs/quick
uv run lpbench report runs/quick --publish docs/results/quick
```

Instances are downloaded into `cache/` (gitignored); this repository redistributes no problem
data. Without `--pilot`, `lpbench run` budgets every unit at its hard deadline (332 min for
`quick`), refuses to start beyond the 45 min budget, and exits with status 3; pass
`--pilot runs/pilot` (or `--allow-long`). An interrupted run resumes where it stopped when you
rerun the same command, and `lpbench report` warns on incomplete runs.

Example output:

```text
$ uv run lpbench status runs/quick
quick: 2388/2388 units recorded
  NUMERICAL      57
  OPTIMAL        2139
  TIME_LIMIT     192

$ uv run lpbench report runs/quick --publish docs/results/quick
report for quick: 2388 units -> docs/results/quick
primary ranking: ortools-glop < highs-dsimplex < highs-ipx < scip-soplex < ortools-pdlp < highs-pdlp < highs-hipdlp
```

`lpbench report` writes `summary.md` (all tables), `results.json`, `units.csv` (one row per
solve), `performance_profiles.svg`, and 300 DPI figures (`performance_profiles.png`,
`sgm_and_verification.png`, `verification_and_sensitivity.png`).

## MIP claims (pilot)

A second study on the same harness records what MIP solvers claim on MIPLIB 2017 instances
(status, solution, primal and dual bound, effective tolerances read back at run time) and
classifies every claim in exact rational arithmetic: primal feasibility class against the
solver's own and MIPLIB's tolerances, exact completion of the rounded integer part, and
refutations of dual bounds by exactly feasible points (DESIGN section 13). The pilot covers
the 20 smallest benchmark instances with HiGHS and SCIP (CBC support is planned) and makes no
bug claims. Results: [docs/results/mip-pilot/summary.md](docs/results/mip-pilot/summary.md).
Because solver processes in the pilot environment received well under 1 CPU second per wall
second (DESIGN section 12, item 34), which units hit the 60 s limit says nothing about solver
speed.

```sh
uv run lpbench fetch --config quick --suite miplib
uv run lpbench mip run --config configs/mip-pilot.toml
uv run lpbench mip check runs/mip-pilot      # writes runs/mip-pilot/claims.jsonl
uv run lpbench mip report runs/mip-pilot     # E1-E4 per solver with Wilson intervals
```

## How the harness is validated

- **Verifier.** Exact values on hand-built LPs covering every row and bound type (min and max),
  randomly generated LPs built from KKT conditions, perturbation and overflow/NaN tests, and an
  evaluation floor that flags floating-point accuracy limits.
- **Instance pipeline.** Independent expander for Netlib's compressed format: all 92 files
  expand with zero checksum errors and match Koch's and the Netlib readme's nonzero counts.
  HiGHS dual simplex reproduces Koch's exact optimum to `1e-10` relative on all 92. OR-Tools
  and SCIP read lpbench's MPS files as written on all 206 quick instances (SCIP rounds one
  right-hand side of `-2.8e-14` to 0).
- **Adapters.** Every config solves the hand-built and generated LPs and passes verification.
  Infeasible and unbounded statuses map correctly, invalid options yield `CONFIG_ERROR`, time
  limits are tested, and worked-around upstream behaviours have regression tests.
- **Runner.** Tests for kill-and-resume without duplicate records, hard deadlines, crashing
  workers, seed-keyed permutation caches, and config-change detection.
- **Statistics.** Hand-computed checks for SGM, Holm, BCa ties/asymptotes, Wilcoxon direction
  under ties, and performance profiles, plus a 1,000-study bootstrap coverage test.

```sh
uv sync --group dev
uv run pytest                 # fast suite (as in CI)
uv run pytest --runslow       # plus slow checks (needs fetched instances)
uv run ruff check . && uv run ruff format --check .
```

## Documentation

- [docs/DESIGN.md](docs/DESIGN.md): scope, verification formulas, tolerance alignment,
  validation, statistics, study design, MIP claims spec (section 13), and every deviation
  from the plan (section 12).
- [REPORT.md](REPORT.md): full write-up of the quick study with intervals and limitations.
- [docs/repros/](docs/repros/highs-pdlp-time-limit.md): minimal reproductions of library
  behaviour that lpbench works around; upstream status in
  [docs/upstream/](docs/upstream/highs-pdlp-time-limit.md).
- [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md).

## Citation

See [CITATION.cff](CITATION.cff). Please also cite the solvers (HiGHS, OR-Tools, SCIP and
SoPlex), the instance collections (Netlib; MIPLIB 2017, Gleixner et al. 2021), and Koch
(2004) for the exact Netlib optima.

## Licence

MIT. See [LICENSE](LICENSE).

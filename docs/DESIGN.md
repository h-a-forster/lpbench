# lpbench design

Status: M0-M8 implemented (v0.1.0); quick study run, results in REPORT.md. Deviations from this plan are in section 12.
Every deviation made while implementing is recorded in section 12 in the same change.

## 1. Question and contribution

Public LP solver comparisons usually report a solved count and a shifted geometric mean of
run times, taking each solver's "optimal" status on trust, from one run per instance. lpbench
asks what such a comparison looks like when it is done carefully on CPU with the open-source
solvers anyone can `pip install`:

1. **Verified solves.** Does every reported optimum satisfy primal feasibility, dual
   feasibility and a small duality gap at one common tolerance, checked by independent code
   against the original problem data, and does its objective match a reference value?
2. **Variability.** How much do run times, iteration counts and outcomes change when the same
   problem is presented with its rows and columns permuted? (A study uses one seed; solver
   seeds are not varied.)
3. **Uncertainty.** What are the bootstrap intervals on shifted geometric means, ratios of
   them, and performance profiles, with instances as the sampling unit?
4. **Sensitivity.** Which analyst choices change the ranking: trusting solver status versus
   verification, the tolerance, the shift, the time limit, the failure penalty, the instance
   suite, or the permutation?

The methodology is the contribution. The headline deliverable is a reproducible report
(`REPORT.md` plus `docs/results/quick/`) with, for each solver configuration: verified-solve
counts, the number of claimed optima that fail verification, shifted geometric means with
intervals, performance profiles with confidence bands, variability measures, and a table of
which choices change the ranking. Everything is measured on one CPU machine, single-threaded.
lpbench makes no claim about GPU solvers, multi-threaded performance, or commercial solvers.

### 1.1 Scope decisions (what was cut and why)

| Item | Decision | Reason |
|---|---|---|
| GPU solvers (cuPDLP, cuOpt) | Out | No GPU on the study machine. The report must not extrapolate to GPUs. |
| Mittelmann "LPfeas" instances | Out of v0.1; optional suite later (S2) | Most instances need far more than the 45-minute budget on CPU; the redistribution terms are not stated. |
| MIPLIB 2017 "collection" (1,065 instances) | Out | The benchmark set (240) is curated and documented; a size cap keeps it tractable. |
| Kennington Netlib problems | Out | Distributed separately (ftp), larger; not needed for the headline. |
| HiGHS HiPO interior point | Out of v0.1 | The PyPI wheel of highspy 1.15.1 was built without BLAS/METIS; requesting `solver="hipo"` failed ("features are unavailable: amd, blas, metis, rcm"). The 1.16.0 wheel runs it (item 30); adding it is a design change not yet made. |
| Clarabel | Optional (S1), direct `clarabel` API only | It is a conic IPM; through cvxpy the timing would include cvxpy canonicalisation. Its tolerance semantics differ again. |
| Multi-threaded runs, memory profiling | Out | Single thread per solve is the only fair setting with 3 concurrent workers on a shared machine. |
| Presolve on/off, crossover on/off ablations | Out | Default settings, with the tolerance alignment of section 4.3, are the configurations. |
| Exact rational verification | Out | Floating-point residuals at stated tolerances (section 5); the evaluation floor is checked. |

## 2. Solvers and configurations

All installed from PyPI with wheels for Linux and Windows (checked for cp311 and cp313).
Versions are pinned exactly in `pyproject.toml`; `uv.lock` pins the rest.

| Config id | Library (PyPI, version, licence) | Algorithm | Seed control |
|---|---|---|---|
| `highs-dsimplex` | highspy 1.16.0 (MIT) | HiGHS dual revised simplex (`solver="simplex"`) | `random_seed` |
| `highs-ipx` | highspy 1.16.0 | IPX interior point with crossover (`solver="ipx"`, `run_crossover="on"`) | `random_seed` |
| `highs-pdlp` | highspy 1.16.0 | cuPDLP-C port running on CPU (`solver="pdlp"`) | none (deterministic) |
| `highs-hipdlp` | highspy 1.16.0 | HiPDLP, CPU (`solver="hipdlp"`; Halpern restarts, PID step) | none |
| `ortools-glop` | ortools 9.15.6755 (Apache-2.0) | GLOP primal/dual simplex (model_builder `Solver("glop")`) | `random_seed` |
| `ortools-pdlp` | ortools 9.15.6755 | PDLP (model_builder `Solver("pdlp")`) | none |
| `scip-soplex` | PySCIPOpt 6.3.0 (MIT); SCIP 10.0, SoPlex 8.0.2 bundled | SoPlex simplex via SCIP root LP, presolve/heuristics/separation/propagation off | `randomization/randomseedshift`, `randomization/lpseed` |

Notes recorded from probing the wheels on 2026-10-24 (re-check in M3):

- In highspy 1.15.1, `solver="ipm"` dispatched to IPX; we name `ipx` explicitly.
- `hipdlp` logs "performance may be disappointing" on CPU and, on a 2x2 LP, declared
  "Optimal" with a relative primal infeasibility of 1.05x its tolerance. This is exactly what
  the verifier exists to catch; it is a status-policy observation, not a bug claim.
- HiGHS `pdlp_optimality_tolerance` is applied to the scaled problem (HiGHS/GAMS docs), so
  unscaled residuals can exceed it. OR-Tools PDLP's default termination uses relative L2
  norms; we set `optimality_norm: OPTIMALITY_NORM_L_INF` to match our verifier's norm.
- SCIP returns duals (`getDualsolLinear`) and reduced costs (`getVarRedcost`) only with
  presolving off. This makes `scip-soplex` slower than default SCIP; the report must say so.
- Invalid options are detectable in every library (HiGHS returns `kError` from
  `setOptionValue`, OR-Tools returns `INVALID_SOLVER_PARAMETERS`, SCIP raises). Adapters must
  treat these as configuration errors, never as solver failures.
- Dual sign convention: on `min -x-y s.t. x+2y<=4, 3x+y<=6`, all three libraries return row
  duals (-0.4, -0.2) and zero reduced costs, consistent with `z = c - A^T y` (section 5.1).

## 3. Instances

### 3.1 Netlib LP (suite `netlib`)

- Source: `https://netlib.org/lp/data/<name>` (the old `www.netlib.org` URL redirects).
  Files are in Gay's compressed netlib format, which must be expanded to MPS (the reference
  expander is `emps.c`). The files carry per-line checksums.
- lpbench implements its own expander (`netlib_emps.py`) from the format as described by Gay
  (1985) and the behaviour of `emps`. `emps.c` carries no licence statement, so it is not
  copied or vendored. Validation: zero checksum errors on every file, and every instance's
  optimum reproduced (section 6.2).
- Included: the problems in `lp/data` that ship as compressed MPS, about 92 after removing
  QAP8/12/15, STOCFOR3 and TRUSS (generators or bundles, not MPS) and STANDGUB (GUB markers;
  identical to STANDATA once removed). DFL001 has no reliable published value (readme note).
- Reference objectives: the exact optimal values of Koch (2004), computed with rational
  arithmetic (open-access preprint ZIB-Report 03-05), transcribed to
  `src/lpbench/data/netlib_reference.csv` with source and page. Cross-check: each must agree
  with the netlib `readme` table to 1e-6 relative except problems the readme flags. If the
  transcription cannot be completed, the readme values are the fallback and the report says
  so. Values are facts; no problem data is committed.
- Licence: the netlib pages state no licence; problems were contributed for free
  distribution. We commit only names, sizes, checksums and reference values.
- Size: 7.8 MB in total (MAROS-R7, 0.75 MB, is the largest; see section 12, item 3).

### 3.2 MIPLIB 2017 benchmark-set LP relaxations (suite `miplib`)

- Source: `https://miplib.zib.de/WebData/instances/<name>.mps.gz`, instance list
  `https://miplib.zib.de/downloads/benchmark-v2.test` (240 instances). Sizes (rows, columns,
  nonzeros) from the benchmark table at `https://miplib.zib.de/tag_benchmark.html`.
- The LP relaxation drops integrality and keeps all bounds (binaries stay in [0, 1]).
- Size cap by nonzeros of A (from the table, before download): `quick` uses nnz <= 1e5
  (114 instances), `full` uses nnz <= 1e6 (210 instances). Counts measured from the table on
  2026-10-24.
- `scripts/build_miplib_manifest.py` produces `src/lpbench/data/miplib_benchmark.csv`
  (name, rows, cols, nnz, sha256 and bytes filled on first verified download). The HTML table
  is parsed once by that script, never at run time.
- Reference objectives: MIPLIB publishes MIP optima, not LP relaxation values. Section 6.3
  defines the exact reference and the consensus fallback.
- Licence: the MIPLIB site states no licence for the 2017 instances (only "(c) ZIB"); the
  MIPLIB 2024 call publishes new instances under CC BY-SA 4.0. Because redistribution of 2017
  instances is unclear, lpbench commits no instance data, only names, sizes, checksums and
  derived results, and tells users to download from ZIB.

### 3.3 Download policy (`download.py`)

- Only the two hosts above. HTTPS, connect/read timeouts (10 s / 60 s), 3 attempts with
  backoff, streaming to `cache/raw/<suite>/<file>.part` then atomic rename.
- A pre-download HEAD request gives `Content-Length`; the running total of bytes for a run
  must stay under `download_cap_bytes` (default 2 GB). The quick study needs well under
  100 MB; `full` is projected at a few hundred MB (the whole 240-instance benchmark zip is
  317 MB).
- SHA-256 of every file is recorded on first download in the manifest; later downloads must
  match. A mismatch is a hard error (`lpbench fetch --update-checksums` to accept a changed
  upstream file deliberately).
- `cache/` is gitignored. `lpbench fetch --suite netlib|miplib --config quick` is the only
  network entry point; `run` never downloads.

## 4. Architecture

```
src/lpbench/
  cli.py            lpbench versions | fetch | prepare | reference | plan | run | status | report
  versions.py       library versions, SCIP/SoPlex versions, platform, CPU, git SHA        [M0]
  config.py         StudyConfig from configs/*.toml; validation; config hash
  lpmodel.py        CanonicalLP (CSR/CSC arrays, bounds), from HiGHS, permute/unpermute, MPS out
  netlib_emps.py    netlib compressed format -> fixed MPS, with checksum verification
  instances.py      suites, manifests (data/*.csv), size caps, stratification
  download.py       fetch with timeouts, caps, checksums
  verify.py         residuals, dual objective, gap, pass/fail per tolerance, evaluation floor
  solvers/
    base.py         SolveRequest, SolveResult, Adapter protocol, status enum
    highs.py        highs-dsimplex | highs-ipx | highs-pdlp | highs-hipdlp
    ortools.py      ortools-glop | ortools-pdlp
    scip.py         scip-soplex
    registry.py     config id -> adapter + per-tolerance option table
  worker.py         persistent worker process: env pinning, solve, measure, verify, return
  runner.py         units, scheduling, hard timeouts, checkpoints, provenance, progress log
  reference.py      consensus reference objectives for suites without published values
  stats.py          SGM, paired bootstrap, two-level bootstrap, profiles + bands, ranks, Holm
  report.py         tables (Markdown + JSON), figures (matplotlib optional), ranking sensitivity
  data/             netlib_reference.csv, miplib_benchmark.csv (committed, small)
scripts/
  run_study.py      retry wrapper: resume-on-failure loop around `lpbench run`, scrubbed log
  build_miplib_manifest.py
configs/            pilot.toml, quick.toml, full.toml
```

Data flow: `fetch` downloads raw files. `prepare` reads each raw file with HiGHS once,
extracts a `CanonicalLP`, drops integrality, and writes, for each permutation index k, a
permuted MPS file `cache/mps/<suite>/<name>__p<k>.mps` plus `cache/canonical/<name>.npz`.
All solver configurations read the same MPS file for a given (instance, k). `run` executes
units (instance, k, config, tolerance) in persistent worker processes; each worker
un-permutes the returned solution and verifies it against the canonical LP before writing
the unit record. `report` reads only unit records and manifests.

### 4.1 Core types

```python
@dataclass(frozen=True)
class CanonicalLP:  # min c^T x + c0  s.t.  rl <= A x <= ru,  l <= x <= u
    name: str
    A: scipy.sparse.csr_matrix  # m x n, float64
    c: np.ndarray
    c0: float
    rl: np.ndarray
    ru: np.ndarray  # +-inf allowed, rl <= ru
    l: np.ndarray
    u: np.ndarray
    maximize_flipped: bool  # True if the source was a max problem (c negated)


@dataclass(frozen=True)
class SolveResult:
    status: SolverStatus  # OPTIMAL, INFEASIBLE, UNBOUNDED, TIME_LIMIT, ITER_LIMIT,
    # NUMERICAL, ERROR, KILLED, CONFIG_ERROR
    raw_status: str  # library's own status string
    objective: float | None  # as reported by the solver
    x: np.ndarray | None  # primal, in the permuted problem's variable order
    y: np.ndarray | None  # row duals, convention of section 5.1
    iterations: dict[str, int]  # simplex / ipm / pdlp / crossover counts as reported
    solve_wall_s: float  # perf_counter around the solve call only
    solve_cpu_s: float  # process CPU time around the solve call only
    solver_time_s: float | None  # library-reported time, if any
```

The unit record (JSON, one file per unit) holds the request, the `SolveResult` without the
vectors, the verification summary (section 5), the reference agreement, timings, and
provenance (versions, git SHA, config hash, platform, worker pid).

### 4.2 Execution model (`worker.py`, `runner.py`)

- At most `workers = 3` units run at once, in persistent processes (spawn context; the same
  code path on Windows and Linux). Each process loads one solver family (HiGHS, OR-Tools or
  SCIP), so a run keeps up to `workers` processes per family, idle ones blocked on their pipe
  (DESIGN 12, item 28). Before importing any solver the worker sets `OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` to 1. Every adapter sets its library's thread
  count to 1 (HiGHS `threads=1`, OR-Tools PDLP `num_threads: 1`, SCIP `lp/threads=1`).
  `solve_cpu_s > 1.2 * solve_wall_s` on any unit flags hidden threading.
- Model reading happens before the timed region; timing covers the solve call only.
- Each unit has a solver time limit `TL` (passed to the library) and a hard wall deadline
  `TL * 1.5 + 10 s` enforced by the parent. A worker past its deadline is terminated and
  respawned; the unit is recorded as `KILLED`. A worker that dies (segfault, OOM) yields
  `ERROR` with the exit code. Neither stops the run.
- Scheduling: units are ordered by descending expected cost (instance nnz, times
  `runner.FIRST_ORDER_COST` for first-order configs) so that long units start first.
- Memory: the nnz caps keep each process well under 1 GB; the worker records peak RSS when the
  platform exposes it cheaply (`resource` on POSIX; skipped on Windows).
- Checkpointing: each finished unit is written to `runs/<study>/units/<unit_id>.json` via a
  temporary file and `os.replace`. A rerun skips unit ids whose record exists and whose config
  hash matches. `runs/<study>/progress.log` gets one line per unit (done/total, rate, ETA).
  `runs/<study>/manifest.json` stores the config, its hash, versions and a history of starts.
- `scripts/run_study.py` wraps `lpbench run` in a loop of up to 3 attempts that resumes after
  any failure, and writes `runs/<study>/wrapper.log` with local paths scrubbed.
- `lpbench plan --config quick` prints the unit count, the worst-case wall bound
  (sum of hard deadlines / workers) and, once a pilot exists, the projected wall time. `run`
  refuses a config whose projection exceeds 45 minutes unless `--allow-long` is given.

### 4.3 Tolerance alignment

A run requests accuracy epsilon (1e-6 by default). The rule: first-order configs have their
optimality tolerance set to epsilon (it defines the run). Simplex, IPM and SCIP configs keep
their defaults, except that a feasibility or optimality tolerance looser than epsilon is
tightened to epsilon. All configs get threads=1 and the time limit. The exact options per config and epsilon are built by
the adapters (`solvers/registry.py` lists them), recorded in every unit, and copied verbatim
from the records into the report.

| Config | Options at epsilon = 1e-6 (beyond threads, time limit) |
|---|---|
| highs-dsimplex | defaults (`primal/dual_feasibility_tolerance` 1e-7 are already tighter) |
| highs-ipx | defaults (`ipm_optimality_tolerance` 1e-8, crossover on) |
| highs-pdlp, highs-hipdlp | `kkt_tolerance = 1e-6` (library default 1e-7; see section 12, item 6) |
| ortools-glop | defaults (`primal/dual_feasibility_tolerance` 1e-8), `random_seed` |
| ortools-pdlp | `eps_optimal_absolute = eps_optimal_relative = 1e-6`, `optimality_norm: L_INF` |
| scip-soplex | defaults (`numerics/feastol` 1e-6, `dualfeastol` 1e-7); at 1e-8 both set to 1e-8; presolving, heuristics, separation, propagation and symmetry handling off (section 12, item 12) |

Solvers define tolerances differently (absolute or relative, scaled or unscaled, L2 or
L-infinity). A solver can therefore stop at its own epsilon and still fail ours. That is a
measured fact about "optimal" statuses, not evidence of a bug; the report labels it so.

## 5. Verification (`verify.py`)

### 5.1 Conventions

Canonical problem: minimise `c^T x + c0` subject to `rl <= A x <= ru`, `l <= x <= u`, with
infinite bounds allowed. A maximisation source is converted by negating c and c0 (and the
reported objective is converted back for display only).

Duals: `y` in R^m with the sign convention `z = c - A^T y`. At an optimum of a minimisation
problem, `y_i > 0` only if `rl_i` is finite (row at its lower bound), `y_i < 0` only if `ru_i`
is finite; likewise `z_j > 0` only if `l_j` is finite and `z_j < 0` only if `u_j` is finite.
Adapters map library output to this convention; adapter tests fix it on hand-built LPs with
every row and bound type, for minimisation and maximisation sources.

lpbench computes `z` itself from `y`; solver-reported reduced costs are only compared with it
(a diagnostic, not part of the pass rule).

### 5.2 Quantities

With `||.||` the infinity norm over finite entries and `[t]_+ = max(t, 0)`:

- Primal residual: `r_P = max( ||[rl - Ax]_+||, ||[Ax - ru]_+||, ||[l - x]_+||, ||[x - u]_+|| )`.
- Dual residual (infeasible parts of y and z): `r_D = max( ||y_i^+ : rl_i = -inf||,
  ||y_i^- : ru_i = +inf||, ||z_j^+ : l_j = -inf||, ||z_j^- : u_j = +inf|| )`, where
  `t^+ = [t]_+` and `t^- = [-t]_+`.
- Primal objective: `P = c^T x + c0`.
- Dual objective: `D = c0 + sum_i (y_i^+ rl_i - y_i^- ru_i) + sum_j (z_j^+ l_j - z_j^- u_j)`,
  summing only terms whose bound is finite (the infeasible parts are already in r_D).
- Scale terms: `b_scale = 1 + max(||rl||, ||ru||, ||l||, ||u||)` over finite entries,
  `c_scale = 1 + ||c||`.

A solution passes at tolerance epsilon if all three hold:

```
r_P <= eps * b_scale
r_D <= eps * c_scale
|P - D| <= eps * (1 + |P| + |D|)
```

This has the shape of PDLP's relative termination criteria (Applegate et al., 2021) in the
L-infinity norm, but it is looser on the primal side: PDLP scales the primal residual by the
constraint bounds only, while `b_scale` also includes the variable bounds `l` and `u`. On the
206 quick-study instances `b_scale` is more than 10x the row-only scale on 33 and more than
1000x on 18 (big-M bounds: `mas74`/`mas76` 1e12 against 1.6e5, `GROW7/15/22` 1.1e6 against
1). Because the scale is one infinity norm, a single large bound also loosens the test for
every other row: on `trento1` (one rhs of 1e10, the rest at most 1608) `x = 0, y = 0` violates
rows by 15 and still passes at 1e-8; only the reference objective rejects it. The pass rule is
kept as preregistered; every record also carries two stricter primal measures as
diagnostics, `rel_primal_rows` (row-only scale, as PDLP) and `rel_primal_comp`
(componentwise, `max_i viol_i / (1 + |bound_i|)`), and the report counts the verified solves
that fail them (DESIGN 12, item 18). It is reported at epsilon in {1e-4, 1e-6, 1e-8} for every unit regardless
of the requested accuracy; the primary class equals the requested epsilon.

Reference agreement: `|P - P_ref| <= eps_obj * (1 + |P_ref|)` with `eps_obj = eps`.

**Verified solve** = solver status OPTIMAL and passes at epsilon and agrees with the
reference (when a reference exists). Status OPTIMAL but failing either check is a
**claimed-but-unverified** solve and counts as a failure in every performance metric.

### 5.3 Evaluation floor

Residuals are computed in float64 with scipy sparse products. The evaluation error of
`A x` is bounded by about `gamma_k * (|A| |x|)_i` with `gamma_k ~ k * 2^-53` for row length k.
`verify.py` reports `floor_P = max_i k_i * 2^-53 * (|A| |x|)_i / b_scale`; a unit whose floor
exceeds `eps / 10` is flagged `floor_limited` and listed separately, never silently passed or
failed. Same for the dual side with `|A^T| |y|`.

### 5.4 Status handling

INFEASIBLE / UNBOUNDED claims are not certified in v0.1 (no Farkas ray check). An instance is
dropped from performance metrics only if every configuration that finishes agrees it is
infeasible or unbounded; any disagreement is reported as a finding to investigate.

## 6. Validation strategy (how we know the harness is right)

### 6.1 Verifier

- Hand-built LPs with known primal-dual optima covering: <=, >=, =, ranged and free rows;
  lower, upper, boxed, fixed and free variables; c0 != 0; a maximisation source.
- Perturbation tests: shifting x by delta along a violated direction raises r_P by delta;
  flipping one dual sign raises r_D; scaling y moves the gap; pass/fail switches exactly at
  the thresholds.
- Property test: for random feasible bounded LPs solved by two different libraries, both
  pass at 1e-6 and agree on P to 1e-6 relative.

### 6.2 Instance pipeline

- `netlib_emps.py`: every file expands with zero checksum errors; the expanded MPS of AFIRO
  matches a recorded SHA-256 and hand-checked dimensions (no netlib data is committed); MPS round trip through HiGHS preserves
  dimensions and nonzeros given in the readme table (readme counts include the cost row).
- Every Netlib instance solved by `highs-dsimplex` at default tolerances must match the
  reference to 1e-6 relative; failures are investigated before any benchmark number is
  reported (the cause is either our expander, the MPS reading, or a flagged problem).
- Parser cross-check: for each quick-study instance, the models OR-Tools and SCIP read from
  our MPS match the canonical LP's dimensions, bounds and matrix to 1e-12 relative (slow
  test over the 206 instances, fast test over synthetic LPs). One difference: SCIP reads
  the right-hand side -2.8e-14 of `timtab1` row 31 as 0.
- Permutation correctness: a harness test solves a permuted LP and compares the objective
  with k = 0, and the permutation block is the check at scale: `highs-dsimplex`, `highs-ipx`
  and `ortools-glop` verify all 30 subset instances against the reference in every
  permutation, `scip-soplex` 29 (it times out on PILOT87 in every order).

### 6.3 Reference objectives for MIPLIB relaxations: exact, else consensus

**Exact (since 2026-11-13, item 31).** `lpbench exact --config quick` computes, for every
instance of the config (Netlib and MIPLIB), the exact optimum of the LP the solvers receive:
each float of the canonical model is read as the rational it denotes. HiGHS dual simplex
(tolerances 1e-9) only proposes a basis. `src/lpbench/exact.py` solves the basis systems in
rational arithmetic (certkkt's iterative refinement with rational reconstruction, else exact
elimination), and when the float basis is optimal only within tolerance it pivots in exact
arithmetic (a cost-shifted dual simplex to primal feasibility, then the primal simplex, both
with the smallest-index rule) until the basis is exactly optimal. certkkt (pinned git
dependency) then certifies the primal-dual pair exactly; only a certificate of level
`optimal` (or `bounded` with relative width at most 1e-12) becomes a reference. If the exact
work fails (600 s budget per instance, 200 pivots), certkkt's repairs run on the float pair
and the level reached is recorded. Results are committed in
`src/lpbench/data/exact_reference.csv` with the rigorous bounds, the exact pivots and the
relative difference from the previous reference (Koch 2004 for Netlib, consensus for
MIPLIB). MIPLIB instances use the exact value where there is one; Netlib keeps Koch's
values, which the exact values confirm (a test requires agreement to 1e-9 relative).

**Consensus (fallback).**

`lpbench reference --config quick` runs, for the miplib suite, the three independent simplex implementations
(`highs-dsimplex`, `ortools-glop`, `scip-soplex`) on the identity ordering at epsilon = 1e-9
with a time limit of 60 s, as its own checkpointed run (same runner, budget under 15 minutes
wall for the quick suite; results committed as `src/lpbench/data/miplib_reference.csv`).
An instance gets a reference value if at least two of them return
OPTIMAL solutions that pass verification at 1e-8 and agree with each other to 1e-8 relative
(feasibility tolerances are tightened to 1e-9 for this pass);
the reference is their mean, and the record lists which configs agreed. Instances without a
consensus keep the KKT check only, and the report counts them. The KKT certificate is the
primary oracle: a primal-feasible x and dual-feasible (y, z) with a small gap bound the
optimum from both sides regardless of which solver produced them. The consensus value is a
secondary check, and its partial circularity (it uses benchmarked libraries) is stated.
The exact reference removes that circularity where it exists; the consensus remains the
reference only for instances without an exact certificate.

### 6.4 Adapters

1. On every hand-built LP, each config returns a solution that passes at 1e-6 with the right
   objective, duals in the section 5.1 convention.
2. On small infeasible and unbounded LPs, statuses map correctly.
3. A time limit of 0.5 s on an instance that needs longer returns TIME_LIMIT within the hard
   deadline (one slow test per library).
4. Invalid options produce CONFIG_ERROR.
5. **Bug-claim protocol.** Before the report attributes a failure to a solver: a minimal
   standalone script that calls the library directly (no lpbench code) reproduces it on the
   original downloaded file; the same instance passes with another library through the same
   adapter path; and the residuals are recomputed by an independent short script. Only then
   is it called a solver issue, with versions, and it goes in `docs/repros/`.

### 6.5 Statistics

- `stats.py` functions are tested against hand-computed values (SGM with shift, profile
  step functions, Holm adjustment on a textbook example).
- Bootstrap coverage check (slow test): on synthetic paired log-normal run times with a known
  SGM ratio, the 95% percentile interval covers the truth in a share of 1,000 replications
  whose 99.9% Clopper-Pearson interval contains 0.95.

## 7. Statistics (`stats.py`)

Notation: instances p = 1..n, configs s, permutation replicates k = 0..K (k = 0 is the
original order). `t_{p,s,k}` is the solve time (CPU seconds; wall time as a sensitivity), set
to the penalty value for any non-verified outcome.

- **Shifted geometric mean** (Achterberg 2007; Mittelmann's benchmarks):
  `SGM_s = exp( (1/n) sum_p log(max(t_{p,s}, t_min) + sigma) ) - sigma`, with shift
  `sigma = 1 s` primary (our times are short), `sigma in {0.1, 10}` as sensitivity,
  `t_min = 0.001 s`. Penalty for failures: `TL` (PAR1) primary, `2 TL` (PAR2) sensitivity.
  With replicates, `t_{p,s}` is the geometric mean over k of `(t + sigma)`, minus sigma.
- **Solved count**: number of verified solves, with failures broken down into
  claimed-but-unverified, time limit, killed, error, other status.
- **Paired SGM ratio** `R_{A,B} = SGM_A / SGM_B` over the same instances; percentile bootstrap
  with B = 10,000 resamples of instances (BCa as a sensitivity). With replicates, a two-level
  bootstrap: resample instances, then resample replicate indices k within each instance,
  shared across configs to keep the pairing (Davison and Hinkley 1997, section 3.8, discuss
  hierarchical resampling). Resampling at both levels counts the within-instance variation
  twice and tends to be conservative; the commonly recommended scheme resamples the top
  level only. The report gives both (the top-level interval keeps each sampled instance's
  permutations), see DESIGN 12, item 21.
- **Performance profiles** (Dolan and Moré 2002): `r_{p,s} = t_{p,s} / min_s t_{p,s}`
  (r = infinity for failures), `rho_s(tau) = |{p : r_{p,s} <= tau}| / n`, on a log grid of
  tau from 1 to 1e4. Confidence bands: bootstrap instances; pointwise 95% percentile bands
  and a simultaneous 95% band from the bootstrap distribution of
  `sup_tau |rho*_s(tau) - rho_s(tau)|`. Caveat stated in the report (Gould and Scott 2016):
  profiles compare each solver with the best; they do not rank two non-best solvers, and
  adding or removing a solver can change the curves of the others.
- **Pairwise tests**: Wilcoxon signed-rank test on `log(t_A + sigma) - log(t_B + sigma)` per
  instance; Holm (1979) correction over the 21 pairs within each family (suite x epsilon).
  Intervals are reported unadjusted and Bonferroni-adjusted.
- **Rank stability**: in each bootstrap resample rank configs by SGM; report
  `P(rank = j)` per config and `P(SGM_A < SGM_B)` per pair.
- **Variability** (Koch et al. 2011; Lodi and Tramontani 2013): per (instance, config) over
  k: geometric standard deviation of time and of iteration count, range ratio max/min, and
  status flips (verified in some k, not in others). Iteration counts are machine-independent,
  so their variability is purely algorithmic; time variability also contains machine noise.
  Machine noise is estimated separately by repeating k = 0 three times on a small set of
  instances. Time GSDs use raw CPU times and only pairs whose every time is at least
  0.5 s (32 steps of the Windows process clock; `report.GSD_MIN_TIME_S`), DESIGN 12,
  item 20.
- **What changes the ranking**: rankings by SGM under each single change from the primary
  analysis: (a) trust solver status instead of verification; (b) verify at 1e-4 or 1e-8
  instead of the requested epsilon; (c) requested epsilon 1e-4 (separate runs);
  (d) sigma in {0.1, 10}; (e) PAR2; (f) time limit TL' < TL (exact post hoc: a unit solved by
  t <= TL' is the same run); (g) suite netlib vs miplib; (h) each permutation k alone;
  (i) wall time instead of CPU time; (j) size strata. Report Kendall's tau to the primary
  ranking and whether any pairwise order with Holm-significant difference flips.

## 8. Study design

| | quick (this machine, < 45 min wall) | full (documented, not run by default) |
|---|---|---|
| Suites | netlib (~92) + miplib nnz <= 1e5 (114) | netlib + miplib nnz <= 1e6 (210) |
| Configs | 7 | 7 (+ clarabel if S1 lands) |
| Requested epsilon | 1e-6 all; 1e-4 for first-order configs on netlib | 1e-4, 1e-6, 1e-8 (first-order configs at all three; others at 1e-6 and 1e-8) |
| Permutations | k = 0 for all; k = 0..3 on a stratified subset of 30 instances | k = 0..4 for all |
| Machine-noise repeats | k = 0 x 3 on 10 listed instances of 0.7-6 s, 2 configs | k = 0 x 3 on 30 instances, all configs |
| Time limit TL | 10 s (hard deadline 25 s) | 300 s (hard deadline 460 s) |
| Workers | 3 | 3 (more on a dedicated machine; record it) |
| Bootstrap B | 10,000 | 10,000 |

Under the alignment rule of section 4.3, the simplex, IPX and SCIP configurations use the
same options at epsilon = 1e-4 and 1e-6, so their 1e-4 runs would repeat the 1e-6 runs; only
the three first-order configs are run again at 1e-4 (the simplex/IPM records are re-verified
at 1e-4 instead, and the report says so).

Unit counts (quick): 206 x 7 at 1e-6 = 1,442; netlib at 1e-4, first-order only: 92 x 3 = 276;
permutations 30 x 7 x 3 = 630; noise repeats 10 x 2 x 2 = 40. Total 2,388 units, 1,164 of
them first-order. Most simplex and IPM units take well under a second; the budget is
dominated by first-order units that hit TL. Worst case (every first-order unit runs to TL =
10 s): 11,640 CPU-s, about 65 min on 3 workers, so the worst case does not fit and the plan
relies on the pilot. M5 runs a 10% stratified sample, and `lpbench plan` projects the wall
time from it. If the projection exceeds 40 minutes, cut in this order and record each cut in
the report: permutation subset 30 -> 20 instances; netlib 1e-4 runs dropped (re-verification
only); TL 10 -> 7 s. A short TL is unfavourable to first-order methods; analysis (f) shows
how results move with TL up to the limit used, and `full` uses TL = 300 s.

Commands:

```sh
uv run lpbench fetch --config quick
uv run lpbench prepare --config quick
uv run lpbench reference --config quick          # MIPLIB consensus values (cached)
uv run python scripts/run_study.py --config pilot --out runs/pilot
uv run lpbench plan --config quick --pilot runs/pilot
uv run python scripts/run_study.py --config quick --out runs/quick --pilot runs/pilot
uv run lpbench report runs/quick --publish docs/results/quick
# full size (many hours): resumable chunks, repeated until `lpbench status` shows all units
uv run python scripts/run_study.py --config full --out runs/full --max-units 100
```

The stratified permutation subset: 15 netlib + 15 miplib instances, chosen by a seeded draw
(seed in the config) within size tertiles, excluding instances on which no config verified
at k = 0 in the pilot. Recorded in the config, not chosen after seeing results.

## 9. Reporting rules

- State what was run: instance counts per suite after every exclusion, configs and options
  verbatim, epsilon, TL, K, seeds, library versions, machine (CPU model, cores, RAM, OS),
  worker count, total wall and CPU time, git SHA, config hash, and that the machine was
  shared with other jobs. RAM is not recorded (section 12, item 25).
- Intervals with every point estimate; Holm-adjusted p-values for pairwise claims; the
  number of comparisons.
- Claimed-but-unverified results are described as a tolerance-definition outcome unless the
  bug-claim protocol (6.4 item 5) has been completed.
- Every number in REPORT.md is generated from run records by `lpbench report`; hand-written
  text cites the generated tables.
- Results apply to these versions, these instances, this machine, single thread. No GPU,
  multi-thread or commercial-solver claims.

## 10. Milestones and done-checks

Each milestone ends with `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`
passing, AGENTS.md "Status and next steps" updated, and a commit. Time estimates assume one
developer; total about 4.5 h plus the study run.

| M | Content | Done-check | Est. |
|---|---|---|---|
| M0 | Scaffold, pinned deps, CI, docs, `lpbench versions`, solver environment tests | uv sync/pytest/ruff pass; tiny LP solved by all 7 configs through the raw libraries | done |
| M1 | `lpmodel.py`, `verify.py` | 6.1 tests pass; permute/unpermute round trip exact; floor computed | 40 min |
| M2 | `netlib_emps.py`, `instances.py`, `download.py`, manifests, `fetch`, `prepare`, Koch reference CSV | all netlib files expand with zero checksum errors; HiGHS simplex matches the reference on every included netlib instance (exceptions documented); download total printed and under cap; checksums recorded | 50 min |
| M3 | `solvers/*` adapters and registry | 6.4 items 1-4 pass for all 7 configs; 10 netlib instances verified by each simplex/IPM config | 50 min |
| M4 | `config.py`, `worker.py`, `runner.py`, `run`, `status`, `plan`, `scripts/run_study.py` | kill-and-resume test (no duplicates, no lost units); hard-deadline test with a sleeping fake adapter; crash test with a fake adapter that calls `os._exit` | 45 min |
| M5 | `reference.py`; pilot on a 10% stratified sample | consensus coverage reported; `plan` projection < 45 min for quick (apply section 8 cuts if not) | 30 min + run |
| M6 | `stats.py` | 6.5 tests (coverage check marked slow) | 40 min |
| M7 | quick study, `report.py`, figures, `docs/results/quick/` | all units recorded; zero CONFIG_ERROR; report regenerates byte-identically from the run dir | 30 min + <= 45 min run |
| M8 | REPORT.md, README results, CHANGELOG 0.1.0, any repro in `docs/repros/` | every claim traceable to a generated table; bug-claim protocol completed for any solver issue | 20 min |
| S1 | Clarabel adapter (direct API) | 6.4 items 1-4 | optional |
| S2 | Mittelmann LP suite, size-capped, licence checked | manifest + checksums; within cap | optional |

## 11. References

- Applegate, D., Díaz, M., Hinder, O., Lu, H., Lubin, M., O'Donoghue, B., Schudy, W. (2021).
  Practical large-scale linear programming using primal-dual hybrid gradient. NeurIPS 34.
  arXiv:2106.04756. (PDLP; relative termination criteria; MIPLIB 2017 LP relaxations as a
  test set.)
- Applegate, D., et al. (2025). PDLP: A practical first-order method for large-scale linear
  programming. arXiv:2501.07018.
- Lu, H., Yang, J. (2023). cuPDLP.jl: A GPU implementation of restarted primal-dual hybrid
  gradient for linear programming in Julia. arXiv:2311.12180. Lu, H., Peng, Z., Yang, J.
  (2023). cuPDLP-C. arXiv:2312.14832. Lu, H., Yang, J. (2025). arXiv:2506.02174 (survey of
  GPU first-order LP). Cited as prior art only; lpbench runs nothing on GPU.
- Huangfu, Q., Hall, J. A. J. (2018). Parallelizing the dual revised simplex method.
  Mathematical Programming Computation 10(1), 119-142. (HiGHS simplex.)
- Schork, L., Gondzio, J. (2020). Implementation of an interior point method with basis
  preconditioning. Mathematical Programming Computation 12, 603-635. (IPX.)
- Gleixner, A., et al. (2021). MIPLIB 2017: data-driven compilation of the 6th mixed-integer
  programming library. Mathematical Programming Computation 13, 443-490.
- Koch, T., et al. (2011). MIPLIB 2010. Mathematical Programming Computation 3, 103-163.
  (Performance variability.)
- Lodi, A., Tramontani, A. (2013). Performance variability in mixed-integer programming.
  INFORMS TutORials in Operations Research, 1-12.
- Gay, D. M. (1985). Electronic mail distribution of linear programming test problems.
  Mathematical Programming Society COAL Newsletter 13, 10-12. (Netlib format.)
- Koch, T. (2004). The final NETLIB-LP results. Operations Research Letters 32(2), 138-142.
  doi:10.1016/S0167-6377(03)00094-4. Preprint ZIB-Report 03-05. (Exact Netlib optima.)
- Dolan, E. D., Moré, J. J. (2002). Benchmarking optimization software with performance
  profiles. Mathematical Programming 91(2), 201-213.
- Gould, N., Scott, J. (2016). A note on performance profiles for benchmarking software.
  ACM Transactions on Mathematical Software 43(2), article 15.
- Beiranvand, V., Hare, W., Lucet, Y. (2017). Best practices for comparing optimization
  algorithms. Optimization and Engineering 18(4), 815-848.
- Achterberg, T. (2007). Constraint Integer Programming. PhD thesis, TU Berlin. (Shifted
  geometric mean.)
- Mittelmann, H. D. Benchmarks for optimization software, https://plato.asu.edu/bench.html
  (SGM-based LP benchmarks; method notes).
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian
  Journal of Statistics 6, 65-70.
- Davison, A. C., Hinkley, D. V. (1997). Bootstrap Methods and their Application. Cambridge.
- Efron, B. (1987). Better bootstrap confidence intervals. JASA 82, 171-185.

Prior-art code (none vendored): Mittelmann's benchmark scripts and logs; google-research
FirstOrderLp.jl (Apache-2.0; PDLP benchmark scripts and instance lists); perprof-py
(GPL-3.0, performance profiles; not used because of the licence, profiles are reimplemented);
benchopt (BSD-3; generic benchmark runner, no LP verification); the MIPLIB solution checker
(ZIB; MIP feasibility only).

## 12. Deviations

Recorded as they were made during implementation.

1. **(M1) Free rows and the objective constant.** Rows free on both sides are dropped when a
   CanonicalLP is extracted (they constrain nothing and have a zero dual); the count is
   recorded. The MPS files given to solvers never contain the objective constant `c0` and are
   always minimisation problems: `c0` is added back by lpbench, which avoids the
   reader-dependent sign convention of an objective-row RHS. Rows and columns are named
   `R<i>`, `C<j>` so adapters can map solutions by name.
2. **(M2) Netlib reference values exclude the objective constant.** The readme and Koch
   values are `c^T x` without the objective-row RHS constant. Only E226 has one (RHS -7.113,
   read by HiGHS as `c0 = 7.113`); the canonical reference is the published value plus `c0`.
3. **(M2) Readme discrepancies.** MAROS-R7 is served as 746,489 bytes, not the 4,812,587
   bytes the readme lists, and BOEING1's file declares 352 rows, not 351. Both pass every
   checksum line, match Koch's nonzero counts, and HiGHS reproduces Koch's optimum on both.
   The size check therefore uses Koch's constraint-matrix nonzeros (`koch_nnz`, reproduced
   for all 92 problems) and the readme's nonzeros including the cost row (also reproduced
   for all 92), not the byte counts.
4. **(M2) Checksums live in `src/lpbench/data/checksums.csv`** (suite, file, bytes, sha256)
   for both suites instead of extra columns in the MIPLIB manifest.
5. **(M2) Raw-file parsing.** MIPLIB files are decompressed and read by HiGHS (the SCIP
   wheel cannot read `.gz`); a check over all 114 quick instances found HiGHS and SCIP agree
   on every variable bound, including integer variables without explicit bounds.
6. **(M3) HiGHS PDLP tolerance option.** In highspy 1.15.1 both PDLP solvers terminate on the
   KKT tolerances (primal/dual feasibility, residual and optimality tolerances, all 1e-7 by
   default). Setting `pdlp_optimality_tolerance = 1e-4` did not loosen `pdlp` (same 1,080
   iterations on SC105 as the default) and made `hipdlp` stop with status Unknown;
   `kkt_tolerance` sets all of them and behaves as intended (720 and 520 iterations at 1e-4).
   The adapters therefore set `kkt_tolerance = eps` for `highs-pdlp` and `highs-hipdlp`.
7. **(M3) Status set.** `INF_OR_UNBD` was added to the status enum (HiGHS and SCIP report
   it). GLOP's presolve reports an unbounded LP as INFEASIBLE through MPSolver (with
   `use_preprocessing: false` it reports UNBOUNDED), so a GLOP "infeasible" is mapped to
   `INF_OR_UNBD`. Libraries that do not say why they stopped (OR-Tools) get `TIME_LIMIT` when
   the solve used at least 98% of the limit and `NUMERICAL` otherwise.
8. **(M3) OR-Tools interface.** The MPS file is read with OR-Tools' own reader
   (`model_builder`) and loaded into an MPSolver (`pywraplp`), because only MPSolver exposes
   iteration counts. Both steps are outside the timed region.
9. **(M3) SCIP duals of singleton rows.** SCIP keeps a one-variable linear constraint as a
   bound in its LP: `getDualsolLinear` returns 0 for such rows, and `getDualSolVal` attributes
   the variable's whole reduced cost to the row even when the variable's own bound is the
   active one (wrong sign on E226). The adapter splits the reduced cost itself (own bound if it
   is at least as tight as the row's implied bound on the active side, otherwise the tightest
   singleton row). Found by the verifier on a generated LP and on E226; recorded as an
   interface subtlety, not a solver bug.
10. **(M4) Worker start-up.** Each worker imports the three solver libraries before it
    reports ready, so no unit's hard deadline pays for imports (several seconds on a loaded
    machine; an OR-Tools unit was killed in a test before this change). The worst case printed
    by `plan` is the sum of all hard deadlines divided by the worker count; the projection is
    an LPT schedule of per-unit predictions from pilot records (measured unit, else the mean
    of its (config, suite, size tertile), else the config mean).
11. **(M4) Subset eligibility.** The stratified permutation and noise subsets are drawn from
    instances that have a reference value (all of netlib; MIPLIB instances with a consensus
    value), rather than from instances verified by some config in the pilot. This keeps the
    draw independent of benchmark outcomes and fixed before the run.
12. **(M5) SCIP symmetry handling off.** With presolving off, SCIP's default symmetry
    handling still adds symmetry-breaking (SST) linear constraints to a pure LP, so the LP
    it solves is not the LP we gave it and its dual vector has extra entries (bnatt400:
    6801 constraints for 5614 rows; a 6-row cyclic LP gets 6 extra). The adapter sets
    `misc/usesymmetry = 0`. Found by the reference pass, where 45 `scip-soplex` solutions had
    no usable dual; after the change all but two pass the KKT check at 1e-8. A test
    (`test_scip_symmetry_handling_is_off`) reproduces the behaviour with the option on. This
    is a default suited to MIP, not a solver bug.
13. **(M5) Reference pass outcome (first pass; see item 22).** 112 of 114 relaxations had a value
    (108 with all three configs agreeing). `dano3_3` and `dano3_5` have none: only
    `ortools-glop` finished within 60 s, so they keep no reference and are not eligible for
    the subsets (item 11); the KKT check still verifies them in the main block. On
    `nu25-pr12`, `scip-soplex` returned "optimal" with a relative duality gap of 2.4e-3 (the
    primal residual was 3.6e-15 and the primal objective equal to the other configs') at
    `feastol` 1e-9 and was excluded from the consensus by the KKT filter. This was an
    adapter bug, not SCIP behaviour (item 17).
14. **(M5) External time limit for `highs-pdlp`.** In the highspy 1.15.1 wheel on Windows,
    HiGHS PDLP (cuPDLP-C) stops with "Time limit reached" long before any finite
    `time_limit` has passed (10 s limit: stopped after 0.02 s). The pilot found it: 26 of
    30 `highs-pdlp` units "timed out" within 0.26 s. A standalone reproduction and the
    adapter-exclusion argument are in `docs/repros/highs-pdlp-time-limit.md`. The adapter
    no longer passes `time_limit` for this config. The runner kills the worker at
    `time_limit + 5 s` (`EXTERNAL_TL_GRACE_S`) and records TIME_LIMIT, and a solve that ends
    after the limit is scored TIME_LIMIT. `highs-hipdlp` is not affected and keeps the
    in-library limit. HiGHS pull request #3450 (merged 2026-10-22, released in HiGHS 1.16.0
    on 2026-11-11) fixes the cause: cuPDLP-C's clock returned milliseconds on Windows.
    **Superseded by item 30:** with highspy 1.16.0 the repro ends Optimal under every
    limit, so the workaround is gone and `highs-pdlp` keeps its in-library limit.
15. **(M7) Timer resolution on Windows.** Process CPU time advances in steps of 1/64 s
    (15.6 ms) on the study machine, although `time.get_clock_info` reports 1e-7. Effects:
    performance-profile ratios use times floored at 0.02 s (`report.PROFILE_FLOOR_S`), so
    that a 0-versus-15.6 ms difference is not an infinite or 64x ratio. The hidden-thread
    flag requires CPU > 1.2 x wall + 0.05 s on solves longer than 0.25 s. SGMs use the 1 s
    shift, which makes the steps negligible.
16. **(M7) Projection error.** The pilot-based projection for the quick study was 16.8 min.
    The run took 35.9 min. Of the 2388 units, 2155 were predicted from (config, suite,
    size tertile) means of a 20-instance pilot, and those means underweight the largest
    instances in each tertile (first 64 units: 652 s measured, 75 s predicted). The run
    still met the 45 min budget. A better predictor (nearest neighbours in nnz, arithmetic
    means) was measured later and rejected (item 23).
17. **(review) SCIP singleton-row duals.** The first quick run's adapter took
    `getDualsolLinear` only for rows with two or more entries and rebuilt every singleton
    row's dual from the variable's reduced cost. SCIP can also keep a singleton row as an LP
    row with its own dual. In MIPLIB `nu25-pr12`, column C5837 is in two identical rows
    `x >= 1` (R2260, R2287); SCIP reported the multiplier 250 on R2287 and a reduced cost
    of -0.0, so the adapter returned 0 for both rows and the dual objective came out exactly
    250 too low (relative gap 2.4e-3, primal residual 3.6e-15). The adapter now starts every
    row from `getDualsolLinear` and adds the reduced-cost split to the tightest singleton
    row only for the part SCIP moved into a bound. Regression test:
    `test_scip_duplicate_singleton_rows`. The reference pass was re-run for `scip-soplex`
    (item 22), and the quick study was re-run in full.
18. **(review) Verifier scaling.** Section 5.2 now states that `b_scale` includes variable
    bounds (looser than PDLP's row-only primal scale) and that one large bound loosens the
    test for every row (`trento1`: x = 0 passes at 1e-8). The pass rule is unchanged, as
    preregistered. Records carry `rel_primal_rows` and `rel_primal_comp`, and the report
    counts verified solves that fail them at the main epsilon. Quick study: row-only scale
    4 (`highs-pdlp`) and 3 (`highs-hipdlp`); componentwise 29, 36 and 58 (`ortools-pdlp`);
    no simplex or IPM solve fails either. The report's "largest errors" table sorts by the
    larger of the KKT measure and the reference error and shows the absolute primal
    residual, and a table breaks failures down by criterion. A componentwise pass rule is a
    candidate for the full study; changing it needs a new preregistration.
19. **(review) Harness checkpoints and caches.** A unit whose input cannot be prepared is
    no longer written as an ERROR record (such records counted as done and were never
    retried); it is logged as NOT RUN, `lpbench run` exits 5 and the wrapper does not
    retry. Older "prepare failed" records are treated as not done. Permuted MPS files are
    named `<name>__s<seed>__p<k>.mps`, because a permutation depends on (seed, name, k) and
    a cache shared by studies with different seeds silently reused the wrong permutation.
    `lpbench report` compares the records with the manifest's `units_total` and the main
    grid, and warns (stderr and a banner in `summary.md`) when a run is incomplete.
20. **(review) Variability and noise measures.** The first report computed GSDs of
    `t + 1 s`, which flattens sub-second variation to about 1.01, and its noise subset was
    mostly near the timer resolution. Time GSDs now use raw times and only (instance,
    config) pairs whose every time is at least 0.5 s; the iteration GSD is also given on the
    same instances. Blocks accept an explicit `instances` list, and the quick noise block
    lists ten instances that `highs-dsimplex` and `highs-ipx` solved in 0.7-6 s in the
    first run. The quick permutation subset has only 3-5 instances above 0.5 s per
    simplex/IPM config, so the time-variability numbers are indicative.
21. **(review) Comparisons and budgets.** (a) The requested-epsilon sensitivity (Netlib
    only) is compared with the Netlib-only primary ranking, and permutations k >= 1 with
    k = 0 on the same subset; before, both were compared with the all-instance ranking, so
    the change of instance set was attributed to epsilon or permutation. (b) A solve that
    returns after `time_limit` s of wall time is scored as TIME_LIMIT for every config.
    In-library limits are wall-clock, so only the externally limited `highs-pdlp` could
    return later (one verified unit at 10.85 s wall in the first run). CPU-time limits are
    not available in OR-Tools PDLP or HiGHS, so under contention the in-library configs get
    less than `time_limit` CPU seconds; REPORT Limitations says so. (c) Next to the
    two-level bootstrap (instances and replicates), the report gives the top-level
    bootstrap (instances only, each keeping its replicates). The citation in section 7
    could not be checked against the book; resampling both levels is the conservative
    choice.
22. **(review) Second quick run and reference re-run.** After items 17-21 the reference
    pass was re-run for `scip-soplex` (114 units, 71 s). It now agrees on `nu25-pr12` and
    `qap10`, and finished `dano3_3` and `dano3_5` in 28 s (in the first pass it was stopped
    at 59 s wall with 52 s of CPU, under load), so all 114 MIPLIB relaxations have a
    consensus value (`dano3_3`/`dano3_5`: GLOP and SCIP agree to 4e-15). The two instances
    became eligible for the subsets (item 11), which changed 7 of the 15 MIPLIB instances
    of the permutation subset. The quick study was re-run in full: 2388 units in 21.4 min
    (projection 16.9 min), one attempt. The first run's records are not published.
23. **(release) Projection error re-measured; predictor kept.** From the pilot records and
    both quick runs: LPT scheduling is accurate (the LPT makespan of the second run's
    measured unit times is 20.5 min, the run took 21.4 min). The error is in the unit
    times: the projection's 2388 predicted unit times sum to 3041 s, the second run's
    measured ones to 3694 s (1.21x) and the first run's to 5434 s (1.79x, on a busier
    machine). The nearest-neighbour predictor proposed in item 16 (arithmetic mean of the
    k pilot instances nearest in log nnz, same config, k = 1, 3, 5 or 8, with or without
    matching the suite) projects 13.9-19.2 min, no better than the tertile means
    (16.9 min), so `planning.py` is unchanged. Machine load and a 20-instance pilot limit
    the projection; the 45 min budget leaves room for the observed 1.3x.
24. **(audit, 2026-11-06) Fixes that change no published number.** The quick report
    regenerates byte-identically after all of them. (a) `verify` treats overflowing `A x`
    and `A^T y` as non-finite: a NaN compared as "no violation", so x = (1.5e308, 1.5e308) on
    `2 x0 - 2 x1 >= 5` passed. (b) `lpbench reference` refuses to write the CSV when units
    could not be run (exit 5): with an empty cache it blanked all 114 values and exited 0.
    (c) `--workers`, `--max-units` and `--bootstrap` must be at least 1: `--workers -1` hung
    in a busy loop and `--max-units -1` ran all but one unit. (d) `lpbench report` refuses a
    run without main-block units instead of failing inside the figure code, and flags
    blocks it does not analyse. (e) The variability table applies the wall-time budget of
    item 21 (b). (f) The option table comes from the unit records, not from the current
    code, so a report describes the run it was computed from. (g) Config files are
    validated strictly: unknown keys, and values no code acts on (`verify_eps`, `penalty`
    other than `par1`, the MIPLIB list, subset strata), are errors instead of being
    ignored. Config hashes are unchanged. (h) `configs/full.toml` keeps its permutations in
    a `perm` block, where the report reads them; in `main` they were recorded and never
    analysed.
25. **(audit, 2026-11-06, second pass) Report additions.** The tables gained numbers and
    lost none; every earlier number regenerates unchanged. (a) The pairwise table has the
    BCa interval that section 7 promised; `stats.py` had it, the report did not use it. The
    SGM-ratio intervals of the top three still cover 1. (b) `summary.md` gives the elapsed
    time (first start to last unit) and the CPU model, as section 9 asks. RAM is not
    recorded: the standard library has no portable way to read it. (c) In an incomplete run,
    a missing permutation unit was a time of 0 in the two-level bootstrap, against the
    report's own statement that missing units count as failures, and it zeroed the other
    permutations of that pair. It now counts as a failure at the time limit, alone. (d) A
    bad config ends with a message and exit 2 instead of a traceback, and the wrapper does
    not retry it. (e) The upstream PDLP time-limit test runs on Windows only: the cause is
    Windows-only, so it would fail on Linux with `--runslow`.
26. **(review, 2026-11-06) Tolerance headroom.** The first-order configs run at epsilon and
    are checked at epsilon (section 4.3), which gives them no headroom, while dual simplex,
    IPX and GLOP keep defaults 10-100x tighter; "half of PDLP's optimal answers fail" read as
    a comparison between them. `REPORT_EPS` and `verify_eps` gained 1e-5. Records from the
    published run have no 1e-5 verdict, so `report.verified_at` applies the worker's rule to
    the stored `max_rel` and `ref_rel_error`; that rule matches all 6609 stored verdicts at
    the other tolerances. No rerun was needed and the published run keeps its config hash,
    but the hashes of `configs/*.toml` change, so a run directory from before this change
    does not resume.
27. **(review, 2026-11-06) Timer step in the pairwise tests.** Of the verified solves in the
    main block, 48 of 200 (`highs-dsimplex`), 56 of 205 (`ortools-glop`) and 24 of 206
    (`highs-ipx`) have `solve_cpu_s` of exactly 0, and the three pairs tie on 43 to 72 of 206
    instances, so their CPU-time Wilcoxon p-values compare clock ticks. The pairwise table
    keeps the preregistered CPU-time test and adds the Holm-adjusted test on `solve_wall_s`
    for the all-instances family; `significant_pairs` still uses the CPU-time test. REPORT.md
    quotes the wall-time result for the top three. The SGM-ratio intervals are unchanged.
28. **(CI, 2026-11-06) One solver family per process.** On Linux `libortools.so.9` fails with
    an undefined HiGHS symbol (`setLocalOptionValue`) once highspy is loaded, so every worker
    died in its warm-up and no study could run; Windows was unaffected. The OR-Tools wheel
    bundles HiGHS 1.12.0 and SCIP, highspy 1.15.1 has its own HiGHS. Importing OR-Tools first
    was rejected: it was not shown to work, and it could leave highspy running the other
    HiGHS without an error. Workers now load one family, and the scheduler hands units out
    in the same order under the same limit on running units, to an idle worker of the unit's
    family. Solver options and versions are unchanged, so the published numbers stand; they
    came from Windows workers that had all three families loaded, and `worker_peak_rss_kb`
    (POSIX only, so absent from them) now counts one family.
29. **(Stats, 2026-11-07) Holm leaves NaN out of the family.** A NaN p-value now stays NaN and
    does not count toward m. Before, all-NaN came back as adjusted 0.0, so a broken test read
    as significant, and a NaN elsewhere took the largest adjusted value of the others. Inputs
    without NaN give the same result, so the published numbers stand.
30. **(2026-11-13) highspy 1.16.0.** The pin moved from 1.15.1 to 1.16.0 (HiGHS 1.16.0,
    git f3f113d), which contains HiGHS #3450. On Windows the time-limit repro
    (`docs/repros/highs-pdlp-time-limit.md`) now ends Optimal after 4960 PDLP iterations
    under limits of 10, 60 and 1000 s, as with no limit. The external limit of item 14
    (`EXTERNAL_TIME_LIMIT`, the runner's TL + 5 s kill and the adapter's late-answer rule)
    is removed; `highs-pdlp` gets `time_limit` like every other HiGHS config, and a worker
    is killed only at the hard deadline. Two behaviour changes surfaced in the adapter
    tests: on the 2x2 LP with `x0 + x1 <= 1`, `x0 + x1 >= 2`, HiGHS 1.15.1 presolve declared
    Infeasible before PDLP ran, while 1.16.0 presolve does not reduce it, so cuPDLP-C
    reports "Primal infeasible or unbounded" (INF_OR_UNBD) and HiPDLP runs to the time
    limit; and the 1.16.0 wheel runs HiPO (`solver="hipo"`), which 1.15.1 refused. The
    published quick results (`docs/results/quick/`) were produced with 1.15.1; the re-run
    under 1.16.0 has not been completed (item 33).
31. **(2026-11-13) Exact references (section 6.3).** The audit of 2026-11-12 pointed out
    that the MIPLIB references were a consensus of the solvers under test. SoPlex's exact
    mode is not available from PyPI (no SoPlex package; the PySCIPOpt 6.3.0 wheel reports
    "SCIP was compiled without exact solve support"), so certkkt, pinned to commit
    `56eacb1`, is the exact verifier and `lpbench exact` the pass. Quick instances: 113 of
    114 MIPLIB relaxations and 85 of 92 Netlib LPs certified `optimal` (median a few
    seconds; 25FV47 and GANGES needed about 330 s). Not certified: `neos-3656078-kumeu`
    (no exactly feasible basis within 200 pivots), DFL001, PILOT87 and WOOD1P (600 s
    budget). PILOT.JA, PILOTNOV, SCORPION and SIERRA are infeasible in exact arithmetic
    once their decimal data are rounded to float64: a combination of equality rows and
    fixed bounds sums to a tiny nonzero value instead of 0 (Farkas certificate, re-checked
    with `fractions.Fraction`); their Koch values, for the decimal data, stay. The 85 Netlib
    exact optima agree with Koch to at most 2.3e-14 relative. Of the 113 MIPLIB values, 60
    differ from the consensus, all by at most 3.6e-13 relative (`milo-v12-6-r2-40-1`), and
    no verdict of the quick run changes: `scripts/compare_references.py runs/quick`
    re-scores its 1141 MIPLIB records (3246 verdicts at 1e-4, 1e-5, 1e-6, 1e-8) and finds
    0 flips. The quick results are therefore unchanged; MIPLIB units of new runs carry
    `reference_source = "exact"`.
32. **(audit, 2026-11-21) Ties in the bootstrap statistics.** BCa's bias correction z0 now
    counts resamples equal to the point estimate as half (the mid-rank rule of
    `scipy.stats.bootstrap`); before, it counted only those below, which shifted z0 down
    whenever the bootstrap distribution has atoms (a symmetric case with 10 instances gave
    [0.758, 1.149] instead of an interval symmetric around 1; measured on 2026-11-21, no
    committed file produces it; `test_bca_counts_resamples_tied_with_the_point_as_half`
    asserts the symmetry). With one instance the jackknife is empty: the acceleration is now
    0 instead of NaN, which made `np.quantile` raise. Rank probabilities now split exact SGM
    ties between the tied positions; before, the first column won every tie (for example two
    configs that fail everything at the TL penalty). The percentile intervals and every point
    estimate are unaffected. `docs/results/quick/` is not regenerated: its BCa column and
    rank probabilities still come from the old code and will change when the quick study is
    re-run.
33. **(2026-12-16) Main-grid re-run on highspy 1.16.0 (`quick-main`).**
    `configs/quick-main.toml` is the quick study's main block unchanged (206 instances x 7
    configs = 1442 units, epsilon 1e-6, TL 10 s, same seed; `tests/test_runner.py` keeps it
    in step with `configs/quick.toml`). It carries the headline tables and its results are
    committed in `docs/results/quick-main/`, separate from the 1.15.1 full-quick tables in
    `docs/results/quick/` (which also hold the `eps1e-4`, `perm` and `noise` blocks). Earlier
    attempts on 2026-11-21 were discarded (a CPU-throttled environment giving 0.05 CPU s per
    wall s, and an unfinished shared-machine run). The completed run (2026-12-16, Windows 11,
    Intel64 Family 6 Model 151, 20 logical CPUs, Python 3.13.13, `highspy 1.16.0`, exact
    references for 113/114 MIPLIB instances plus 1 consensus and 92 Koch) finished all 1442
    units in 11.7 min in one attempt (0 killed, 0 errors, wall/CPU median 1.20, 90th
    percentile 1.61, max 2.50 over 394 units with > 0.5 s CPU; busy-loop check 0.95 CPU s/s).
    Primary ranking: `highs-dsimplex < ortools-glop < highs-ipx < scip-soplex < ortools-pdlp <
    highs-pdlp < highs-hipdlp`; the top three remain within 7% by SGM with all pairwise 95%
    CIs covering 1, and HiGHS PDLP/HiPDLP `NUMERICAL` ("Unknown") counts dropped from 18/13
    (1.15.1) to 11/7 (1.16.0). Timing differences against `docs/results/quick/` mix the
    version change with the change of machine.
34. **(2026-11-21) MIP claims, milestone 1 (section 13).** New package `lpbench.mip`
    and `lpbench mip run|check|report`. Shared code changed without changing LP behaviour:
    `exact.exact_optimum` is split so that `exact.certify_lp` can certify an LP whose exact
    data are given separately from the float data HiGHS solves (the MIP completion passes
    the MPS decimals); the solver registry routes `mip-*` configs to their family and the
    worker routes MIP tasks to `mip.adapters.execute`; `MipRunner` subclasses the runner
    for MIP tasks and records. The pilot runs HiGHS and SCIP only (13.8). In the pilot
    environment the solver processes got well under one CPU second per wall second (median
    per solver in the report) while a Python busy loop in the same environment got 0.97;
    the cause is not known. It changes which units reach the 60 s wall limit, not any
    exact verdict, and the report states the ratio.
35. **(2026-12-14) Statistical, verifier, permutation and reporting fixes.** (a)
    `report.significant_pairs` now checks agreement between the SGM ratio and the Wilcoxon
    signed-rank direction (`stats.wilcoxon_direction`, sign of `R+ - R-`) symmetrically
    under swapping `(a, b)`; before, checking `(ratio < 1) == (median_log_diff < 0)` treated
    `median_log_diff == 0` (common when at least half of paired solves tie at a timer step
    or time limit) as agreeing with `ratio > 1` and disagreeing with `ratio < 1`, which
    silently dropped `highs-ipx < scip-soplex` on the quick study (none of the quick
    study's sensitivity flips changed). (b) BCa quantiles in `stats.ratio_interval` saturate
    at 0 or 1 when `1 - acc * (z0 + z) <= 0` instead of crossing the asymptote and inverting
    `lo > hi`. (c) `verify._json_float` preserves NaN instead of mapping it to `-inf`, and
    `Verification.max_rel` and `floor_limited` propagate NaN conservatively instead of
    dropping it through Python `max()`. (d) `lpmodel.make_permutation` encodes the full
    UTF-8 instance name instead of truncating at 16 bytes, preserving identical permutations
    for all names up to 16 bytes while removing collisions on longer MIPLIB names (such as
    `cryptanalysiskb128n5obj14` vs `cryptanalysiskb128n5obj16`). (e) `report.py` excludes
    late (`over_limit`) answers from the verification table to match `outcomes`, renders the
    actual pair count and main epsilon dynamically in Markdown, guards empty size tertiles
    and all-dropped studies, deduplicates `reference_sources` across instances, and writes
    deterministic 300 DPI Okabe-Ito figures (`performance_profiles`, `sgm_and_verification`,
    `verification_and_sensitivity`, also re-renderable from `results.json` via
    `scripts/render_figures.py`).

## 13. MIP claims (`lpbench.mip`)

A separate study on the same harness: what MIP solvers claim about MIPLIB 2017 instances,
classified exactly. It shares the runner, the workers, the instance cache and the checksum
manifest with the LP study and changes none of its code paths or results.

### 13.1 Scope (milestone 1)

- Instances: the 20 MIPLIB 2017 benchmark instances with the fewest nonzeros
  (`configs/mip-pilot.toml`), read from the files `lpbench fetch` downloads and checks
  against `src/lpbench/data/checksums.csv`. Nothing new is fetched; no instance, solution
  or `.solu` file is committed.
- Solvers: HiGHS 1.16.0 (highspy) and SCIP 10 (PySCIPOpt 6.3.0), in-process, one thread,
  default options except the time limit (60 s wall) and the seed (0); one solver family
  per worker process (4.2). CBC 2.10.13 through `cylp==0.94.3` is planned; 13.8 records
  why it is not in this milestone.
- Not in this milestone: exact MIP solvers, VIPR certificates, MIPLIB's `solutions.zip`
  and `.solu` values. No result is called a solver bug (13.6).

### 13.2 Claims (`mip/adapters.py`)

Per (solver, instance) unit the worker records the status (OPTIMAL, INFEASIBLE,
UNBOUNDED, INF_OR_UNBD, TIME_LIMIT, OTHER), the best solution by column name in the
original space (HiGHS: the solution of the model as read; SCIP: `getBestSol()` evaluated
on the original variables), the primal bound, the dual bound (HiGHS `mip_dual_bound`,
SCIP `getDualbound()`) and the gap as reported, and the effective tolerances read back
from the solver at run time (HiGHS options such as `mip_feasibility_tolerance`; SCIP
parameters such as `numerics/feastol`). Tolerances are never hard-coded. A field the
status calls for but the solver does not provide is `null` and listed in `missing`;
nothing is derived in its place. An infeasibility claim is a dual claim of +infinity.

### 13.3 Exact data and the primal classes (`mip/mps.py`, `mip/check.py`)

The exact data are the MPS decimals read as rationals (`0.1` is 1/10). The reader follows
the conventions HiGHS 1.16 and SCIP 10 share (checked on hand-written files): an integer
column without any BOUNDS entry is binary; a negative `UP` sets only the upper bound;
`RANGES` on an `E` row extends it upward for R > 0 and downward for R < 0; the objective
row's RHS is minus the objective constant; `SC` bounds and unknown sections are errors.
Every rational of the 20 pilot instances rounds to the double HiGHS holds after reading
the same file (slow test). Every check is repeated on the float64 data the solvers
received; a verdict that differs between the two is attributed to data rounding and
listed.

The solution's doubles are read as rationals and every violation is computed exactly.
The tolerance model follows MIPLIB 2017's solution checker (`model.cpp`, re-implemented
from its description):

- rows: violation <= tol x max(1, |side|, positive part of the activity, negative part of
  the activity);
- bounds: violation <= tol x max(1, |bound|, |x_j|);
- integrality: |x_j - round(x_j)| <= tol, **absolute, not scaled**;
- tol = 1e-4 for all three (the test scripts' linear and integrality tolerance).

Primal classes: **P0** exactly feasible; **P1** violated, but within the solver's own
tolerances as that solver applies them (HiGHS: rows, bounds and integrality absolute
against `mip_feasibility_tolerance`; SCIP: rows and bounds by relative difference
violation / max(1, |activity|, |side|) against `numerics/feastol`, integrality absolute);
**P2** beyond its own, within MIPLIB's 1e-4; **P3** beyond MIPLIB's. The claimed primal
bound is compared with c'x + c0 (relative difference to max(1, |claim|), flagged above
1e-6).

### 13.4 Exact completion (`mip/complete.py`)

The integer variables are rounded to the nearest integers and fixed; a rounded value
outside its bounds, or a pure-integer point violating a row, is `infeasible` without an
LP. Otherwise the LP in the continuous variables is solved exactly with
`exact.certify_lp` (6.3; HiGHS proposes a basis on the float data, the certificate is for
the exact data) with a budget of 600 s: `feasible` with the exact objective `z_R` of the
best certified feasible point (the LP optimum when certkkt certifies optimality),
`infeasible` when an exact Farkas certificate exists (from the exact basis pivots, or from
HiGHS's dual ray read as rationals and checked exactly), `unknown` otherwise, `none` when
the unit returned no solution.

### 13.5 Witnesses and refutations (`mip/claims.py`)

All values in the minimisation sense (a maximisation instance's claims are negated on
read). The witness W of an instance is the least `z_R` over all feasible completions of
all its units, any solver. A dual claim D is refuted when D > W, with severity
s = (D - W) / max(1, |W|) in the bins s > 0, > 1e-9, > 1e-6, > 1e-4 (fixed before any
result). Without a witness or without a dual claim the refutation is unresolved.

### 13.6 Estimands and intervals

Per solver, over the units in each denominator:

- **E1** the returned solution is not exactly feasible (P1-P3); units with a solution.
- **E2** the returned solution is beyond the solver's own tolerances (P2-P3); units with
  a solution.
- **E3** the rounded solution has no exactly feasible completion; units with a solution.
- **E4** the dual claim is refuted with severity above 1e-9; units with a dual claim.

Rates carry 95% Wilson intervals (zero events: the upper bound 3.84/(n + 3.84)).
Unresolved units (completion `unknown`, no witness) are counted, never dropped: the
report gives them and the interval with every unresolved unit counted as an event. A
refutation is evidence that a claim is wrong for the exact data, not a solver bug:
nothing is called a bug before the protocol of 6.4 item 5 is complete, and this milestone
makes no bug claims. Refutations above 1e-9 are listed for follow-up.

### 13.7 Running and verifying

```sh
uv run lpbench fetch --config quick --suite miplib
uv run lpbench mip run --config configs/mip-pilot.toml   # runs/mip-pilot/units, progress.log
uv run lpbench mip check runs/mip-pilot                   # check/<unit>.json, claims.jsonl
uv run lpbench mip report runs/mip-pilot                  # report/summary.{md,json}
uv run pytest tests/test_mip.py --runslow                 # includes the reader cross-check
```

`mip run` uses lpbench's runner (persistent workers, hard deadline 1.5 x TL + 10 s, one
atomic record per unit, resume by unit id); `mip check` checkpoints one file per unit and
skips units already checked against the same record. The report also gives each solver's
median solve CPU seconds per wall second (a single-threaded solve on a free core is near
1; time limits are wall time) and a projection of the full benchmark set's wall time
(`planning.lpt_makespan`; pilot units keep their measured time, all others run to the
time limit).

### 13.8 CBC and its vetting record

`cylp==0.94.3` (links Cbc 2.10.13) was reviewed as source before installation and passed:
canonical repository `coin-or/CyLP`, tag `v0.94.3` (commit `0a8b1e0c`), PyPI history back
to earlier 0.9x releases. Its Windows wheel build downloads the Cbc release zip with
`curl` and no checksum (`pyproject.toml` lines 63-65 at the tag; coinbrew pinned to
`f624b48e`, `./coinbrew fetch Cbc@2.10.13` at lines 48-49), so the asset was checked
independently:

- Cbc release asset `Cbc-releases.2.10.13-w64-msvc17-md.zip`: 18,197,108 bytes, SHA-256
  `b9702ad7501b4249a9721984ce3c6dc8fb9b6cfb995f42d493a5bd54b8f42a74`, equal to the
  GitHub release API's `size` and `digest`.
- Wheel `cylp-0.94.3-cp313-cp313-win_amd64.whl`: 4,729,679 bytes, SHA-256
  `ba610e620f7f9e034c6d9869698c062410b708603ab25f5dbdc1e72a4376b7bc`, equal to PyPI's
  listing; no `.pth` files or executables; extension modules and one signed MSVC runtime
  DLL; no long or obfuscated lines.

CBC support is planned. cylp 0.94.3 was released on 2026-11-15, and the project adds a
dependency only once its release is at least a week old, so the pilot has two solvers and
40 units. CBC's dual bound is to be read as `bestPossibleObjValue`, which its adapter test
is to confirm before CBC claims are classified.

"""``lpbench report``: tables, figures and ranking sensitivity from a run directory.

Everything here is computed from unit records and committed manifests only, with seeded
random number generators, sorted keys and no timestamps, so the output regenerates
byte-identically from the same run directory.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import itertools
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lpbench import stats as S
from lpbench.runner import load_records

PROFILE_FLOOR_S = 0.02  # timer granularity guard for performance-profile ratios (DESIGN 12)
#: Variability and noise use raw CPU times, and only (instance, config) pairs whose every
#: time is at least this long: 32 steps of the 15.6 ms Windows process-time clock.
GSD_MIN_TIME_S = 0.5
FAIL_GROUPS = ("claimed_unverified", "TIME_LIMIT", "KILLED", "ERROR", "NUMERICAL", "other")
ANALYSED_BLOCKS = frozenset({"main", "perm", "eps1e-4", "noise"})


class ReportError(ValueError):
    """The run directory holds nothing this report can be computed from."""


# --------------------------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------------------------


@dataclass
class RunData:
    run_dir: Path
    manifest: dict[str, Any]
    records: list[dict[str, Any]]
    configs: list[str]
    time_limit: float
    seed: int

    def select(self, **kw: Any) -> list[dict[str, Any]]:
        out = []
        for r in self.records:
            if all(r.get(k) == v for k, v in kw.items()):
                out.append(r)
        return out


def load_run(run_dir: Path) -> RunData:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    h = manifest["config_hash"]
    recs = [r for r in load_records(run_dir).values() if r.get("config_hash") == h]
    recs.sort(key=lambda r: r["unit_id"])
    cfg = manifest["config"]
    return RunData(
        run_dir, manifest, recs, list(cfg["configs"]), float(cfg["time_limit_s"]), int(cfg["seed"])
    )


def completeness(run: RunData) -> dict[str, Any]:
    """Recorded units versus the units the run was started with (manifest history).

    A missing unit is scored as a failure at the time limit, and the runner does the most
    expensive units first, so a partial run is biased; the report says so prominently.
    """
    hist = run.manifest.get("history") or []
    expected = hist[-1].get("units_total") if hist else None
    main = [r for r in run.records if r["block"] == "main" and r["k"] == 0]
    insts = {r["instance"] for r in main}
    cfgs = {r["config"] for r in main} | set(run.configs)
    pairs = {(r["instance"], r["config"]) for r in main}
    return {
        "expected": expected,
        "recorded": len(run.records),
        "missing": None if expected is None else max(int(expected) - len(run.records), 0),
        "main_missing_pairs": len(insts) * len(cfgs) - len(pairs),
        "complete": expected is not None
        and len(run.records) >= int(expected)
        and len(insts) * len(cfgs) == len(pairs),
    }


def elapsed_s(run: RunData) -> float | None:
    """Wall time from the first start in the manifest to the last finished unit."""
    hist = run.manifest.get("history") or []
    ends = [r["finished_at"] for r in run.records if r.get("finished_at")]
    if not ends or not hist or not hist[0].get("started"):
        return None
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    start = dt.datetime.strptime(hist[0]["started"], fmt)
    return (dt.datetime.strptime(max(ends), fmt) - start).total_seconds()


def _rng(seed: int, *salt: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, *salt]))


def time_of(r: dict[str, Any], key: str = "solve_cpu_s") -> float:
    v = r.get(key)
    return float(v) if v is not None else math.inf


def solved_verified(eps_key: str) -> Any:
    def f(r: dict[str, Any]) -> bool:
        return r.get("status") == "OPTIMAL" and bool(r.get("verified_at", {}).get(eps_key))

    return f


def verified_at(r: dict[str, Any], eps: float) -> bool:
    """The worker's verdict at eps, or the same rule on the stored errors if it has none.

    Records written before eps joined REPORT_EPS hold no verdict for it (DESIGN 12, item 26).
    """
    stored = r.get("verified_at", {}).get(eps_key(eps))
    if stored is not None:
        return bool(stored)
    max_rel, ref_err = r.get("max_rel"), r.get("ref_rel_error")
    if not (r.get("verification") or {}).get("has_dual") or max_rel is None or max_rel > eps:
        return False
    return r.get("reference") is None or (ref_err is not None and ref_err <= eps)


def solved_trust(r: dict[str, Any]) -> bool:
    return r.get("status") == "OPTIMAL"


def eps_key(eps: float) -> str:
    return f"{eps:.0e}"


def matrix(
    recs: list[dict[str, Any]],
    instances: list[str],
    configs: list[str],
    solved_fn: Any,
    time_limit: float,
    par: int = 1,
    time_key: str = "solve_cpu_s",
    tl_prime: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(T penalised, raw times, solved) for one record per (instance, config)."""
    idx = {(r["instance"], r["config"]): r for r in recs}
    n, s = len(instances), len(configs)
    raw = np.full((n, s), np.inf)
    ok = np.zeros((n, s), dtype=bool)
    for i, inst in enumerate(instances):
        for j, c in enumerate(configs):
            r = idx.get((inst, c))
            if r is None:
                continue
            raw[i, j] = time_of(r, time_key)
            ok[i, j] = (
                bool(solved_fn(r)) and math.isfinite(raw[i, j]) and not over_limit(r, time_limit)
            )
    tl = time_limit if tl_prime is None else tl_prime
    if tl_prime is not None:
        ok &= raw <= tl_prime
    T = S.penalize(np.where(np.isfinite(raw), raw, tl), ok, tl, par)
    return T, raw, ok


def over_limit(r: dict[str, Any], time_limit: float) -> bool:
    """True if the solve took longer than the time limit in wall time.

    Every config stops on an in-library limit, which can still overshoot a little; runs
    made with highspy 1.15.1 stopped ``highs-pdlp`` externally at ``time_limit + 5 s``
    (DESIGN 12, items 14 and 30). Applying the same wall budget to every config keeps the
    budgets equal (a late answer counts as TIME_LIMIT).
    """
    w = r.get("solve_wall_s")
    return w is not None and float(w) > time_limit


def failure_group(r: dict[str, Any], eps: str, time_limit: float = math.inf) -> str | None:
    if r.get("status") == "OPTIMAL":
        if over_limit(r, time_limit):
            return "TIME_LIMIT"
        return None if r.get("verified_at", {}).get(eps) else "claimed_unverified"
    st = str(r.get("status"))
    if st in ("TIME_LIMIT", "KILLED", "ERROR", "NUMERICAL"):
        return st
    return "other"


# --------------------------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------------------------


def f3(x: float | None) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    if x == 0:
        return "0"
    if abs(x) >= 100:
        return f"{x:.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    if abs(x) >= 0.01:
        return f"{x:.3f}".rstrip("0").rstrip(".") if abs(x) < 1 else f"{x:.2f}"
    return f"{x:.1e}"


def pval(p: float) -> str:
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.4f}"


def _kv(d: dict[str, Any]) -> str:
    return ", ".join(f"{k} {v}" for k, v in d.items())


def md_table(header: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def _round(obj: Any, nd: int = 6) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return float(f"{obj:.{nd}g}")
    if isinstance(obj, dict):
        return {str(k): _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, nd) for v in obj]
    if isinstance(obj, np.ndarray):
        return _round(obj.tolist(), nd)
    if isinstance(obj, (np.floating, np.integer)):
        return _round(obj.item(), nd)
    return obj


# --------------------------------------------------------------------------------------------
# Analyses
# --------------------------------------------------------------------------------------------


def _worst_error(r: dict[str, Any]) -> float:
    """Largest of the KKT measure and the reference-objective error (inf if missing)."""
    if r.get("max_rel") is None:
        return math.inf
    vals = [r.get("max_rel"), r.get("ref_rel_error")]
    return max(float(v) for v in vals if v is not None)


def failed_criteria(r: dict[str, Any], eps: float) -> str:
    """Which criteria a claimed optimum misses at ``eps``: P(rimal), D(ual), G(ap), ref."""
    v = r.get("verification") or {}
    parts = []
    for key, label in (("rel_primal", "P"), ("rel_dual", "D"), ("rel_gap", "G")):
        val = v.get(key)
        if val is None or val > eps:
            parts.append(label)
    ref_err = r.get("ref_rel_error")
    if r.get("reference") is not None and (ref_err is None or ref_err > eps):
        parts.append("ref")
    return "+".join(parts) or "none"


def outcome_table(
    recs: list[dict[str, Any]], configs: list[str], eps: str, time_limit: float = math.inf
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for c in configs:
        rs = [r for r in recs if r["config"] == c]
        cnt: Counter[str] = Counter()
        for r in rs:
            g = failure_group(r, eps, time_limit)
            cnt[g or "verified"] += 1
        out[c] = {"units": len(rs), "verified": cnt["verified"], **{g: cnt[g] for g in FAIL_GROUPS}}
    return out


def sgm_table(
    T: np.ndarray, configs: list[str], shift: float, B: int, seed: int, salt: int
) -> dict[str, dict[str, float]]:
    out = {}
    for j, c in enumerate(configs):
        iv = S.sgm_interval(T, j, shift, B, _rng(seed, salt, j))
        out[c] = {"sgm": iv.point, "lo": iv.lo, "hi": iv.hi}
    return out


def pairwise(
    T: np.ndarray,
    configs: list[str],
    shift: float,
    B: int,
    seed: int,
    salt: int,
    T_wall: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    pairs = list(itertools.combinations(range(len(configs)), 2))
    m = len(pairs)
    res = []
    pvals = []
    for k, (a, b) in enumerate(pairs):
        med, p = S.wilcoxon_pair(T[:, a], T[:, b], shift)
        wdir = S.wilcoxon_direction(T[:, a], T[:, b], shift)
        iv = S.ratio_interval(T, a, b, shift, B, _rng(seed, salt, k))
        ivb = S.ratio_interval(T, a, b, shift, B, _rng(seed, salt, k), level=1 - 0.05 / max(m, 1))
        ivc = S.ratio_interval(T, a, b, shift, B, _rng(seed, salt, k), method="bca")
        pvals.append(p)
        res.append(
            {
                "a": configs[a],
                "b": configs[b],
                "ratio": iv.point,
                "lo": iv.lo,
                "hi": iv.hi,
                "lo_bonf": ivb.lo,
                "hi_bonf": ivb.hi,
                "lo_bca": ivc.lo,
                "hi_bca": ivc.hi,
                "median_log_diff": med,
                "wilcoxon_sign": wdir,
                "p": p,
            }
        )
    for r, ph in zip(res, S.holm(pvals), strict=True):
        r["p_holm"] = float(ph)
    if T_wall is not None:  # CPU time moves in timer steps, wall time does not (DESIGN 12, item 27)
        p_wall = [S.wilcoxon_pair(T_wall[:, a], T_wall[:, b], shift)[1] for a, b in pairs]
        for r, ph in zip(res, S.holm(p_wall), strict=True):
            r["p_holm_wall"] = float(ph)
    return res


def ranking(T: np.ndarray, configs: list[str], shift: float) -> dict[str, float]:
    return dict(zip(configs, S.ranks_by_sgm(T, shift).tolist(), strict=True))


def significant_pairs(pw: list[dict[str, Any]], alpha: float = 0.05) -> list[tuple[str, str]]:
    """Ordered pairs (faster, slower) with a Holm-significant difference.

    The Wilcoxon test is about the paired signed-rank direction and the ratio about SGMs; a
    pair counts only when both point strictly the same way (symmetric under swapping a and b).
    """
    out = []
    for r in pw:
        if not (r["p_holm"] < alpha):
            continue
        ratio = r["ratio"]
        if ratio == 1.0:
            continue
        direction = r.get("wilcoxon_sign")
        if direction is None:
            med = r["median_log_diff"]
            direction = 1 if med > 0 else (-1 if med < 0 else 0)
        if ratio < 1.0 and direction < 0:
            out.append((r["a"], r["b"]))
        elif ratio > 1.0 and direction > 0:
            out.append((r["b"], r["a"]))
    return out


def compare_rankings(
    primary: dict[str, float],
    other: dict[str, float],
    sig: list[tuple[str, str]],
    sgm_other: dict[str, float],
) -> dict[str, Any]:
    common = [c for c in primary if c in other]
    tau = S.kendall_tau(
        np.array([primary[c] for c in common]), np.array([other[c] for c in common])
    )
    flips = [
        f"{a} < {b}"
        for a, b in sig
        if a in sgm_other and b in sgm_other and sgm_other[a] > sgm_other[b]
    ]
    order = sorted(common, key=lambda c: (other[c], c))
    return {"tau": tau, "order": order, "flipped_significant_pairs": flips}


# --------------------------------------------------------------------------------------------
# Main report builder
# --------------------------------------------------------------------------------------------


def build(run: RunData, B: int | None = None, shift: float | None = None) -> dict[str, Any]:
    cfg = run.manifest["config"]
    stats_cfg = cfg.get("stats", {})
    B = int(B or stats_cfg.get("bootstrap_resamples", 10_000))
    shift = float(shift if shift is not None else stats_cfg.get("shift_s", 1.0))
    shifts = [float(s) for s in stats_cfg.get("shift_sensitivity_s", [0.1, 10.0])]
    first_order = list(cfg.get("first_order", []))
    configs = run.configs
    TL = run.time_limit
    seed = run.seed
    main_eps = next((float(b["eps"]) for b in cfg["blocks"] if b["name"] == "main"), 1e-6)
    ek = eps_key(main_eps)
    main = [r for r in run.records if r["block"] == "main" and r["k"] == 0]
    if not main:
        raise ReportError(f"no finished units of a 'main' block in {run.run_dir.name}")
    instances = sorted({r["instance"] for r in main})
    suites = sorted({r["suite"] for r in main})
    inst_suite = {r["instance"]: r["suite"] for r in main}
    inst_nnz = {r["instance"]: r.get("nnz_published", 0) for r in main}
    res: dict[str, Any] = {"meta": {}, "tables": {}}

    # -- what was run -------------------------------------------------------------------------
    blocks = Counter(r["block"] for r in run.records)
    status_all = Counter(r["status"] for r in run.records)
    total_cpu = sum(time_of(r) for r in run.records if math.isfinite(time_of(r)))
    total_wall_units = sum(float(r.get("unit_wall_s") or 0) for r in run.records)
    prov = run.manifest.get("provenance", {})
    res["meta"] = {
        "study": run.manifest.get("study"),
        "config_hash": run.manifest.get("config_hash"),
        "units": len(run.records),
        "units_by_block": dict(sorted(blocks.items())),
        "status_counts": dict(sorted(status_all.items())),
        "instances": {s: sum(1 for i in instances if inst_suite[i] == s) for s in suites},
        "configs": configs,
        "main_eps": main_eps,
        "time_limit_s": TL,
        "hard_deadline_s": cfg.get("hard_deadline_factor", 1.5) * TL
        + cfg.get("hard_deadline_extra_s", 10.0),
        "workers": cfg.get("workers"),
        "seed": seed,
        "bootstrap_resamples": B,
        "shift_s": shift,
        "solve_cpu_total_s": total_cpu,
        "unit_wall_total_s": total_wall_units,
        "elapsed_s": elapsed_s(run),
        "starts": len(run.manifest.get("history") or []),
        "versions": prov.get("distributions"),
        "solver_libraries": prov.get("solver_libraries"),
        "platform": prov.get("platform"),
        "git": sorted({str(r.get("git")) for r in run.records}),
        "config_errors": status_all.get("CONFIG_ERROR", 0),
        "hidden_thread_flags": sum(1 for r in run.records if r.get("hidden_threads")),
        "completeness": completeness(run),
    }
    unanalysed = sorted(set(blocks) - ANALYSED_BLOCKS)
    if unanalysed:
        res["meta"]["unanalysed_blocks"] = unanalysed

    # -- outcomes ------------------------------------------------------------------------------
    res["tables"]["outcomes"] = {"all": outcome_table(main, configs, ek, TL)}
    for s in suites:
        res["tables"]["outcomes"][s] = outcome_table(
            [r for r in main if r["suite"] == s], configs, ek, TL
        )
    res["meta"]["optimal_after_limit"] = sorted(
        r["unit_id"] for r in run.records if r.get("status") == "OPTIMAL" and over_limit(r, TL)
    )

    # -- verification detail ------------------------------------------------------------------
    ver: dict[str, Any] = {}
    ver_eps_keys = tuple(dict.fromkeys(("1e-04", "1e-06", "1e-08", ek)))
    for c in configs:
        rs = [r for r in main if r["config"] == c]
        opt = [r for r in rs if r["status"] == "OPTIMAL" and not over_limit(r, TL)]
        d: dict[str, Any] = {"claimed_optimal": len(opt)}
        for e in ver_eps_keys:
            d[f"fail_{e}"] = sum(1 for r in opt if not r.get("verified_at", {}).get(e))
            d[f"floor_limited_{e}"] = sum(1 for r in opt if r.get("floor_limited_at", {}).get(e))
        d["fail_1e-05"] = sum(1 for r in opt if not verified_at(r, 1e-5))
        d["kkt_pass_ref_fail"] = sum(
            1
            for r in opt
            if r.get("max_rel") is not None
            and r["max_rel"] <= main_eps
            and r.get("reference") is not None
            and not r.get("verified_at", {}).get(ek)
        )
        d["no_dual"] = sum(
            1 for r in opt if r.get("verification") and not r["verification"].get("has_dual")
        )
        failed = [r for r in opt if not r.get("verified_at", {}).get(ek)]
        worst = sorted(failed, key=lambda r: (-_worst_error(r), r["instance"]))
        d["examples"] = [
            {
                "instance": r["instance"],
                "max_rel": r.get("max_rel"),
                "rel_primal": (r.get("verification") or {}).get("rel_primal"),
                "rel_dual": (r.get("verification") or {}).get("rel_dual"),
                "rel_gap": (r.get("verification") or {}).get("rel_gap"),
                "ref_rel_error": r.get("ref_rel_error"),
                "primal_residual": (r.get("verification") or {}).get("primal_residual"),
                "rel_primal_comp": (r.get("verification") or {}).get("rel_primal_comp"),
            }
            for r in worst[:5]
        ]
        d["failed_criteria"] = dict(
            sorted(Counter(failed_criteria(r, main_eps) for r in failed).items())
        )
        ok_recs = [r for r in opt if r.get("verified_at", {}).get(ek)]
        for key in ("rel_primal_rows", "rel_primal_comp"):
            vals = [(r.get("verification") or {}).get(key) for r in ok_recs]
            d[f"verified_failing_{key}"] = sum(1 for v in vals if v is not None and v > main_eps)
            d[f"verified_missing_{key}"] = sum(1 for v in vals if v is None)
        ver[c] = d
    res["tables"]["verification"] = ver
    # status disagreements (infeasible/unbounded claims on instances others solve)
    disagreements = []
    for inst in instances:
        rs = [r for r in main if r["instance"] == inst]
        claims = sorted(
            {r["config"] for r in rs if r["status"] in ("INFEASIBLE", "UNBOUNDED", "INF_OR_UNBD")}
        )
        solved = sorted({r["config"] for r in rs if r.get("verified_solve")})
        if claims and solved:
            disagreements.append(
                {"instance": inst, "infeasible_or_unbounded_claims": claims, "verified_by": solved}
            )
    res["tables"]["status_disagreements"] = disagreements
    # instances dropped (all finishing configs agree infeasible/unbounded)
    dropped = []
    for inst in instances:
        rs = [r for r in main if r["instance"] == inst]
        fin = [
            r for r in rs if r["status"] in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED", "INF_OR_UNBD")
        ]
        if fin and all(r["status"] != "OPTIMAL" for r in fin):
            dropped.append(inst)
    perf_insts = [i for i in instances if i not in dropped]
    res["meta"]["dropped_infeasible_or_unbounded"] = dropped
    if not perf_insts:
        raise ReportError(
            f"all main-block instances in {run.run_dir.name} were dropped as infeasible/unbounded"
        )

    # -- primary analysis ---------------------------------------------------------------------
    T, raw, ok = matrix(main, perf_insts, configs, solved_verified(ek), TL)
    primary_rank = ranking(T, configs, shift)
    primary_sgm = dict(zip(configs, np.atleast_1d(S.sgm(T, shift, axis=0)).tolist(), strict=True))
    res["tables"]["sgm"] = {"all": sgm_table(T, configs, shift, B, seed, 1)}
    Ti, _, _ = matrix(main, perf_insts, configs, solved_verified(ek), TL, time_key="solve_wall_s")
    pw_all = pairwise(T, configs, shift, B, seed, 2, T_wall=Ti)
    res["tables"]["pairwise"] = {"all": pw_all}
    for si, s in enumerate(suites):
        sub = [i for i in perf_insts if inst_suite[i] == s]
        Ts, _, _ = matrix(main, sub, configs, solved_verified(ek), TL)
        res["tables"]["sgm"][s] = sgm_table(Ts, configs, shift, B, seed, 10 + si)
        res["tables"]["pairwise"][s] = pairwise(Ts, configs, shift, B, seed, 20 + si)
    pw_net = res["tables"]["pairwise"].get("netlib")
    rs_ = S.rank_stability(T, shift, B, _rng(seed, 3))
    res["tables"]["rank_probabilities"] = {c: rs_.p_rank[j].tolist() for j, c in enumerate(configs)}
    res["tables"]["p_faster"] = {
        a: {b: float(rs_.p_faster[i, j]) for j, b in enumerate(configs) if i != j}
        for i, a in enumerate(configs)
    }
    res["tables"]["primary_ranking"] = sorted(configs, key=lambda c: (primary_rank[c], c))
    res["tables"]["solved_counts"] = {c: int(ok[:, j].sum()) for j, c in enumerate(configs)}

    # -- performance profiles -----------------------------------------------------------------
    taus = S.default_taus(81)
    Tp = np.maximum(np.where(np.isfinite(raw), raw, TL), PROFILE_FLOOR_S)
    bands = S.profile_bands(Tp, ok, taus, B, _rng(seed, 4))
    res["profiles"] = {
        "taus": taus.tolist(),
        "rho": {c: bands.rho[j].tolist() for j, c in enumerate(configs)},
        "lo": {c: bands.lo[j].tolist() for j, c in enumerate(configs)},
        "hi": {c: bands.hi[j].tolist() for j, c in enumerate(configs)},
        "sim_halfwidth": dict(zip(configs, bands.sim_halfwidth.tolist(), strict=True)),
    }
    pick = {1.0: 0, 2.0: None, 10.0: None, 100.0: None}
    for t in pick:
        pick[t] = int(np.argmin(np.abs(np.log(taus) - math.log(t))))
    res["tables"]["profile_points"] = {
        c: {f"{t:g}": float(bands.rho[j, k]) for t, k in pick.items()}
        | {"sim_halfwidth": float(bands.sim_halfwidth[j])}
        for j, c in enumerate(configs)
    }

    # -- ranking sensitivity (a)-(j) ----------------------------------------------------------
    sig = significant_pairs(pw_all)
    sens: dict[str, Any] = {}

    def add(
        label: str,
        Tm: np.ndarray,
        cfgs: list[str] | None = None,
        sh: float = shift,
        baseline: tuple[str, dict[str, float], list[tuple[str, str]]] | None = None,
    ) -> None:
        cs = cfgs or configs
        rk = ranking(Tm, cs, sh)
        sg = dict(zip(cs, np.atleast_1d(S.sgm(Tm, sh, axis=0)).tolist(), strict=True))
        base_name, base_rank, base_sig = baseline or ("primary", primary_rank, sig)
        sens[label] = compare_rankings(base_rank, rk, base_sig, sg) | {
            "n_instances": len(Tm),
            "baseline": base_name,
        }

    Ta, _, _ = matrix(main, perf_insts, configs, solved_trust, TL)
    add("(a) trust solver status", Ta)
    for e in ("1e-04", "1e-08"):
        if e != ek:
            Tb, _, _ = matrix(main, perf_insts, configs, solved_verified(e), TL)
            add(f"(b) verify at {e}", Tb)
    eps4 = [r for r in run.records if r["block"] == "eps1e-4"]
    if eps4:
        net = [i for i in perf_insts if inst_suite[i] == "netlib"]
        fo_recs = {(r["instance"], r["config"]): r for r in eps4}
        mixed = [
            fo_recs.get((r["instance"], r["config"]), r) if r["config"] in first_order else r
            for r in main
            if r["instance"] in set(net)
        ]
        Tc, _, _ = matrix(mixed, net, configs, solved_verified("1e-04"), TL)
        # compare with the primary analysis on the same (netlib) instances, so that the
        # change measured is the epsilon and not the instance set
        Tn, _, _ = matrix(main, net, configs, solved_verified(ek), TL)
        net_sig = significant_pairs(pw_net) if pw_net is not None else []
        add(
            "(c) requested eps 1e-4 (netlib; first-order re-run, others re-verified)",
            Tc,
            baseline=("netlib only", ranking(Tn, configs, shift), net_sig),
        )
    for sh in shifts:
        add(f"(d) shift {sh:g} s", T, sh=sh)
    Te, _, _ = matrix(main, perf_insts, configs, solved_verified(ek), TL, par=2)
    add("(e) PAR2", Te)
    for tlp in (1.0, 3.0):
        if tlp < TL:
            Tf, _, _ = matrix(main, perf_insts, configs, solved_verified(ek), TL, tl_prime=tlp)
            add(f"(f) time limit {tlp:g} s (post hoc)", Tf)
    for s in suites:
        sub = [i for i in perf_insts if inst_suite[i] == s]
        Tg, _, _ = matrix(main, sub, configs, solved_verified(ek), TL)
        add(f"(g) suite {s} only", Tg)
    perm_recs = [r for r in run.records if r["block"] == "perm"]
    perm_insts = sorted({r["instance"] for r in perm_recs})
    if perm_insts:
        ks = sorted({r["k"] for r in perm_recs})
        sub_base = None
        for k in [0, *ks]:
            src = main if k == 0 else [r for r in perm_recs if r["k"] == k]
            Th, _, _ = matrix(src, perm_insts, configs, solved_verified(ek), TL)
            # k = 0 against the primary ranking shows the effect of the subset; k >= 1
            # against k = 0 on the same subset shows the effect of the permutation alone
            add(f"(h) permutation k={k} (subset)", Th, baseline=sub_base)
            if k == 0:
                sub_sig = significant_pairs(pairwise(Th, configs, shift, B, seed, 30))
                sub_base = ("subset, k=0", ranking(Th, configs, shift), sub_sig)
    add("(i) wall time instead of CPU time", Ti)
    pool = sorted(perf_insts, key=lambda i: (inst_suite[i], inst_nnz[i], i))
    for t in range(3):
        sub = []
        for s in suites:
            si = [i for i in pool if inst_suite[i] == s]
            parts = np.array_split(np.arange(len(si)), 3)
            sub.extend(si[p] for p in parts[t])
        if sub:
            Tj, _, _ = matrix(main, sub, configs, solved_verified(ek), TL)
            add(f"(j) size tertile {t + 1} of 3 (per suite)", Tj)
    res["tables"]["sensitivity"] = sens
    res["tables"]["primary_sgm"] = primary_sgm

    # -- tolerance block ----------------------------------------------------------------------
    if eps4:
        net = sorted({r["instance"] for r in eps4})
        tol = {}
        for c in first_order:
            r4 = [r for r in eps4 if r["config"] == c]
            r6 = [r for r in main if r["config"] == c and r["instance"] in set(net)]
            T4, _, ok4 = matrix(r4, net, [c], solved_verified("1e-04"), TL)
            T6, _, ok6 = matrix(r6, net, [c], solved_verified(ek), TL)
            tol[c] = {
                "verified_at_1e-4_run": int(ok4.sum()),
                "verified_at_1e-6_run": int(ok6.sum()),
                "claimed_unverified_1e-4_run": sum(
                    1 for r in r4 if failure_group(r, "1e-04", TL) == "claimed_unverified"
                ),
                "sgm_1e-4_run": S.sgm(T4[:, 0], shift),
                "sgm_1e-6_run": S.sgm(T6[:, 0], shift),
                "n": len(net),
            }
        res["tables"]["tolerance"] = tol

    # -- variability --------------------------------------------------------------------------
    if perm_insts:
        allk = {(r["instance"], r["config"], r["k"]): r for r in perm_recs}
        for r in main:
            if r["instance"] in set(perm_insts):
                allk[(r["instance"], r["config"], 0)] = r
        ks_all = sorted({k for (_, _, k) in allk})
        var = {}
        T3 = np.full((len(perm_insts), len(configs), len(ks_all)), TL)  # missing unit: failure
        for j, c in enumerate(configs):
            gsd_t, gsd_it, gsd_it_long, rr, flips, n_pairs = [], [], [], [], 0, 0
            for i, inst in enumerate(perm_insts):
                rs = [allk.get((inst, c, k)) for k in ks_all]
                for kk, r in enumerate(rs):
                    if r is not None and solved_verified(ek)(r) and not over_limit(r, TL):
                        T3[i, j, kk] = min(time_of(r), TL)
                if any(r is None for r in rs):
                    continue
                okk = [
                    solved_verified(ek)(r) and not over_limit(r, TL)  # type: ignore[arg-type]
                    for r in rs
                ]
                tt = [time_of(r) for r in rs]  # type: ignore[arg-type]
                if len(set(okk)) > 1:
                    flips += 1
                n_pairs += 1
                if all(okk):
                    its = [r.get("total_iterations") or 0 for r in rs]  # type: ignore[union-attr]
                    g_it = S.geometric_sd(np.array(its, dtype=float), 1.0) if min(its) > 0 else None
                    if g_it is not None:
                        gsd_it.append(g_it)
                    if min(tt) >= GSD_MIN_TIME_S:
                        gsd_t.append(S.geometric_sd(np.array(tt)))
                        rr.append(S.range_ratio(np.array(tt)))
                        if g_it is not None:
                            gsd_it_long.append(g_it)
            var[c] = {
                "instances": n_pairs,
                "status_flips": flips,
                "instances_long": len(gsd_t),
                "median_gsd_time": float(np.median(gsd_t)) if gsd_t else None,
                "p90_gsd_time": float(np.quantile(gsd_t, 0.9)) if gsd_t else None,
                "median_gsd_iterations_long": (
                    float(np.median(gsd_it_long)) if gsd_it_long else None
                ),
                "median_gsd_iterations": float(np.median(gsd_it)) if gsd_it else None,
                "p90_gsd_iterations": float(np.quantile(gsd_it, 0.9)) if gsd_it else None,
                "max_range_ratio_time": float(np.max(rr)) if rr else None,
            }
        res["tables"]["variability"] = var
        # one-level (k = 0 only) vs two-level intervals on the subset, versus highs-dsimplex
        base = configs.index("highs-dsimplex") if "highs-dsimplex" in configs else 0
        two = {}
        for j, c in enumerate(configs):
            if j == base:
                continue
            iv1 = S.ratio_interval(T3[:, :, 0], j, base, shift, B, _rng(seed, 5, j))
            iv2 = S.two_level_ratio_interval(T3, j, base, shift, B, _rng(seed, 6, j))
            iv3 = S.two_level_ratio_interval(
                T3, j, base, shift, B, _rng(seed, 7, j), resample_replicates=False
            )
            two[c] = {
                "vs": configs[base],
                "one_level": iv1.as_tuple(),
                "two_level": iv2.as_tuple(),
                "top_level": iv3.as_tuple(),
            }
        res["tables"]["two_level"] = two
        res["meta"]["perm_subset"] = {"instances": len(perm_insts), "ks": ks_all}

    # -- machine noise ------------------------------------------------------------------------
    noise = [r for r in run.records if r["block"] == "noise"]
    if noise:
        groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        for r in noise:
            groups[(r["instance"], r["config"])].append(r)
        for r in main:
            if (r["instance"], r["config"]) in groups:
                groups[(r["instance"], r["config"])].append(r)
        nz = {}
        for c in sorted({c for (_, c) in groups}):
            gsd_c, gsd_w, same_it, n, n_long = [], [], 0, 0, 0
            for (_inst, cc), rs in sorted(groups.items()):
                if cc != c or len(rs) < 2:
                    continue
                n += 1
                its = {r.get("total_iterations") for r in rs}
                same_it += len(its) == 1
                tc = np.array([time_of(r) for r in rs])
                tw = np.array([time_of(r, "solve_wall_s") for r in rs])
                if not (np.isfinite(tc).all() and tc.min() >= GSD_MIN_TIME_S):
                    continue
                n_long += 1
                gsd_c.append(S.geometric_sd(tc))
                gsd_w.append(S.geometric_sd(tw))
            nz[c] = {
                "instances": n,
                "instances_long": n_long,
                "median_gsd_cpu": float(np.median(gsd_c)) if gsd_c else None,
                "max_gsd_cpu": float(np.max(gsd_c)) if gsd_c else None,
                "median_gsd_wall": float(np.median(gsd_w)) if gsd_w else None,
                "identical_iterations": same_it,
            }
        res["tables"]["noise"] = nz

    # -- contention: wall vs cpu --------------------------------------------------------------
    ratios = [
        time_of(r, "solve_wall_s") / time_of(r)
        for r in run.records
        if r.get("solve_cpu_s") and r["solve_cpu_s"] > 0.5 and r.get("solve_wall_s")
    ]
    res["meta"]["wall_over_cpu"] = {
        "units": len(ratios),
        "median": float(np.median(ratios)) if ratios else None,
        "p90": float(np.quantile(ratios, 0.9)) if ratios else None,
        "max": float(np.max(ratios)) if ratios else None,
    }
    ref_by_inst: dict[str, str] = {}
    for r in main:
        ref_by_inst.setdefault(r["instance"], str(r.get("reference_source")))
    res["meta"]["reference_sources"] = dict(sorted(Counter(ref_by_inst.values()).items()))
    return _round(res)


# --------------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------------


def _diag(d: dict[str, Any], key: str) -> str:
    """Count of verified solves failing a diagnostic, or '-' if records predate it."""
    if d.get(f"verified_missing_{key}", 1):
        return "-"
    return str(d.get(f"verified_failing_{key}", "-"))


def to_markdown(res: dict[str, Any], option_table: dict[str, Any] | None = None) -> str:
    m = res["meta"]
    t = res["tables"]
    configs = m["configs"]
    out = io.StringIO()
    w = out.write
    w(f"# lpbench results: {m['study']}\n\n")
    w("Generated by `lpbench report` from the unit records; do not edit by hand.\n\n")
    comp = m.get("completeness") or {}
    if comp and not comp.get("complete"):
        w(
            f"> **Incomplete run:** {comp.get('recorded')} of {comp.get('expected', '?')} units "
            f"recorded ({comp.get('main_missing_pairs')} missing (instance, config) pairs in the "
            "main block). Missing units are scored as failures at the time limit, and the "
            "runner runs the most expensive units first, so these numbers are biased. Finish "
            "the run before using them.\n\n"
        )
    if m.get("unanalysed_blocks"):
        w(
            f"> **Blocks not analysed:** {', '.join(m['unanalysed_blocks'])}. Their units are "
            "counted in the totals below but enter no table.\n\n"
        )
    w("## What was run\n\n")
    inst = ", ".join(f"{k} {v}" for k, v in m["instances"].items())
    w(
        f"- Instances (main block): {inst}; configs: {len(configs)}; units: {m['units']} "
        f"({', '.join(f'{k} {v}' for k, v in m['units_by_block'].items())}).\n"
    )
    w(
        f"- Time limit {f3(m['time_limit_s'])} s per unit (hard deadline "
        f"{f3(m['hard_deadline_s'])} s), {m['workers']} workers, one solver thread each, "
        f"seed {m['seed']}, bootstrap B = {m['bootstrap_resamples']}, shift {f3(m['shift_s'])} s, "
        "failures scored at the time limit (PAR1), times are process CPU seconds.\n"
    )
    w(
        f"- Unit statuses: {', '.join(f'{k} {v}' for k, v in m['status_counts'].items())}. "
        f"CONFIG_ERROR units: {m['config_errors']}. Hidden-thread flags: "
        f"{m['hidden_thread_flags']}.\n"
    )
    w(
        f"- Solver CPU time, all units: {m['solve_cpu_total_s'] / 60:.1f} min; summed unit wall "
        f"time: {m['unit_wall_total_s'] / 60:.1f} min.\n"
    )
    if m.get("elapsed_s") is not None:
        w(
            f"- Elapsed, first start to last unit: {m['elapsed_s'] / 60:.1f} min "
            f"({m['starts']} start{'s' if m['starts'] != 1 else ''}).\n"
        )
    woc = m["wall_over_cpu"]
    if woc["units"]:
        w(
            f"- Contention check (units with > 0.5 s CPU): wall/CPU median {f3(woc['median'])}, "
            f"90th percentile {f3(woc['p90'])}, max {f3(woc['max'])} over {woc['units']} units.\n"
        )
    if m.get("versions"):
        w(
            f"- Versions: {_kv(m['versions'])}; solver "
            f"libraries: {_kv(m.get('solver_libraries') or {})}.\n"
        )
    if m.get("platform"):
        p = m["platform"]
        cpu = f"{p['processor']}, " if p.get("processor") else ""
        w(
            f"- Machine: {p.get('system')} {p.get('release')}, {p.get('machine')}, {cpu}"
            f"{p.get('logical_cpus')} logical CPUs, Python {p.get('python')}; shared with other "
            "jobs during the run.\n"
        )
    w(
        f"- Reference sources (main block): "
        f"{', '.join(f'{k} {v}' for k, v in m['reference_sources'].items())}.\n"
    )
    if m.get("optimal_after_limit"):
        w(
            f"- Optimal answers returned after the {f3(m['time_limit_s'])} s wall-time limit, "
            f"scored as TIME_LIMIT: {', '.join(m['optimal_after_limit'])}.\n"
        )
    if m.get("dropped_infeasible_or_unbounded"):
        w(
            f"- Dropped (all finishing configs report infeasible/unbounded): "
            f"{', '.join(m['dropped_infeasible_or_unbounded'])}.\n"
        )
    w("\n")

    w("## Outcomes (main block, original order)\n\n")
    hdr = [
        "config",
        "units",
        "verified",
        "claimed but unverified",
        "time limit",
        "killed",
        "error",
        "numerical",
        "other",
    ]
    for scope, tab in t["outcomes"].items():
        w(f"**{scope}**\n\n")
        rows = [
            [
                c,
                d["units"],
                d["verified"],
                d["claimed_unverified"],
                d["TIME_LIMIT"],
                d["KILLED"],
                d["ERROR"],
                d["NUMERICAL"],
                d["other"],
            ]
            for c, d in tab.items()
        ]
        w(md_table(hdr, rows) + "\n\n")

    w("## Verification of claimed optima (main block)\n\n")
    main_eps = float(m.get("main_eps", 1e-6))
    main_ek = eps_key(main_eps)
    main_eps_lbl = f"{main_eps:g}"
    rows = []
    for c, d in t["verification"].items():
        rows.append(
            [
                c,
                d["claimed_optimal"],
                d["fail_1e-04"],
                d["fail_1e-05"],
                d["fail_1e-06"],
                d["fail_1e-08"],
                d["kkt_pass_ref_fail"],
                d["no_dual"],
                d.get(f"floor_limited_{main_ek}", d.get("floor_limited_1e-06", 0)),
            ]
        )
    w(
        md_table(
            [
                "config",
                "claimed optimal",
                "fail at 1e-4",
                "fail at 1e-5",
                "fail at 1e-6",
                "fail at 1e-8",
                "KKT ok, objective off",
                "no dual",
                f"floor-limited at {main_eps_lbl}",
            ],
            rows,
        )
        + "\n\n"
    )
    w(
        "Failing at an epsilon means the solution misses the primal, dual or gap criterion "
        "of DESIGN 5.2 at that epsilon, or disagrees with the reference objective. No "
        "bug-claim protocol was completed for any of them.\n\n"
    )
    crit = sorted({k for d in t["verification"].values() for k in d.get("failed_criteria", {})})
    if crit:
        w(
            "Which criteria the claimed-but-unverified solves miss at the main epsilon "
            "(P primal residual, D dual residual, G gap, ref reference objective):\n\n"
        )
        rows = [
            [c] + [d.get("failed_criteria", {}).get(k, 0) for k in crit]
            for c, d in t["verification"].items()
        ]
        w(md_table(["config", *crit], rows) + "\n\n")
    w(
        "Stricter primal measures (diagnostics, not part of the pass rule): verified solves "
        "whose primal residual exceeds the main epsilon when scaled by the constraint bounds "
        "only (as PDLP's relative criterion does) or componentwise by each bound:\n\n"
    )
    rows = [
        [
            c,
            d["claimed_optimal"] - d.get(f"fail_{main_ek}", d["fail_1e-06"]),
            _diag(d, "rel_primal_rows"),
            _diag(d, "rel_primal_comp"),
        ]
        for c, d in t["verification"].items()
    ]
    w(
        md_table(["config", "verified", "fail with row-only scale", "fail componentwise"], rows)
        + "\n\n"
    )
    ex_rows = []
    for c, d in t["verification"].items():
        for e in d["examples"][:3]:
            ex_rows.append(
                [
                    c,
                    e["instance"],
                    f3(e["rel_primal"]),
                    f3(e["rel_dual"]),
                    f3(e["rel_gap"]),
                    f3(e["ref_rel_error"]),
                    f3(e.get("primal_residual")),
                    f3(e.get("rel_primal_comp")),
                ]
            )
    if ex_rows:
        w(
            "Largest errors among claimed-but-unverified solves (up to 3 per config, sorted by "
            "the larger of the KKT measure and the objective error):\n\n"
        )
        w(
            md_table(
                [
                    "config",
                    "instance",
                    "rel. primal",
                    "rel. dual",
                    "rel. gap",
                    "objective rel. error",
                    "abs. primal residual",
                    "componentwise primal",
                ],
                ex_rows,
            )
            + "\n\n"
        )
    if t["status_disagreements"]:
        w("Status disagreements (infeasible/unbounded claims on instances verified by others):\n\n")
        w(
            md_table(
                ["instance", "claims", "verified by"],
                [
                    [
                        d["instance"],
                        ", ".join(d["infeasible_or_unbounded_claims"]),
                        ", ".join(d["verified_by"]),
                    ]
                    for d in t["status_disagreements"]
                ],
            )
            + "\n\n"
        )

    w("## Shifted geometric means (CPU s, 95% percentile bootstrap over instances)\n\n")
    scopes = list(t["sgm"])
    rows = []
    for c in configs:
        row = [c, t["solved_counts"][c]]
        for s in scopes:
            d = t["sgm"][s][c]
            row.append(f"{f3(d['sgm'])} [{f3(d['lo'])}, {f3(d['hi'])}]")
        rows.append(row)
    w(md_table(["config", "verified (all)"] + [f"SGM {s}" for s in scopes], rows) + "\n\n")
    w(f"Primary ranking (SGM, all instances): {' < '.join(t['primary_ranking'])}.\n\n")

    w("## Pairwise comparisons (all instances)\n\n")
    n_pairs = len(t["pairwise"]["all"])
    w(
        "Ratio = SGM_a / SGM_b with 95% percentile interval, Bonferroni-adjusted interval "
        f"({n_pairs} pairs) and 95% BCa interval as a sensitivity; p from the Wilcoxon signed-rank "
        f"test on log(t + shift), Holm-adjusted over the {n_pairs} pairs of this family. CPU time "
        "moves in timer steps, so short solves tie or differ by a few steps; the last column is "
        "the same Holm-adjusted test on solve wall time.\n\n"
    )
    rows = [
        [
            r["a"],
            r["b"],
            f3(r["ratio"]),
            f"[{f3(r['lo'])}, {f3(r['hi'])}]",
            f"[{f3(r['lo_bonf'])}, {f3(r['hi_bonf'])}]",
            f"[{f3(r['lo_bca'])}, {f3(r['hi_bca'])}]",
            pval(r["p"]),
            pval(r["p_holm"]),
            pval(r["p_holm_wall"]),
        ]
        for r in t["pairwise"]["all"]
    ]
    hdr = [
        "a",
        "b",
        "ratio",
        "95% CI",
        "Bonferroni CI",
        "BCa CI",
        "p",
        "p (Holm)",
        "p (Holm, wall)",
    ]
    w(md_table(hdr, rows) + "\n\n")
    for s in scopes:
        if s == "all":
            continue
        sig = [r for r in t["pairwise"][s] if r["p_holm"] < 0.05]
        w(f"Suite {s}: {len(sig)} of {len(t['pairwise'][s])} pairs Holm-significant at 0.05.\n\n")

    w("## Rank probabilities (bootstrap over instances)\n\n")
    rows = [[c] + [f3(p) for p in t["rank_probabilities"][c]] for c in configs]
    w(md_table(["config"] + [f"P(rank {j + 1})" for j in range(len(configs))], rows) + "\n\n")

    w("## Performance profiles\n\n")
    w(
        "rho(tau) at selected tau with the simultaneous 95% band half-width (bootstrap of "
        f"sup |rho* - rho|). Times are floored at {PROFILE_FLOOR_S} s for the ratios. Profiles "
        "compare each config with the best one per instance; they do not rank two non-best "
        "configs, and adding or removing a config can change the others' curves (Gould and "
        "Scott 2016).\n\n"
    )
    rows = [[c] + [f3(v) for k, v in d.items()] for c, d in t["profile_points"].items()]
    keys = list(next(iter(t["profile_points"].values())).keys())
    w(
        md_table(
            ["config"] + [f"rho({k})" if k != "sim_halfwidth" else "band +-" for k in keys], rows
        )
        + "\n\n"
    )

    if "tolerance" in t:
        w("## Requested tolerance 1e-4 vs 1e-6 (first-order configs, netlib)\n\n")
        rows = [
            [
                c,
                d["n"],
                d["verified_at_1e-4_run"],
                d["claimed_unverified_1e-4_run"],
                d["verified_at_1e-6_run"],
                f3(d["sgm_1e-4_run"]),
                f3(d["sgm_1e-6_run"]),
            ]
            for c, d in t["tolerance"].items()
        ]
        w(
            md_table(
                [
                    "config",
                    "instances",
                    "verified at 1e-4 (1e-4 run)",
                    "claimed unverified (1e-4 run)",
                    "verified at 1e-6 (1e-6 run)",
                    "SGM 1e-4 run",
                    "SGM 1e-6 run",
                ],
                rows,
            )
            + "\n\n"
        )

    if "variability" in t:
        ps = m["perm_subset"]
        w(
            f"## Performance variability ({ps['instances']} instances, permutations "
            f"k = {', '.join(str(k) for k in ps['ks'])})\n\n"
        )
        rows = [
            [
                c,
                d["instances"],
                d["status_flips"],
                d.get("instances_long", "-"),
                f3(d["median_gsd_time"]),
                f3(d["p90_gsd_time"]),
                f3(d.get("median_gsd_iterations_long")),
                f3(d["median_gsd_iterations"]),
                f3(d["p90_gsd_iterations"]),
                f3(d["max_range_ratio_time"]),
            ]
            for c, d in t["variability"].items()
        ]
        w(
            md_table(
                [
                    "config",
                    "instances",
                    "status flips",
                    f"instances >= {GSD_MIN_TIME_S:g} s",
                    "median GSD time",
                    "p90 GSD time",
                    "median GSD iterations (same instances)",
                    "median GSD iterations",
                    "p90 GSD iterations",
                    "max range ratio",
                ],
                rows,
            )
            + "\n\n"
        )
        w(
            "GSD = geometric standard deviation over permutations (1 = identical) of raw CPU "
            "time and of iteration counts, over instances verified in every permutation. Time "
            f"GSDs use only instances whose every time is at least {GSD_MIN_TIME_S:g} s, since "
            "shorter times are dominated by the 15.6 ms timer step; the iteration GSD is given "
            "for the same instances and for all verified ones. Iteration counts do not depend "
            "on the machine, so their variability is algorithmic; time variability also "
            "contains machine noise.\n\n"
        )
        rows = [
            [
                c,
                d["vs"],
                f"{f3(d['one_level'][0])} [{f3(d['one_level'][1])}, {f3(d['one_level'][2])}]",
                f"{f3(d['two_level'][0])} [{f3(d['two_level'][1])}, {f3(d['two_level'][2])}]",
                f"[{f3(d['top_level'][1])}, {f3(d['top_level'][2])}]" if "top_level" in d else "-",
            ]
            for c, d in t["two_level"].items()
        ]
        w(
            "SGM ratio on the subset: one-level bootstrap on k = 0 (original order) only "
            "versus bootstraps over all k: resampling instances and permutations (two-level), "
            "and resampling instances only, each keeping its permutations (top level):\n\n"
        )
        w(
            md_table(["config", "vs", "k = 0 only", "two-level (all k)", "top level (all k)"], rows)
            + "\n\n"
        )

    if "noise" in t:
        w("## Machine noise (identical units repeated)\n\n")
        rows = [
            [
                c,
                d["instances"],
                d.get("instances_long", "-"),
                f3(d["median_gsd_cpu"]),
                f3(d["max_gsd_cpu"]),
                f3(d["median_gsd_wall"]),
                d["identical_iterations"],
            ]
            for c, d in t["noise"].items()
        ]
        w(
            md_table(
                [
                    "config",
                    "instances",
                    f"instances >= {GSD_MIN_TIME_S:g} s",
                    "median GSD CPU",
                    "max GSD CPU",
                    "median GSD wall",
                    "identical iteration counts",
                ],
                rows,
            )
            + "\n\n"
        )

    w("## What changes the ranking\n\n")
    w(
        f"Primary: {' < '.join(t['primary_ranking'])}. Kendall tau of each alternative ranking "
        "to its baseline (the primary ranking unless stated), and Holm-significant baseline "
        "orderings that flip.\n\n"
    )
    rows = [
        [
            k,
            d.get("baseline", "primary"),
            d["n_instances"],
            f3(d["tau"]),
            " < ".join(d["order"]),
            "; ".join(d["flipped_significant_pairs"]) or "none",
        ]
        for k, d in t["sensitivity"].items()
    ]
    w(
        md_table(
            ["change", "baseline", "instances", "tau", "ranking", "flipped significant pairs"],
            rows,
        )
    )
    w("\n\n")
    if option_table:
        w(f"## Solver options at epsilon = {main_eps_lbl} (verbatim)\n\n")
        for c, o in option_table.items():
            w(f"- `{c}`: `{json.dumps(o, sort_keys=True)}`\n")
        w("\n")
    return out.getvalue()


# --------------------------------------------------------------------------------------------
# Figures and files
# --------------------------------------------------------------------------------------------


# Okabe-Ito colorblind-safe palette (Wong 2011) and line styles for accessibility.
_OKABE_ITO = (
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#D55E00",  # vermilion
    "#4D4D4D",  # dark charcoal
)

_CONFIG_STYLE: dict[str, tuple[str, str]] = {
    "ortools-glop": ("#0072B2", "-"),
    "highs-dsimplex": ("#E69F00", "-"),
    "highs-ipx": ("#009E73", "-"),
    "scip-soplex": ("#CC79A7", "-"),
    "ortools-pdlp": ("#56B4E9", "--"),
    "highs-pdlp": ("#D55E00", "-."),
    "highs-hipdlp": ("#4D4D4D", ":"),
}

_SHORT_SENS_LABELS: dict[str, str] = {
    "(a) trust solver status": "Trust solver status (no verification)",
    "(b) verify at 1e-04": "Verify at 1e-4",
    "(b) verify at 1e-08": "Verify at 1e-8",
    "(c) requested eps 1e-4 (netlib; first-order re-run, others re-verified)": (
        "Requested eps 1e-4 (Netlib)"
    ),
    "(d) shift 0.1 s": "SGM shift 0.1 s",
    "(d) shift 10 s": "SGM shift 10 s",
    "(e) PAR2": "Failure penalty PAR2 (2x TL)",
    "(f) time limit 1 s (post hoc)": "Time limit 1 s (post hoc)",
    "(f) time limit 3 s (post hoc)": "Time limit 3 s (post hoc)",
    "(g) suite miplib only": "Suite: MIPLIB only",
    "(g) suite netlib only": "Suite: Netlib only",
    "(h) permutation k=0 (subset)": "30-instance subset (k = 0)",
    "(h) permutation k=1 (subset)": "Permutation k = 1 (vs k = 0)",
    "(h) permutation k=2 (subset)": "Permutation k = 2 (vs k = 0)",
    "(h) permutation k=3 (subset)": "Permutation k = 3 (vs k = 0)",
    "(i) wall time instead of CPU time": "Wall time instead of CPU time",
    "(j) size tertile 1 of 3 (per suite)": "Size tertile 1 of 3 (smallest)",
    "(j) size tertile 2 of 3 (per suite)": "Size tertile 2 of 3 (middle)",
    "(j) size tertile 3 of 3 (per suite)": "Size tertile 3 of 3 (largest)",
}


def _config_style(config: str, idx: int) -> tuple[str, str]:
    if config in _CONFIG_STYLE:
        return _CONFIG_STYLE[config]
    ls = "--" if config.endswith("pdlp") else "-"
    return _OKABE_ITO[idx % len(_OKABE_ITO)], ls


def _ordered_configs(res: dict[str, Any]) -> list[str]:
    ranked = res.get("tables", {}).get("primary_ranking")
    configs = list(res["meta"]["configs"])
    if ranked:
        return [c for c in ranked if c in configs] + [c for c in configs if c not in ranked]
    return configs


def _save_png(fig: Any, path: Path, dpi: int = 300) -> None:
    fig.savefig(
        path,
        format="png",
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.14,
        metadata={"Software": "lpbench"},
    )


def _save_svg(fig: Any, path: Path) -> None:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.14, metadata={"Date": None})
    path.write_text(buf.getvalue(), encoding="utf-8", newline="\n")


def _style_axes(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")
    ax.tick_params(colors="#222222", labelsize=9)


def _study_subtitle(res: dict[str, Any]) -> str:
    m = res["meta"]
    n_inst = sum((m.get("instances") or {}).values())
    tl_val = m.get("time_limit_s")
    tl = f"{float(tl_val):g}" if tl_val is not None else "-"
    highspy = (m.get("versions") or {}).get("highspy")
    ver = f", highspy {highspy}" if highspy else ""
    return f"{n_inst} LPs, {tl} s limit, 1 thread/solve{ver}"


def _write_profile_figure(res: dict[str, Any], out_dir: Path, plt: Any) -> list[str]:
    pr = res["profiles"]
    taus = np.array(pr["taus"])
    configs = _ordered_configs(res)
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    for i, c in enumerate(configs):
        rho = np.array(pr["rho"][c])
        hw = pr["sim_halfwidth"][c]
        color, ls = _config_style(c, i)
        lw = 2.0 if ls == "-" else 1.8
        ax.step(taus, rho, where="post", label=c, color=color, linestyle=ls, lw=lw)
        ax.fill_between(
            taus,
            np.clip(rho - hw, 0, 1),
            np.clip(rho + hw, 0, 1),
            step="post",
            alpha=0.13,
            color=color,
            lw=0,
        )
    ax.set_xscale("log")
    ax.set_xlim(1, taus[-1])
    ax.set_ylim(0, 1.02)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.set_xlabel(r"Performance ratio $\tau$ (CPU time / fastest config on instance)", fontsize=10)
    ax.set_ylabel("Fraction of instances verified", fontsize=10)
    ax.set_title(
        f"Performance profiles with simultaneous 95% bands ({_study_subtitle(res)})",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, which="major", alpha=0.28, linestyle="-", linewidth=0.6)
    ax.grid(True, which="minor", axis="x", alpha=0.12, linestyle=":", linewidth=0.5)
    _style_axes(ax)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        fontsize=9,
        frameon=False,
        title="Config (by SGM rank)",
        title_fontsize=9,
    )
    fig.text(
        0.01,
        -0.04,
        f"Times floored at {PROFILE_FLOOR_S:g} s for ratios. Profiles compare each config "
        "against the best on each instance; non-best curves are not transitive "
        "(Gould & Scott, 2016).",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout()
    svg_name = "performance_profiles.svg"
    png_name = "performance_profiles.png"
    _save_svg(fig, out_dir / svg_name)
    _save_png(fig, out_dir / png_name, dpi=300)
    plt.close(fig)
    return [svg_name, png_name]


def _write_sgm_and_outcomes_figure(res: dict[str, Any], out_dir: Path, plt: Any) -> list[str]:
    t = res.get("tables") or {}
    sgm_all = (t.get("sgm") or {}).get("all")
    outcomes = (t.get("outcomes") or {}).get("all")
    if not sgm_all or not outcomes:
        return []
    configs = _ordered_configs(res)
    tl = float(res["meta"].get("time_limit_s") or 10.0)
    n_inst = max((outcomes[c]["units"] for c in configs if c in outcomes), default=1)
    y = np.arange(len(configs))

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.6, max(4.4, 0.58 * len(configs) + 1.4)),
        sharey=True,
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.14},
    )

    # Panel A: SGM dot-and-whisker on log scale
    sgms = [sgm_all[c]["sgm"] for c in configs]
    los = [sgm_all[c]["lo"] for c in configs]
    his = [sgm_all[c]["hi"] for c in configs]
    xmin = max(0.01, min(los) * 0.62)
    xmax = max(max(his) * 1.45, tl * 1.32)
    mid_log = math.sqrt(xmin * xmax)
    for i, c in enumerate(configs):
        color, _ = _config_style(c, i)
        pt, lo, hi = sgms[i], los[i], his[i]
        ax1.errorbar(
            pt,
            i,
            xerr=[[max(pt - lo, 0.0)], [max(hi - pt, 0.0)]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.0,
            capsize=4,
            markersize=6.5,
            zorder=3,
        )
        lbl = f"{f3(pt)} [{f3(lo)}, {f3(hi)}]"
        if hi > mid_log:
            ax1.text(lo * 0.87, i, lbl, va="center", ha="right", fontsize=8.5, color="#222222")
        else:
            ax1.text(hi * 1.14, i, lbl, va="center", ha="left", fontsize=8.5, color="#222222")
    ax1.axvline(tl, color="#777777", linestyle="--", linewidth=1.0, zorder=1)
    ax1.text(
        tl * 0.93,
        -0.18,
        f"TL = {tl:g} s",
        ha="right",
        va="top",
        fontsize=8.2,
        color="#555555",
    )
    ax1.set_xscale("log")
    ax1.set_xlim(xmin, xmax)
    ax1.set_yticks(y)
    ax1.set_yticklabels(configs, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Shifted geometric mean, CPU s (shift 1 s, 95% CI)", fontsize=9.5)
    ax1.set_title("A. Speed (lower is faster; failures = TL)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, which="major", axis="x", alpha=0.25, linewidth=0.6)
    _style_axes(ax1)

    # Panel B: Stacked horizontal bar chart of outcomes
    cats = [
        ("Verified", "#009E73", lambda d: d["verified"]),
        ("Claimed optimal, failed check", "#E69F00", lambda d: d["claimed_unverified"]),
        ("Time limit", "#56B4E9", lambda d: d["TIME_LIMIT"]),
        (
            "Numerical / other",
            "#D55E00",
            lambda d: d["NUMERICAL"] + d["KILLED"] + d["ERROR"] + d["other"],
        ),
    ]
    left = np.zeros(len(configs), dtype=float)
    for label, color, fn in cats:
        vals = np.array([fn(outcomes[c]) for c in configs], dtype=float)
        ax2.barh(
            y, vals, left=left, height=0.62, color=color, edgecolor="white", lw=0.6, label=label
        )
        for i, v in enumerate(vals):
            if v >= max(11, 0.055 * n_inst):
                txt_col = "white" if color in ("#009E73", "#D55E00") else "#111111"
                ax2.text(
                    left[i] + v / 2.0,
                    i,
                    f"{int(v)}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color=txt_col,
                )
        left += vals
    ax2.set_xlim(0, n_inst)
    ax2.set_xlabel(f"Instances (out of {n_inst})", fontsize=9.5)
    ax2.set_title("B. Verification outcomes (main grid)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, which="major", axis="x", alpha=0.25, linewidth=0.6)
    _style_axes(ax2)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.17),
        ncol=2,
        fontsize=8.5,
        frameon=False,
    )

    fig.suptitle(
        f"Solver speed and independent verification ({_study_subtitle(res)})",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(top=0.86, bottom=0.22)
    png_name = "sgm_and_verification.png"
    _save_png(fig, out_dir / png_name, dpi=300)
    plt.close(fig)
    return [png_name]


def _write_verification_and_sensitivity_figure(
    res: dict[str, Any], out_dir: Path, plt: Any
) -> list[str]:
    t = res.get("tables") or {}
    ver = t.get("verification")
    sens = t.get("sensitivity")
    if not ver or not sens:
        return []

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 6.1), gridspec_kw={"width_ratios": [0.95, 1.15], "wspace": 0.65}
    )

    # Panel A: Verification failure rates across tolerances
    eps_cols = [
        ("1e-4", "fail_1e-04"),
        ("1e-5", "fail_1e-05"),
        ("1e-6", "fail_1e-06"),
        ("1e-8", "fail_1e-08"),
    ]
    x = np.arange(len(eps_cols))
    configs = _ordered_configs(res)
    fo_cfgs = [c for c in configs if c.endswith("pdlp") and c in ver]
    plot_cfgs = fo_cfgs if fo_cfgs else [c for c in configs if c in ver]
    markers = ("o", "s", "^", "D", "v", "P", "X")
    for idx, c in enumerate(plot_cfgs):
        d = ver[c]
        claimed = max(int(d.get("claimed_optimal") or 0), 1)
        rates = [100.0 * int(d.get(k, 0)) / claimed for _, k in eps_cols]
        color, ls = _config_style(c, idx)
        ax1.plot(
            x,
            rates,
            marker=markers[idx % len(markers)],
            markersize=6.5,
            lw=2.0,
            linestyle=ls if ls != ":" else "-",
            color=color,
            label=f"{c} (n={d.get('claimed_optimal', 0)})",
        )
    # Show simplex/IPM baseline if first-order configs were separated
    exact_cfgs = [c for c in configs if c not in plot_cfgs and c in ver]
    if exact_cfgs:
        max_exact = [
            max(
                100.0 * int(ver[c].get(k, 0)) / max(int(ver[c].get("claimed_optimal") or 0), 1)
                for c in exact_cfgs
            )
            for _, k in eps_cols
        ]
        ax1.plot(
            x,
            max_exact,
            marker="D",
            markersize=5.5,
            lw=1.8,
            linestyle="-",
            color="#009E73",
            label="Simplex & IPX max (4 configs)",
        )
    ax1.axvline(2, color="#777777", linestyle="--", lw=1.0, zorder=1)
    ax1.text(
        2.06,
        14.0,
        "Requested\n(no headroom)",
        ha="left",
        va="bottom",
        fontsize=8.2,
        color="#444444",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in eps_cols], fontsize=9.5)
    ax1.set_ylim(-3, 104)
    ax1.set_xlabel("Verification tolerance (looser  <->  tighter)", fontsize=9.5)
    ax1.set_ylabel("Claimed optima failing check (%)", fontsize=9.5)
    ax1.set_title("A. Tolerance headroom on claimed optima", fontsize=10.5, fontweight="bold")
    ax1.grid(True, which="major", axis="y", alpha=0.25, linewidth=0.6)
    _style_axes(ax1)
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white", edgecolor="#dddddd")

    # Panel B: Ranking sensitivity lollipop chart (Kendall's tau)
    items = []
    for k, d in sens.items():
        tau = d.get("tau")
        if tau is None or not math.isfinite(float(tau)):
            continue
        flips = bool(d.get("flipped_significant_pairs"))
        items.append((float(tau), _SHORT_SENS_LABELS.get(k, k), flips))
    items.sort(key=lambda it: (it[0], it[1]))
    ys = np.arange(len(items))
    taus_v = [it[0] for it in items]
    labels = [it[1] for it in items]
    flips_v = [it[2] for it in items]
    xmin = min(0.5, min(taus_v) - 0.1) if taus_v else 0.0
    for i, (tv, fl) in enumerate(zip(taus_v, flips_v, strict=True)):
        col = "#D55E00" if fl else "#0072B2"
        ax2.hlines(i, xmin, tv, color=col, linewidth=2.0, alpha=0.85)
        ax2.plot(tv, i, "o", color=col, markersize=6.5, zorder=3)
        ax2.text(tv + 0.014, i, f"{tv:.2f}", va="center", ha="left", fontsize=8.3, color="#222222")
    ax2.axvline(1.0, color="#888888", linestyle=":", lw=1.0)
    ax2.set_yticks(ys)
    ax2.set_yticklabels(labels, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(xmin, 1.09)
    ax2.set_xlabel(r"Kendall's $\tau$ vs baseline ranking (1.0 = identical)", fontsize=9.5)
    ax2.set_title("B. What changes the ranking", fontsize=10.5, fontweight="bold")
    ax2.grid(True, which="major", axis="x", alpha=0.25, linewidth=0.6)
    _style_axes(ax2)
    # Legend proxies for flip status
    ax2.plot([], [], "o-", color="#D55E00", lw=2, markersize=6, label="Flips Holm-significant pair")
    ax2.plot([], [], "o-", color="#0072B2", lw=2, markersize=6, label="No significant flip")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.46, -0.15),
        ncol=2,
        fontsize=8.5,
        frameon=False,
    )

    fig.suptitle(
        f"Verification headroom and ranking sensitivity ({_study_subtitle(res)})",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(top=0.88, bottom=0.20)
    png_name = "verification_and_sensitivity.png"
    _save_png(fig, out_dir / png_name, dpi=300)
    plt.close(fig)
    return [png_name]


def write_figures(res: dict[str, Any], out_dir: Path) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # optional dependency
        return []
    plt.rcParams["svg.hashsalt"] = "lpbench"
    plt.rcParams["font.family"] = "DejaVu Sans"
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    written.extend(_write_profile_figure(res, out_dir, plt))
    written.extend(_write_sgm_and_outcomes_figure(res, out_dir, plt))
    written.extend(_write_verification_and_sensitivity_figure(res, out_dir, plt))
    return written


def write_units_csv(run: RunData, path: Path) -> None:
    fields = [
        "unit_id",
        "block",
        "instance",
        "k",
        "config",
        "eps",
        "repeat",
        "status",
        "verified_solve",
        "claimed_unverified",
        "solve_cpu_s",
        "solve_wall_s",
        "total_iterations",
        "objective",
        "reference",
        "max_rel",
        "rel_primal",
        "rel_dual",
        "rel_gap",
        "ref_rel_error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        wr = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        wr.writeheader()
        for r in run.records:
            v = r.get("verification") or {}
            row = {k: r.get(k) for k in fields}
            for k in ("rel_primal", "rel_dual", "rel_gap"):
                row[k] = v.get(k)
            for k, val in list(row.items()):
                if isinstance(val, float):
                    row[k] = f"{val:.6g}"
            wr.writerow(row)


def run_options(run: RunData) -> dict[str, Any]:
    """Options of each config in the main block, as the units recorded them."""
    found: dict[str, Any] = {}
    for r in run.records:
        if r["block"] == "main" and r.get("options"):
            found.setdefault(r["config"], r["options"])
    return {c: found[c] for c in run.configs if c in found}


def publish(run_dir: Path, out_dir: Path, B: int | None = None) -> dict[str, Any]:
    run = load_run(run_dir)
    res = build(run, B=B)
    opts = run_options(run)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / "summary.md").write_text(to_markdown(res, opts), encoding="utf-8", newline="\n")
    write_units_csv(run, out_dir / "units.csv")
    write_figures(res, out_dir)
    return res

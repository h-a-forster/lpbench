"""``lpbench report`` on a synthetic run directory: exact values and byte-identical output."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from lpbench import report as R
from lpbench.cli import main

CONFIGS = ["highs-dsimplex", "highs-pdlp", "scip-soplex"]
TL = 10.0


def _rec(
    block: str,
    suite: str,
    i: int,
    cfg: str,
    k: int,
    t: float,
    ok: bool = True,
    status: str = "OPTIMAL",
    eps: float = 1e-6,
    repeat: int = 0,
    wall: float | None = None,
) -> dict:
    inst = f"{suite}/p{i}"
    ver = {e: ok for e in ("1e-04", "1e-06", "1e-08")}
    return {
        "unit_id": f"{block}__{suite}__p{i}__p{k}__{cfg}__e{eps:.0e}__r{repeat}",
        "config_hash": "h",
        "block": block,
        "suite": suite,
        "instance": inst,
        "name": f"p{i}",
        "k": k,
        "config": cfg,
        "eps": eps,
        "repeat": repeat,
        "status": status,
        "solve_cpu_s": t,
        "solve_wall_s": min(t * 1.01, TL) if wall is None else wall,
        "unit_wall_s": t + 0.2,
        "total_iterations": 100 + k,
        "verified_at": ver,
        "floor_limited_at": {},
        "verified_solve": ok and status == "OPTIMAL",
        "claimed_unverified": status == "OPTIMAL" and not ok,
        "max_rel": 1e-9 if ok else 1e-3,
        "reference": 1.0,
        "reference_source": "test",
        "objective": 1.0,
        "ref_rel_error": 0.0,
        "nnz_published": 10 * i,
        "git": "abc",
        "verification": {"rel_primal": 1e-9, "rel_dual": 1e-9, "rel_gap": 1e-9, "has_dual": True},
    }


def make_run(root: Path) -> Path:
    rng = np.random.default_rng(0)
    recs = []
    for suite in ("netlib", "miplib"):
        for i in range(8):
            base = float(rng.lognormal(0, 1))
            for cfg, f in zip(CONFIGS, (1.0, 3.0, 1.5), strict=True):
                t = base * f
                fail = cfg == "highs-pdlp" and i == 0
                recs.append(
                    _rec(
                        "main",
                        suite,
                        i,
                        cfg,
                        0,
                        min(t, TL),
                        ok=not fail,
                        status="TIME_LIMIT" if fail else "OPTIMAL",
                    )
                )
                if i < 3:
                    for k in (1, 2):
                        recs.append(_rec("perm", suite, i, cfg, k, t * (1 + 0.1 * k)))
                if suite == "netlib" and cfg == "highs-pdlp":
                    recs.append(_rec("eps1e-4", suite, i, cfg, 0, t / 2, eps=1e-4))
            if i < 2:
                recs.append(_rec("noise", suite, i, CONFIGS[0], 0, base * 1.05, repeat=1))
    run = root / "run"
    (run / "units").mkdir(parents=True)
    for r in recs:
        (run / "units" / f"{r['unit_id']}.json").write_text(json.dumps(r), encoding="utf-8")
    cfg = {
        "name": "synthetic",
        "configs": CONFIGS,
        "first_order": ["highs-pdlp"],
        "time_limit_s": TL,
        "seed": 7,
        "workers": 3,
        "blocks": [{"name": "main", "eps": 1e-6}, {"name": "eps1e-4", "eps": 1e-4}],
        "stats": {"bootstrap_resamples": 300},
    }
    manifest = {
        "study": "synthetic",
        "config_hash": "h",
        "config": cfg,
        "provenance": {},
        "history": [{"units_total": len(recs)}],
    }
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return run


def _write(run: Path, rec: dict) -> None:
    (run / "units" / f"{rec['unit_id']}.json").write_text(json.dumps(rec), encoding="utf-8")


def test_build_exact_values(tmp_path: Path) -> None:
    run = R.load_run(make_run(tmp_path))
    res = R.build(run)
    t = res["tables"]
    assert res["meta"]["units"] == len(run.records)
    assert t["outcomes"]["all"]["highs-pdlp"]["TIME_LIMIT"] == 2
    assert t["outcomes"]["all"]["highs-dsimplex"]["verified"] == 16
    assert t["primary_ranking"] == ["highs-dsimplex", "scip-soplex", "highs-pdlp"]
    # SGM of highs-dsimplex equals the hand-computed shifted geometric mean of its times
    main = [r for r in run.records if r["block"] == "main" and r["config"] == "highs-dsimplex"]
    times = np.array([r["solve_cpu_s"] for r in main])
    want = math.exp(np.mean(np.log(times + 1.0))) - 1.0
    assert t["sgm"]["all"]["highs-dsimplex"]["sgm"] == pytest.approx(want, rel=1e-5)
    pair = next(
        p for p in t["pairwise"]["all"] if p["a"] == "highs-dsimplex" and p["b"] == "scip-soplex"
    )
    assert pair["ratio"] < 1 and pair["p_holm"] < 0.05
    assert t["profile_points"]["highs-dsimplex"]["1"] == 1.0
    assert t["tolerance"]["highs-pdlp"]["verified_at_1e-4_run"] == 8
    assert t["variability"]["highs-dsimplex"]["instances"] == 6
    assert t["noise"]["highs-dsimplex"]["instances"] == 4
    sens = t["sensitivity"]
    assert sens["(a) trust solver status"]["tau"] == pytest.approx(1.0)
    assert "(e) PAR2" in sens and "(i) wall time instead of CPU time" in sens
    assert res["meta"]["completeness"]["complete"] is True
    # (c) is compared with the netlib-only primary ranking, not the all-instance one
    c = next(v for k, v in sens.items() if k.startswith("(c)"))
    assert c["baseline"] == "netlib only" and sens["(a) trust solver status"]["baseline"] == (
        "primary"
    )
    assert sens["(h) permutation k=0 (subset)"]["baseline"] == "primary"
    assert sens["(h) permutation k=1 (subset)"]["baseline"] == "subset, k=0"


def test_eps_sensitivity_baseline_is_netlib_only(tmp_path: Path) -> None:
    """If netlib alone ranks differently from all instances, the requested-epsilon analysis
    (netlib only) must be compared with the netlib ranking: identical data give tau = 1."""
    run_dir = make_run(tmp_path)
    for suite, t in (("netlib", 0.001), ("miplib", 9.0)):  # scip fastest on netlib only
        for i in range(8):
            p = run_dir / "units" / f"main__{suite}__p{i}__p0__scip-soplex__e1e-06__r0.json"
            r = json.loads(p.read_text(encoding="utf-8"))
            r["solve_cpu_s"] = r["solve_wall_s"] = t
            _write(run_dir, r)
    res = R.build(R.load_run(run_dir))
    sens = res["tables"]["sensitivity"]
    c = next(v for k, v in sens.items() if k.startswith("(c)"))
    g = sens["(g) suite netlib only"]
    assert c["order"] == g["order"] and c["tau"] == pytest.approx(1.0)
    assert g["tau"] < 1.0  # netlib alone differs from the primary ranking


def test_failure_breakdown_examples_and_late_answers(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path)
    # KKT passes but the objective is wrong (trento1-like): must be the top example
    bad = _rec("main", "miplib", 1, "highs-pdlp", 0, 0.5, ok=False)
    bad["max_rel"] = 1e-9
    bad["ref_rel_error"] = 1.0
    bad["verification"] = dict(bad["verification"], primal_residual=15.0, rel_primal_comp=0.9)
    _write(run_dir, bad)
    # primal residual too large
    badp = _rec("main", "miplib", 2, "highs-pdlp", 0, 0.5, ok=False)
    badp["verification"] = dict(badp["verification"], rel_primal=1e-3)
    _write(run_dir, badp)
    # verified, but returned after the wall-time limit: scored as TIME_LIMIT
    late = _rec("main", "miplib", 3, "highs-pdlp", 0, 8.9, wall=10.85)
    _write(run_dir, late)
    res = R.build(R.load_run(run_dir))
    v = res["tables"]["verification"]["highs-pdlp"]
    assert v["examples"][0]["instance"] == "miplib/p1"
    assert v["examples"][0]["primal_residual"] == 15.0
    assert v["failed_criteria"] == {"P": 1, "ref": 1}
    out = res["tables"]["outcomes"]["all"]["highs-pdlp"]
    assert out["TIME_LIMIT"] == 3 and out["claimed_unverified"] == 2
    assert res["meta"]["optimal_after_limit"] == [late["unit_id"]]
    assert res["tables"]["solved_counts"]["highs-pdlp"] == 16 - 2 - 3
    # verification table must agree with outcomes: late answers are TIME_LIMIT, not verified
    assert v["claimed_optimal"] - v["fail_1e-06"] == out["verified"]


def test_significant_pairs_is_symmetric_when_median_log_diff_is_zero() -> None:
    # Pair with >50% ties (median_log_diff == 0) where a is faster by both SGM and signed ranks
    ab = [
        {
            "a": "alpha",
            "b": "beta",
            "ratio": 0.64,
            "median_log_diff": 0.0,
            "wilcoxon_sign": -1,
            "p_holm": 0.03,
        }
    ]
    ba = [
        {
            "a": "beta",
            "b": "alpha",
            "ratio": 1 / 0.64,
            "median_log_diff": 0.0,
            "wilcoxon_sign": 1,
            "p_holm": 0.03,
        }
    ]
    assert R.significant_pairs(ab) == [("alpha", "beta")]
    assert R.significant_pairs(ba) == [("alpha", "beta")]
    # Opposite signs or ratio == 1 or NaN p-value must not be called significant
    bad = [
        {
            "a": "alpha",
            "b": "beta",
            "ratio": 0.64,
            "median_log_diff": 0.0,
            "wilcoxon_sign": 1,
            "p_holm": 0.01,
        },
        {
            "a": "alpha",
            "b": "beta",
            "ratio": 1.0,
            "median_log_diff": 0.0,
            "wilcoxon_sign": -1,
            "p_holm": 0.01,
        },
        {
            "a": "alpha",
            "b": "beta",
            "ratio": 0.5,
            "median_log_diff": -0.5,
            "wilcoxon_sign": -1,
            "p_holm": math.nan,
        },
    ]
    assert R.significant_pairs(bad) == []


def test_small_suite_dynamic_eps_and_pair_count(tmp_path: Path) -> None:
    run = tmp_path / "small"
    (run / "units").mkdir(parents=True)
    cfgs = ["highs-dsimplex", "scip-soplex", "highs-pdlp"]
    recs = [
        _rec("main", "netlib", i, c, 0, 0.2 * (j + 1), eps=1e-4)
        for i in range(2)
        for j, c in enumerate(cfgs)
    ]
    # drop one configs[0] record to verify reference_sources still counts both instances
    recs = [r for r in recs if not (r["instance"] == "netlib/p1" and r["config"] == cfgs[0])]
    for r in recs:
        _write(run, r)
    manifest = {
        "study": "small",
        "config_hash": "h",
        "config": {
            "name": "small",
            "configs": cfgs,
            "first_order": ["highs-pdlp"],
            "time_limit_s": TL,
            "seed": 7,
            "workers": 1,
            "blocks": [{"name": "main", "eps": 1e-4}],
            "stats": {"bootstrap_resamples": 50},
        },
        "provenance": {},
        "history": [{"units_total": 6}],
    }
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    res = R.build(R.load_run(run))
    assert res["meta"]["reference_sources"] == {"test": 2}
    md = R.to_markdown(res, {"highs-dsimplex": {"solver": "simplex"}})
    assert "(3 pairs)" in md and "21 pairs" not in md
    assert "floor-limited at 0.0001" in md or "floor-limited at 1e-4" in md
    assert "nan" not in md.lower()


def test_all_infeasible_instances_raises_report_error(tmp_path: Path) -> None:
    run = tmp_path / "inf"
    (run / "units").mkdir(parents=True)
    for c in CONFIGS:
        _write(run, _rec("main", "netlib", 0, c, 0, 0.1, ok=False, status="INFEASIBLE"))
    manifest = {
        "study": "inf",
        "config_hash": "h",
        "config": {
            "name": "inf",
            "configs": CONFIGS,
            "first_order": [],
            "time_limit_s": TL,
            "seed": 1,
            "workers": 1,
            "blocks": [{"name": "main", "eps": 1e-6}],
        },
        "provenance": {},
        "history": [{"units_total": len(CONFIGS)}],
    }
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(R.ReportError, match="infeasible/unbounded"):
        R.build(R.load_run(run))


def test_short_times_are_left_out_of_gsd(tmp_path: Path) -> None:
    """Time GSDs use raw times and only instances whose every time is >= GSD_MIN_TIME_S."""
    run_dir = make_run(tmp_path)
    run = R.load_run(run_dir)
    res = R.build(run)
    var = res["tables"]["variability"]["highs-dsimplex"]
    perm = [r for r in run.records if r["block"] == "perm" and r["config"] == "highs-dsimplex"]
    main_t = {
        r["instance"]: r["solve_cpu_s"]
        for r in run.records
        if r["block"] == "main" and r["config"] == "highs-dsimplex"
    }
    long_ = {r["instance"] for r in perm}
    long_ = {i for i in long_ if main_t[i] >= R.GSD_MIN_TIME_S}
    assert var["instances_long"] == len(long_) < var["instances"]
    nz = res["tables"]["noise"]["highs-dsimplex"]
    assert nz["instances_long"] <= nz["instances"]


def test_incomplete_run_is_flagged(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = make_run(tmp_path)
    for p in sorted((run_dir / "units").glob("main__miplib__p*__highs-dsimplex__*.json"))[:3]:
        p.unlink()
    res = R.build(R.load_run(run_dir))
    comp = res["meta"]["completeness"]
    assert comp["complete"] is False and comp["missing"] == 3 and comp["main_missing_pairs"] == 3
    out = tmp_path / "pub"
    assert main(["report", str(run_dir), "--publish", str(out)]) == 0
    assert "WARNING: incomplete run" in capsys.readouterr().err
    assert "**Incomplete run:**" in (out / "summary.md").read_text(encoding="utf-8")


def test_late_permutation_is_a_status_flip(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    rec = R.load_run(run).select(block="perm", config="scip-soplex")[0]
    _write(run, rec | {"solve_wall_s": TL + 1.0})
    var = R.build(R.load_run(run), B=50)["tables"]["variability"]
    assert var["scip-soplex"]["status_flips"] == 1 and var["highs-dsimplex"]["status_flips"] == 0


def test_missing_permutation_unit_counts_as_a_failure(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    full = R.build(R.load_run(run), B=50)["tables"]["two_level"]["scip-soplex"]
    rec = R.load_run(run).select(block="perm", config="scip-soplex")[0]
    (run / "units" / f"{rec['unit_id']}.json").unlink()
    part = R.build(R.load_run(run), B=50)["tables"]["two_level"]["scip-soplex"]
    assert part["one_level"][0] == full["one_level"][0]  # k = 0 is untouched
    assert part["two_level"][0] > full["two_level"][0]


def test_wall_column_sees_differences_below_the_cpu_timer_step(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    for cfg, wall in (("highs-dsimplex", 0.001), ("scip-soplex", 0.005)):
        for r in R.load_run(run).select(block="main", config=cfg):
            _write(run, r | {"solve_cpu_s": 0.0, "solve_wall_s": wall})
    pairs = R.build(R.load_run(run), B=20)["tables"]["pairwise"]["all"]
    pair = next(p for p in pairs if {p["a"], p["b"]} == {"highs-dsimplex", "scip-soplex"})
    assert pair["p_holm"] == 1.0 and pair["p_holm_wall"] < 0.05


def test_old_records_are_scored_at_a_tolerance_they_have_no_verdict_for(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    recs = R.load_run(run).select(block="main", config="scip-soplex")
    _write(run, recs[0] | {"max_rel": 2e-6})  # within 1e-5
    _write(run, recs[1] | {"max_rel": 2e-5})  # KKT residual misses 1e-5
    _write(run, recs[2] | {"max_rel": 2e-6, "ref_rel_error": 2e-5})  # reference misses 1e-5
    data = R.load_run(run)
    v = R.build(data, B=20)["tables"]["verification"]["scip-soplex"]
    assert all("1e-05" not in r["verified_at"] for r in data.records)
    assert v["fail_1e-05"] == 2


def test_elapsed_time_spans_the_starts(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    data = R.load_run(run)
    assert R.elapsed_s(data) is None
    rec = data.records[0]
    _write(run, rec | {"finished_at": "2026-10-24T01:22:13Z"})
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    manifest["history"][0]["started"] = "2026-10-24T01:00:50Z"
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert R.elapsed_s(R.load_run(run)) == 1283.0


def test_options_come_from_the_records(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    rec = R.load_run(run).select(block="main", config="highs-pdlp")[0]
    _write(run, rec | {"options": {"as_run": 1}})
    out = tmp_path / "pub"
    R.publish(run, out, B=50)
    assert '- `highs-pdlp`: `{"as_run": 1}`' in (out / "summary.md").read_text(encoding="utf-8")


def test_run_without_a_main_block_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = make_run(tmp_path)
    for rec in R.load_run(run).select(block="main"):
        (run / "units" / f"{rec['unit_id']}.json").unlink()
    assert main(["report", str(run), "--publish", str(tmp_path / "pub")]) == 1
    assert "main" in capsys.readouterr().err
    assert not (tmp_path / "pub").exists()


def test_block_outside_the_analysis_is_flagged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = make_run(tmp_path)
    _write(run, _rec("eps1e-8", "netlib", 0, CONFIGS[0], 0, 1.0, eps=1e-8))
    out = tmp_path / "pub"
    assert main(["report", str(run), "--publish", str(out), "--bootstrap", "50"]) == 0
    assert "blocks not analysed: eps1e-8" in capsys.readouterr().err
    assert "Blocks not analysed:** eps1e-8" in (out / "summary.md").read_text(encoding="utf-8")


def test_publish_is_byte_identical(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    assert main(["report", str(run), "--publish", str(a)]) == 0
    R.publish(run, b)
    for name in ("results.json", "summary.md", "units.csv"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
        assert b"\r" not in (a / name).read_bytes(), name  # LF only, stable under git
    md = (a / "summary.md").read_text(encoding="utf-8")
    assert "## What changes the ranking" in md and "nan" not in md.lower()
    if (a / "performance_profiles.svg").exists():
        assert (a / "performance_profiles.svg").read_bytes() == (
            b / "performance_profiles.svg"
        ).read_bytes()
        assert b"\r" not in (a / "performance_profiles.svg").read_bytes()
        for png in (
            "performance_profiles.png",
            "sgm_and_verification.png",
            "verification_and_sensitivity.png",
        ):
            assert (a / png).exists(), png
            assert (a / png).read_bytes() == (b / png).read_bytes(), png

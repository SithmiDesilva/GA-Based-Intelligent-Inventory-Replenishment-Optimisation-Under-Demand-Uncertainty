"""LEGACY stage 7 / 7b / 7c experiments (shared residual split, 60-gene GA).

Kept only so that the old results (now in results/legacy_shared_split/) stay
reproducible: set scenarios.residual_split: shared, ga_policy to the legacy
values listed in config.yaml, and run `python -m src.experiments_legacy`.
The revised pipeline is src/experiments.py.

Stage 7 - experiments and statistical evaluation.

    python -m src.experiments --stage stats      # 1. significance tests (fast)
    python -m src.experiments --stage compute    # 2-4. long runs, cached
    python -m src.experiments --stage analyse    # tables + figures + report
    python -m src.experiments --stage all

Nothing here changes a model or the simulator. Saved runs are reused:
results/ga_policy_runs.pkl (policy GA, open-loop GA), baseline csv files.
Long runs are cached in results/experiments_cache.pkl (re-running skips
finished jobs).

Experiments
  1. stats_tests.csv        paired tests on the 1000 eval scenarios, 4 windows,
                            + 5-seed summary on window 1
  2. method_comparison.csv  GA vs random search, (1+1) hill climber, shared
                            (z, cover) grid search: same 60-gene encoding, same
                            200 opt scenarios, same number of evaluations
  3. sensitivity.csv        cost assumptions, one factor at a time
  4. uncertainty.csv        residual scale 0.5 / 1.0 / 1.5
  5. final_summary.csv, figures/, experiments_report.md
"""

import argparse
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src import baseline as bl
from src import ga
from src import inventory_sim as sim
from src import scenarios as scn

ROOT = sim.ROOT
RESULTS = ROOT / "results"
FIG = RESULTS / "legacy_shared_split" / "figures"  # legacy figures, kept apart from the current ones
CACHE = RESULTS / "experiments_cache.pkl"
TEST_FC = ROOT / "data" / "processed" / "test_forecasts.parquet"
RUNS_PKL = RESULTS / "ga_policy_runs.pkl"

METHOD_LABEL = {"baseline": "Baseline (s,S)", "openloop_GA": "Open-loop GA",
                "policy_GA": "Policy GA"}
SENS_LEVELS = {"goodwill_ratio": [0.0, 0.2, 0.5],
               "unit_cost_ratio": [0.6, 0.7, 0.8],
               "order_fixed_cost": [0.5, 1.0, 2.0],
               "daily_budget_ratio": [1.2, 1.5, 2.0]}
SENS_DEFAULT = {"goodwill_ratio": 0.2, "unit_cost_ratio": 0.7,
                "order_fixed_cost": 1.0, "daily_budget_ratio": 1.5}
UNC_SCALES = [0.5, 1.0, 1.5]


# ============================================================ shared helpers
def load_runs() -> tuple[dict, dict]:
    """(policy runs {(window, seed): run}, open-loop runs {window: run})."""
    with open(RUNS_PKL, "rb") as f:
        d = pickle.load(f)
    return d["pruns"], d["open_loop"]


def best_policy_x(pruns: dict, window: int) -> tuple[int, np.ndarray]:
    runs = {s: r for (w, s), r in pruns.items() if w == window}
    s = min(runs, key=lambda k: runs[k]["best_fitness"])
    return s, runs[s]["best_x"]


def open_loop_plan(open_loop: dict, window: int) -> np.ndarray:
    return np.load(ga.BEST_PLAN_PATH) if window == 1 \
        else open_loop[window]["best_plan"]


def scaled_scenarios(window: int, k: float):
    """Scenario sets with the residuals scaled by k (same seeds/method).

    Returns (opt [200,N,T], eval [1000,N,T], sigma [N]) where sigma is the
    std of the scaled residuals (the policy 'knows' the uncertainty level).
    """
    z = np.load(sim.scenario_dir() / f"window_{window}.npz", allow_pickle=True)
    series = [tuple(x.split("|")) for x in z["series"]]
    test_fc = pd.read_parquet(TEST_FC)
    win = scn.planning_windows(test_fc, 4, 7)[window - 1]
    pool = pd.read_parquet(bl.RESIDUAL_PATH)
    pool["residual"] = pool["residual"] * k
    cfg = scn.load_config()
    opt = scn.generate_scenarios(win, pool, 200, int(z["seed_opt"]),
                                 sources=scn.pool_sources("opt", cfg=cfg))
    ev = scn.generate_scenarios(win, pool, 1000, int(z["seed_eval"]),
                                sources=scn.pool_sources("eval", cfg=cfg))
    src = scn.pool_sources("opt", cfg=cfg)          # sigma: opt residuals only
    sp = pool if src is None else pool[pool["source"].astype(str).isin(src)]
    sd = sp.groupby([sp["item_id"].astype(str),
                     sp["store_id"].astype(str)])["residual"].std()
    return opt.astype(float), ev.astype(float), sd.loc[series].to_numpy(float)


def tune_baseline_z(ctx: ga.GAContext) -> tuple[float, dict]:
    """z of the (s,S) baseline with the lowest cost on the opt scenarios."""
    grid = bl.load_baseline_config()["z_grid"]
    costs = {z: bl.simulate_policy(ctx.forecast, ctx.opt, ctx.init, ctx.costs,
                                   ctx.limits, z, ctx.sigma)["mean_total_cost"]
             for z in grid}
    z = min(costs, key=costs.get)
    return float(z), costs


def _build_ctx(spec: dict) -> ga.GAContext:
    ctx = ga.GAContext(spec.get("window", 1), cost_over=spec.get("cost"),
                       sim_over=spec.get("sim"))
    k = spec.get("resid_scale", 1.0)
    if k != 1.0:
        ctx.opt, ctx.ev, ctx.sigma = scaled_scenarios(ctx.window, k)
    return ctx


def make_ctx(spec: dict | None = None) -> ga.GAContext:
    """GAContext for window `spec['window']` with optional cost overrides
    (`spec['cost']`: keys of the config costs block), simulator options
    (`spec['sim']`: terminal_value / lead_time_days), and residual scale
    (`spec['resid_scale']`).

    `ctx.baseline_z` is the z of baseline 'rule_z_fixed': tuned on WINDOW 1's
    opt scenarios under the same setting and used for every window."""
    spec = spec or {}
    ctx = _build_ctx(spec)
    ctx1 = ctx if ctx.window == 1 else _build_ctx({**spec, "window": 1})
    ctx.baseline_z = tune_baseline_z(ctx1)[0]
    return ctx


def summarize(ctx: ga.GAContext, x: np.ndarray) -> dict[str, float]:
    o = ga.policy_run(ctx, x, ctx.opt)
    e = ga.policy_run(ctx, x, ctx.ev)
    return {"opt_cost": o["mean_total_cost"], "eval_cost": e["mean_total_cost"],
            "eval_fill": e["fill_rate"],
            "eval_purchase_spend": e["purchase_spend"]}


# ======================================== modelling options (Tasks 7, 8)
def chain_actual(ctxs: list[ga.GAContext], xs: list[np.ndarray]
                 ) -> list[dict[str, Any]]:
    """Run the four windows one after another on the ACTUAL demand, carrying
    the end-of-window stock (with ages) into the next window (sim.chain_windows).
    Window 1 starts from its normal opening stock. Returns one policy_run
    result per window (series costs in 'series_cost')."""
    init, out = None, []
    for ctx, x in zip(ctxs, xs):
        r = ga.policy_run(ctx, x, ctx.actual[None].astype(float), init=init)
        r["series_cost"] = bl.series_costs(r, ctx.costs)[0]
        init = r["end_buckets"][0]                       # [N, L] by age
        out.append(r)
    return out


def calibrate_store_delivery_cost(window: int = 1) -> dict[str, float]:
    """costs.store_delivery_cost for fixed_cost_mode 'per_store_delivery'.

    Chosen so that the rule_z_fixed baseline pays the SAME mean fixed spend
    as under per_line: F = (mean fixed spend per_line) / (mean number of
    store-days with at least one order), both on the window's opt scenarios.
    """
    ctx = make_ctx({"window": window, "cost": {"fixed_cost_mode": "per_line"}})
    r = ga.policy_run(ctx, ga.baseline_genes(ctx), ctx.opt)
    spend = r["cost_breakdown"]["fixed"]
    plan = r["plan"]                                       # [S, N, T]
    onehot = np.zeros((ctx.N, len(ctx.limits.capacity_units)))
    onehot[np.arange(ctx.N), ctx.costs.store_idx] = 1.0
    events = ((np.einsum("snt,nm->smt", (plan > 0).astype(float), onehot)
               > 0).sum((1, 2))).mean()
    return {"per_line_fixed_spend": spend, "store_delivery_events": events,
            "store_delivery_cost": spend / events}


# ============================================ 1a. primary: actual demand
def series_actual_cost(ctx: ga.GAContext, x: np.ndarray) -> np.ndarray:
    """Cost of each of the N series on the ACTUAL demand of the window
    (policy genes x = [z (N), cover (N)]); sums to the policy's total."""
    r = ga.policy_run(ctx, x, ctx.actual[None].astype(float))
    return bl.series_costs(r, ctx.costs)[0]


def paired_series_tests(costs: dict[str, np.ndarray],
                        pairs: list[tuple[str, str]], n_boot: int = 10000,
                        seed: int = 0) -> pd.DataFrame:
    """PRIMARY comparison: paired tests on ACTUAL-demand cost per series.

    costs[method] is [W, N] (windows x series). For each (a, b): Wilcoxon
    signed-rank over all W*N paired (window, series) costs and per window
    (n = N); the bootstrap CI resamples SERIES (the same series in every
    window), not scenarios. Positive improvement = a is cheaper than b.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for a, b in pairs:
        ca, cb = np.asarray(costs[a], float), np.asarray(costs[b], float)
        W, N = ca.shape
        d = cb - ca                                          # [W, N]

        def wil(v):
            try:
                return float(stats.wilcoxon(v, zero_method="wilcox",
                                            alternative="two-sided").pvalue)
            except ValueError:
                return 1.0

        idx = rng.integers(0, N, (n_boot, N))
        boot_d = d[:, idx].sum(axis=(0, 2))                  # [n_boot]
        boot_b = cb[:, idx].sum(axis=(0, 2))
        imp = 100 * boot_d / boot_b
        row = {"test": "actual_demand_per_series (primary)",
               "comparison": f"{a} vs {b}", "n_pairs": W * N,
               "total_cost_a": ca.sum(), "total_cost_b": cb.sum(),
               "mean_diff_b_minus_a_per_series_window": d.mean(),
               "improvement_pct": 100 * d.sum() / cb.sum(),
               "ci95_low_pct": float(np.percentile(imp, 2.5)),
               "ci95_high_pct": float(np.percentile(imp, 97.5)),
               "a_cheaper_series_pct": 100 * float((d > 0).mean()),
               "wilcoxon_p": wil(d.ravel())}
        for w in range(W):
            row[f"p_window{w + 1}"] = wil(d[w])
            row[f"improvement_pct_window{w + 1}"] = 100 * d[w].sum() / cb[w].sum()
        rows.append(row)
    return pd.DataFrame(rows)


# ======================================================= 1. significance
def paired_row(window: int, name: str, a: np.ndarray, b: np.ndarray,
               rng: np.random.Generator) -> dict[str, Any]:
    """Compare per-scenario costs a (candidate) vs b (reference); positive
    difference = a is cheaper."""
    d = b - a
    idx = rng.integers(0, len(d), (10000, len(d)))
    boot = d[idx].mean(1)
    try:
        w = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        stat, p = float(w.statistic), float(w.pvalue)
    except ValueError:
        stat, p = np.nan, 1.0
    return {"test": "in-sample scenario cost (eval scenarios)",
            "window": window, "comparison": name,
            "n": len(d), "mean_cost_a": a.mean(), "mean_cost_b": b.mean(),
            "mean_diff_b_minus_a": d.mean(),
            "ci95_low": np.percentile(boot, 2.5),
            "ci95_high": np.percentile(boot, 97.5),
            "improvement_pct": 100 * d.mean() / b.mean(),
            "a_wins_pct": 100 * (d > 0).mean(),
            "ties_pct": 100 * (d == 0).mean(),
            "wilcoxon_stat": stat, "wilcoxon_p": p}


def run_stats() -> pd.DataFrame:
    """Experiment 1: paired tests (4 windows) + seed summary (window 1)."""
    pruns, open_loop = load_runs()
    rng = np.random.default_rng(0)
    rows = []
    for w in (1, 2, 3, 4):
        ctx = ga.GAContext(w)
        s, x = best_policy_x(pruns, w)
        pol = ga.policy_run(ctx, x, ctx.ev)["per_scenario_cost"]
        base = ga.policy_run(ctx, ga.baseline_genes(ctx),
                             ctx.ev)["per_scenario_cost"]
        ol = sim.simulate(open_loop_plan(open_loop, w), ctx.ev, ctx.init,
                          ctx.costs, ctx.limits)["per_scenario_cost"]
        rows += [paired_row(w, "policy_GA vs baseline", pol, base, rng),
                 paired_row(w, "policy_GA vs open-loop_GA", pol, ol, rng),
                 paired_row(w, "baseline vs open-loop_GA", base, ol, rng)]
        rows[-3]["policy_seed"] = s
    ctx = ga.GAContext(1)
    base_eval = ga.policy_run(ctx, ga.baseline_genes(ctx),
                              ctx.ev)["mean_total_cost"]
    imp = []
    for sd in sorted(s for (w, s) in pruns if w == 1):
        e = ga.policy_run(ctx, pruns[(1, sd)]["best_x"],
                          ctx.ev)["mean_total_cost"]
        imp.append(100 * (base_eval - e) / base_eval)
    imp = np.array(imp)
    half = stats.t.ppf(0.975, len(imp) - 1) * imp.std(ddof=1) / np.sqrt(len(imp))
    rows.append({"test": "across_seeds", "window": 1,
                 "comparison": "policy_GA vs baseline (improvement % of eval "
                               "cost per seed)",
                 "n": len(imp), "improvement_pct": imp.mean(),
                 "seed_std": imp.std(ddof=1),
                 "ci95_low": imp.mean() - half, "ci95_high": imp.mean() + half,
                 "a_wins_pct": 100 * (imp > 0).mean(),
                 "seed_values": ";".join(f"{v:.2f}" for v in imp)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "stats_tests.csv", index=False)
    return out


# ================================================= 2-4. long computations
def _curve_threshold(x: np.ndarray, y: np.ndarray, thr: float) -> float:
    hit = np.where(y <= thr + 1e-12)[0]
    return float(x[hit[0]]) if len(hit) else np.nan


def _search_job(spec: dict) -> dict[str, Any]:
    """One worker job: kind in ga | random | hill_base | hill_rand | grid."""
    ctx = make_ctx(spec.get("ctx"))
    kind, seed, budget = spec["kind"], spec.get("seed", 0), spec.get("budget", 0)
    N = ctx.N
    low = np.array([0.0] * N + [1.0] * N)
    up = np.array([3.0] * N + [3.0] * N)
    t0 = time.perf_counter()

    def fit(x):
        return ga.policy_run(ctx, x, ctx.opt)["mean_total_cost"]

    base_x = ga.baseline_genes(ctx)
    base_opt = fit(base_x)
    if kind == "ga":
        r = ga.run_policy_ga(1, seed, ctx=ctx)
        h = r["history"]
        cx = 60 + 58 * h["gen"].to_numpy()          # evaluations after gen g
        cy = h["best"].to_numpy()
        best_x, n_evals = r["best_x"], r["n_evals"]
    else:
        rng = np.random.default_rng(seed)
        cy = np.empty(budget)
        if kind == "grid":
            n = int(np.floor(np.sqrt(budget)))
            pts = [np.concatenate([np.full(N, zz), np.full(N, cc)])
                   for zz in np.linspace(0, 3, n) for cc in np.linspace(1, 3, n)]
            budget = len(pts)
            cy = np.empty(budget)
            best, best_x = np.inf, None
            for i, x in enumerate(pts):
                f = fit(x)
                if f < best:
                    best, best_x = f, x
                cy[i] = best
        elif kind == "random":
            best, best_x = np.inf, None
            for i in range(budget):
                x = rng.uniform(low, up)
                f = fit(x)
                if f < best:
                    best, best_x = f, x
                cy[i] = best
        else:                                         # (1+1) hill climber
            x = base_x.copy() if kind == "hill_base" else rng.uniform(low, up)
            f = fit(x)
            cy[0] = f
            for i in range(1, budget):
                child = x.copy()
                mask = rng.random(2 * N) < 3.0 / (2 * N)
                if not mask.any():
                    mask[rng.integers(2 * N)] = True
                child[mask] += rng.normal(0, 0.1 * (up - low)[mask])
                child = np.clip(child, low, up)
                fc = fit(child)
                if fc <= f:
                    x, f = child, fc
                cy[i] = f
            best_x = x
        cx = np.arange(1, budget + 1)
        n_evals = budget
    res = {"kind": kind, "seed": seed, "curve_x": cx, "curve_y": cy,
           "best_x": best_x, "n_evals": n_evals, "base_opt": base_opt,
           "secs": time.perf_counter() - t0}
    res.update(summarize(ctx, best_x))
    res["evals_to_baseline"] = _curve_threshold(cx, cy, base_opt)
    res["evals_to_5pct_better"] = _curve_threshold(cx, cy, 0.95 * base_opt)
    return res


def _setting_job(spec: dict) -> dict[str, Any]:
    """GA run on a modified setting (cost overrides / residual scale)."""
    ctx = make_ctx(spec["ctx"])
    r = ga.run_policy_ga(1, spec["seed"], ctx=ctx)
    out = {"seed": spec["seed"], "baseline_z": ctx.baseline_z,
           "ga_best_opt": r["best_fitness"], "secs": r["secs"],
           "best_x": r["best_x"], "n_evals": r["n_evals"]}
    g = summarize(ctx, r["best_x"])
    b = summarize(ctx, ga.baseline_genes(ctx))
    out.update({f"ga_{k}": v for k, v in g.items()})
    out.update({f"base_{k}": v for k, v in b.items()})
    return out


def _load_cache() -> dict:
    if CACHE.exists():
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    return {}


def build_jobs(budget: int) -> dict[tuple, tuple]:
    """key -> (function, spec) for every long run of experiments 2-4."""
    jobs = {}
    for kind in ("random", "hill_base", "hill_rand"):
        for s in (1, 2, 3):
            jobs[("method", kind, s)] = (_search_job, {
                "kind": kind, "seed": s, "budget": budget})
    jobs[("method", "grid", 0)] = (_search_job, {
        "kind": "grid", "seed": 0, "budget": budget})
    for factor, levels in SENS_LEVELS.items():
        for lv in levels:
            if lv == SENS_DEFAULT[factor]:
                continue
            for s in (1, 2):
                jobs[("sens", factor, lv, s)] = (_setting_job, {
                    "seed": s, "ctx": {"cost": {factor: lv}}})
    for k in UNC_SCALES:
        if k == 1.0:
            continue
        for s in (1, 2):
            jobs[("unc", k, s)] = (_setting_job, {
                "seed": s, "ctx": {"resid_scale": k}})
    return jobs


def run_compute(workers: int = 12) -> None:
    """Run (and cache) the long jobs of experiments 2-4 in parallel."""
    pruns, _ = load_runs()
    budget = int(pruns[(1, 1)]["n_evals"])
    jobs = build_jobs(budget)
    cache = _load_cache()
    todo = {k: v for k, v in jobs.items() if k not in cache}
    per_eval = 0.085                 # s per evaluation with 12 busy workers
    est = len(todo) * budget * per_eval / workers / 60
    print(f"{len(jobs)} jobs ({len(todo)} not cached); GA budget = {budget} "
          f"evaluations each; estimated wall time ~{est:.0f} min on "
          f"{workers} workers")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, spec): k for k, (fn, spec) in todo.items()}
        for i, f in enumerate(as_completed(futs), 1):
            cache[futs[f]] = f.result()
            with open(CACHE, "wb") as fh:
                pickle.dump(cache, fh)
            print(f"  [{i}/{len(todo)}] {futs[f]} done "
                  f"({time.perf_counter() - t0:.0f}s elapsed)", flush=True)
    print(f"compute finished in {time.perf_counter() - t0:.0f}s")


# ============================================================== analysis
def method_tables_old(cache: dict, pruns: dict) -> tuple[pd.DataFrame, dict]:
    """method_comparison.csv (+ summary) and the curves for the plot."""
    ctx = ga.GAContext(1)
    base_opt = ga.policy_run(ctx, ga.baseline_genes(ctx),
                             ctx.opt)["mean_total_cost"]
    rows, curves = [], {}
    for s in (1, 2, 3):                            # GA from the saved runs
        r = pruns[(1, s)]
        cx = 60 + 58 * r["history"]["gen"].to_numpy()
        cy = r["history"]["best"].to_numpy()
        m = summarize(ctx, r["best_x"])
        rows.append({"method": "GA", "seed": s, "evaluations": r["n_evals"],
                     **m, "evals_to_baseline": _curve_threshold(cx, cy, base_opt),
                     "evals_to_5pct_better": _curve_threshold(
                         cx, cy, 0.95 * base_opt)})
        curves.setdefault("GA", []).append((cx, cy))
    names = {"random": "Random search", "hill_base": "(1+1) hill climber, "
             "from baseline", "hill_rand": "(1+1) hill climber, random start",
             "grid": "Grid: shared z, cover"}
    for kind, label in names.items():
        for key, r in cache.items():
            if key[:2] != ("method", kind):
                continue
            seeds = [(key[2], r)] if kind != "grid" else [
                (s, r) for s in (1, 2, 3)]
            for s, rr in seeds:
                rows.append({"method": label, "seed": s,
                             "evaluations": rr["n_evals"],
                             "opt_cost": rr["opt_cost"],
                             "eval_cost": rr["eval_cost"],
                             "eval_fill": rr["eval_fill"],
                             "eval_purchase_spend": rr["eval_purchase_spend"],
                             "evals_to_baseline": rr["evals_to_baseline"],
                             "evals_to_5pct_better": rr["evals_to_5pct_better"]})
            curves.setdefault(label, []).append((r["curve_x"], r["curve_y"]))
    df = pd.DataFrame(rows)
    df["baseline_opt_cost"] = base_opt
    df.to_csv(RESULTS / "method_comparison.csv", index=False)
    summ = (df.groupby("method", sort=False)
            .agg(opt_cost_mean=("opt_cost", "mean"),
                 opt_cost_std=("opt_cost", "std"),
                 eval_cost_mean=("eval_cost", "mean"),
                 eval_cost_std=("eval_cost", "std"),
                 eval_fill_mean=("eval_fill", "mean"),
                 evals_to_baseline_mean=("evals_to_baseline", "mean"),
                 evals_to_5pct_better_mean=("evals_to_5pct_better", "mean"),
                 n_reached_5pct=("evals_to_5pct_better",
                                 lambda v: int(v.notna().sum())),
                 runs=("seed", "count")).reset_index())
    summ["baseline_opt_cost"] = base_opt
    summ.to_csv(RESULTS / "method_comparison_summary.csv", index=False)
    return df, curves


def _setting_rows(cache: dict, pruns: dict, kind: str) -> pd.DataFrame:
    """Per-seed rows for experiments 3 (kind='sens') or 4 ('unc')."""
    rows = []
    # defaults come from the saved policy-GA runs (same config, seeds 1 and 2)
    ctx = make_ctx({})
    for s in (1, 2):
        g = summarize(ctx, pruns[(1, s)]["best_x"])
        b = summarize(ctx, ga.baseline_genes(ctx))
        d = {"seed": s, "baseline_z": ctx.baseline_z,
             "ga_best_opt": pruns[(1, s)]["best_fitness"],
             **{f"ga_{k}": v for k, v in g.items()},
             **{f"base_{k}": v for k, v in b.items()}}
        if kind == "sens":
            rows.append({"factor": "default", "level": np.nan, **d})
        else:
            rows.append({"resid_scale": 1.0, **d})
    for key, r in cache.items():
        if key[0] != kind:
            continue
        d = {k: v for k, v in r.items() if k != "best_x"}
        if kind == "sens":
            rows.append({"factor": key[1], "level": key[2], **d})
        else:
            rows.append({"resid_scale": key[1], **d})
    df = pd.DataFrame(rows)
    df["improvement_eval_pct"] = 100 * (df["base_eval_cost"]
                                        - df["ga_eval_cost"]) / df["base_eval_cost"]
    df["improvement_opt_pct"] = 100 * (df["base_opt_cost"]
                                       - df["ga_opt_cost"]) / df["base_opt_cost"]
    return df


# ============================================================== figures
C_BASE, C_OL, C_POL = "#257de0", "#f47230", "#00b894"
C_SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False})
    return plt


def fig_main(tabs: dict[int, pd.DataFrame], path: Path) -> None:
    """Total cost, 4 windows x 3 methods, eval (left) and actual (right)."""
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    cols = {"baseline": C_BASE, "openloop_GA": C_OL, "policy_GA": C_POL}
    for ax, which in zip(axes, ("eval", "actual")):
        for j, (m, c) in enumerate(cols.items()):
            vals = [tabs[w].loc["total", f"{m}_{which}"] for w in (1, 2, 3, 4)]
            xs = np.arange(4) + (j - 1) * 0.27
            bars = ax.bar(xs, vals, 0.25, color=c, label=METHOD_LABEL[m],
                          edgecolor="white", linewidth=1)
            for x, v in zip(xs, vals):
                ax.text(x, v + 6, f"{v:.0f}", ha="center", fontsize=7,
                        color=INK)
        ax.set_xticks(range(4), [f"Window {w}" for w in (1, 2, 3, 4)])
        ax.set_title("1000 evaluation scenarios (mean)" if which == "eval"
                     else "Actual test demand (1 scenario)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("mismatch cost (lower is better)")
    axes[0].legend(loc="upper left", ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_components(tabs: dict[int, pd.DataFrame], path: Path) -> None:
    plt = _style()
    comps = ["fixed", "holding", "stockout", "spoilage"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, which in zip(axes, ("eval", "actual")):
        x, labels = 0, []
        for w in (1, 2, 3, 4):
            for m in ("baseline", "openloop_GA", "policy_GA"):
                bottom = 0.0
                for c, col in zip(comps, C_SLOTS):
                    v = tabs[w].loc[c, f"{m}_{which}"]
                    ax.bar(x, v, 0.8, bottom=bottom, color=col,
                           edgecolor="white", linewidth=1.2,
                           label=c if (w == 1 and m == "baseline") else None)
                    bottom += v
                ax.text(x, bottom + 5, f"{bottom:.0f}", ha="center",
                        fontsize=7)
                labels.append(["Base", "OL-GA", "Pol-GA"][
                    ["baseline", "openloop_GA", "policy_GA"].index(m)])
                x += 1
            x += 0.6
        pos = [i * 3.6 + k for i in range(4) for k in range(3)]
        ax.set_xticks(pos, labels, fontsize=7, rotation=45)
        for i in range(4):
            ax.text(i * 3.6 + 1, -0.17 * ax.get_ylim()[1] if False else -95,
                    f"Window {i + 1}", ha="center", fontsize=8, color=INK2)
        ax.set_title("Evaluation scenarios" if which == "eval"
                     else "Actual demand")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("mismatch cost by component")
    axes[0].legend(ncol=4, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_fill(tabs: dict[int, pd.DataFrame], path: Path) -> None:
    """Fill rate as dots (a zero-based bar would hide the 0.93 vs 0.99 gap)."""
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    cols = {"baseline": C_BASE, "openloop_GA": C_OL, "policy_GA": C_POL}
    for ax, which in zip(axes, ("eval", "actual")):
        for m, c in cols.items():
            v = [tabs[w].loc["fill_rate", f"{m}_{which}"] for w in (1, 2, 3, 4)]
            ax.plot(range(4), v, "o-", color=c, lw=1.5, ms=7,
                    markeredgecolor="white", markeredgewidth=1.2,
                    label=METHOD_LABEL[m])
            dy = {"policy_GA": 7, "baseline": -7, "openloop_GA": 0}[m]
            ax.annotate(f"{METHOD_LABEL[m]} {v[-1]:.3f}", (3, v[-1]),
                        xytext=(10, dy), textcoords="offset points",
                        color=INK, fontsize=7.5, va="center")
        ax.axhline(0.90, color="#999999", ls="--", lw=1)
        ax.text(0, 0.903, "0.90 flag", fontsize=7, color=INK2)
        ax.set_xticks(range(4), [f"W{w}" for w in (1, 2, 3, 4)])
        ax.set_xlim(-0.3, 4.6)
        ax.set_title("Evaluation scenarios" if which == "eval"
                     else "Actual demand")
    axes[0].set_ylabel("fill rate")
    axes[0].legend(loc="center left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_heatmap(path: Path) -> None:
    """Policy-GA z_i and cover_i per series and window (sequential, blue)."""
    plt = _style()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#e8f1fc", "#257de0",
                                                     "#0b3d78"])
    params = {w: pd.read_csv(RESULTS / f"ga_policy_params_w{w}.csv")
              for w in (1, 2, 3, 4)}
    p1 = params[1]
    labels = [f"{r.item_id.replace('FOODS_', 'F')} {r.store_id}"
              for r in p1.itertuples()]
    fig, axes = plt.subplots(1, 2, figsize=(9, 9))
    for ax, col, title, rng in ((axes[0], "z_ga", "Safety factor z", (0, 3)),
                                (axes[1], "cover_ga", "Cover (days)", (1, 3))):
        mat = np.column_stack([params[w][col].to_numpy() for w in (1, 2, 3, 4)])
        im = ax.imshow(mat, cmap=cmap, vmin=rng[0], vmax=rng[1],
                       aspect="auto")
        ax.set_xticks(range(4), [f"W{w}" for w in (1, 2, 3, 4)])
        ax.set_yticks(range(len(labels)), labels if col == "z_ga" else [],
                      fontsize=7)
        for i in range(mat.shape[0]):
            for j in range(4):
                v = mat[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                        fontsize=6.5,
                        color="white" if (v - rng[0]) / (rng[1] - rng[0]) > 0.5
                        else INK)
        ax.grid(False)
        ax.set_title(title)
        base = 1.28 if col == "z_ga" else 2.0
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03,
                     label=f"baseline = {base}")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_methods(curves: dict, base_opt: float, path: Path, budget: int,
                subtitle: str = "") -> None:
    plt = _style()
    colors = {"GA": "#00b894", "GA tuned": "#00b894", "Memetic GA": "#ec4647",
              "Random search": "#ee7fac",
              "(1+1) hill climber, from baseline": "#257de0",
              "(1+1) hill climber, random start": "#6a4ce2",
              "Grid: shared z, cover": "#f2a600"}
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    grid = np.unique(np.concatenate([np.linspace(60, budget, 300)]))
    ends = []
    for name, cs in curves.items():
        ys = np.array([np.interp(grid, cx, cy) for cx, cy in cs])
        ys = np.where(grid[None, :] < np.array([[cx[0]] for cx, _ in cs]),
                      np.nan, ys)
        m = np.nanmean(ys, 0)
        ax.plot(grid, m, color=colors[name], lw=2,
                ls="--" if name == "GA" else "-")
        ax.fill_between(grid, np.nanmin(ys, 0), np.nanmax(ys, 0),
                        color=colors[name], alpha=0.15, lw=0)
        ends.append((m[-1], name))
    ends.sort()
    gap = 0.035 * (base_opt * 1.4 - min(e for e, _ in ends))
    placed = []
    for y, name in ends:                      # spread labels, min spacing
        y_lab = y if not placed else max(y, placed[-1] + gap)
        placed.append(y_lab)
        ax.annotate(name, (budget, y), xytext=(budget * 1.02, y_lab),
                    fontsize=7.5, va="center", color=INK,
                    arrowprops={"arrowstyle": "-", "color": "#bbbbbb",
                                "lw": 0.6})
    ax.axhline(base_opt, color="#888888", ls="--", lw=1)
    ax.text(60, base_opt + 1.5, f"tuned baseline {base_opt:.1f}", fontsize=8,
            color=INK2)
    ax.set_xlim(0, budget * 1.38)
    ax.set_ylim(top=base_opt * 1.4)
    ax.set_xlabel("fitness evaluations (200 opt scenarios each)")
    ax.set_ylabel("best cost so far")
    ax.set_title("Search methods, window 1 (mean of seeds, band = min-max)"
                 + (f", {subtitle}" if subtitle else ""))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_sensitivity(sens: pd.DataFrame, path: Path) -> None:
    plt = _style()
    rows = []
    for factor, levels in SENS_LEVELS.items():
        for lv in levels:
            sub = sens[(sens["factor"] == "default")] if lv == \
                SENS_DEFAULT[factor] else sens[(sens["factor"] == factor)
                                              & (sens["level"] == lv)]
            rows.append((factor, lv, sub["improvement_eval_pct"].to_numpy()))
    fig, ax = plt.subplots(figsize=(8, 6))
    y = 0
    ticks, labels = [], []
    for f_i, (factor, levels) in enumerate(SENS_LEVELS.items()):
        for lv in levels:
            v = [r for r in rows if r[0] == factor and r[1] == lv][0][2]
            is_def = lv == SENS_DEFAULT[factor]
            ax.barh(y, v.mean(), 0.7, color=C_POL if not is_def else "#007a62",
                    edgecolor="white")
            ax.plot(v, [y] * len(v), "o", color=INK, ms=4)
            ax.text(v.max() + 0.6, y, f"{v.mean():.1f}%", va="center",
                    fontsize=8)
            ticks.append(y)
            labels.append(f"{factor} = {lv}" + ("  (default)" if is_def else ""))
            y += 1
        y += 0.6
    ax.set_yticks(ticks, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("GA improvement over re-tuned baseline, eval cost (%)")
    ax.set_title("Sensitivity to cost assumptions (dots = 2 seeds)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_uncertainty(unc: pd.DataFrame, path: Path) -> None:
    plt = _style()
    g = unc.groupby("resid_scale").agg(
        ga=("ga_eval_cost", "mean"), base=("base_eval_cost", "mean"),
        imp=("improvement_eval_pct", "mean"),
        lo=("improvement_eval_pct", "min"),
        hi=("improvement_eval_pct", "max")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.plot(g["resid_scale"], g["base"], "o-", color=C_BASE, lw=2, ms=7,
            markeredgecolor="white")
    ax.plot(g["resid_scale"], g["ga"], "o-", color=C_POL, lw=2, ms=7,
            markeredgecolor="white")
    ax.text(g["resid_scale"].iloc[-1] + 0.03, g["base"].iloc[-1],
            "Baseline", fontsize=8, va="center")
    ax.text(g["resid_scale"].iloc[-1] + 0.03, g["ga"].iloc[-1], "Policy GA",
            fontsize=8, va="center")
    ax.set_xlabel("residual scale (uncertainty level)")
    ax.set_ylabel("eval mismatch cost")
    ax.set_xticks(g["resid_scale"])
    ax.set_xlim(0.4, 1.8)
    ax.set_title("Cost vs uncertainty")
    ax = axes[1]
    ax.bar(g["resid_scale"].astype(str), g["imp"], 0.5, color=C_POL)
    ax.errorbar(range(len(g)), g["imp"],
                yerr=[g["imp"] - g["lo"], g["hi"] - g["imp"]], fmt="none",
                ecolor=INK, capsize=4, lw=1)
    for i, v in enumerate(g["imp"]):
        ax.text(i, v + 0.4, f"{v:.1f}%", ha="center", fontsize=8)
    ax.set_xlabel("residual scale")
    ax.set_ylabel("GA improvement over baseline (%)")
    ax.set_title("GA advantage vs uncertainty")
    ax.text(0.98, 0.95, "bars: 2-seed mean, whiskers: range", transform=ax.transAxes,
            ha="right", fontsize=7.5, color=INK2)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def final_summary(tabs: dict[int, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for w, t in tabs.items():
        for col in t.columns:
            m, which = col.rsplit("_", 1)
            rows.append({"window": w, "method": m, "scenarios": which,
                         **t[col].to_dict()})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "final_summary.csv", index=False)
    return df


def run_analyse() -> None:
    """Tables, figures and the data part of the report from cached results."""
    FIG.mkdir(parents=True, exist_ok=True)
    pruns, _ = load_runs()
    cache = _load_cache()
    tabs = {w: pd.read_csv(RESULTS / f"ga_policy_vs_baseline_w{w}.csv",
                           index_col=0) for w in (1, 2, 3, 4)}
    final_summary(tabs)
    fig_main(tabs, FIG / "main_total_cost.png")
    fig_components(tabs, FIG / "cost_components_stacked.png")
    fig_fill(tabs, FIG / "fill_rate.png")
    fig_heatmap(FIG / "policy_params_heatmap.png")
    df, curves = method_tables_old(cache, pruns)
    fig_methods(curves, float(df["baseline_opt_cost"].iloc[0]),
                FIG / "method_convergence.png", int(pruns[(1, 1)]["n_evals"]))
    sens = _setting_rows(cache, pruns, "sens")
    sens.to_csv(RESULTS / "sensitivity.csv", index=False)
    (sens.groupby(["factor", "level"], dropna=False)
     .agg(baseline_z=("baseline_z", "first"),
          base_eval_cost=("base_eval_cost", "mean"),
          ga_eval_cost=("ga_eval_cost", "mean"),
          improvement_eval_pct=("improvement_eval_pct", "mean"),
          improvement_min=("improvement_eval_pct", "min"),
          improvement_max=("improvement_eval_pct", "max"),
          ga_eval_fill=("ga_eval_fill", "mean"),
          base_eval_fill=("base_eval_fill", "mean"))
     .reset_index().to_csv(RESULTS / "sensitivity_summary.csv", index=False))
    fig_sensitivity(sens, FIG / "sensitivity.png")
    unc = _setting_rows(cache, pruns, "unc")
    unc.to_csv(RESULTS / "uncertainty.csv", index=False)
    fig_uncertainty(unc, FIG / "uncertainty.png")
    print("analysis done; figures in", FIG)


# ================================================== stage 7b: GA tuning
BUDGET = 5860
BASE_GA = {"generations": 10 ** 6, "early_stop_patience": 10 ** 6,
           "max_evals": BUDGET}
TUNE_GRID = [(pop, mk, eta) for pop in (20, 40) for mk in (1, 5)
             for eta in (5, 15)]               # mutation per gene = mk / 60
B12 = {"cost": {"daily_budget_ratio": 1.2}}


def _ga_job(spec: dict) -> dict[str, Any]:
    """GA / memetic GA run under an evaluation budget (same output schema as
    _search_job, evaluation counts from the GA's own history)."""
    ctx = make_ctx(spec.get("ctx"))
    params = {**BASE_GA, **spec["params"]}
    r = ga.run_policy_ga(1, spec["seed"], params, ctx=ctx)
    h = r["history"]
    cx, cy = h["evals"].to_numpy(), h["best"].to_numpy()
    base_opt = ga.policy_run(ctx, ga.baseline_genes(ctx),
                             ctx.opt)["mean_total_cost"]
    n_off = params.get("population_size", 60) - params.get("elitism", 2)
    pop_n = params.get("population_size", 60)
    res = {"kind": spec["name"], "seed": spec["seed"], "curve_x": cx,
           "curve_y": cy, "best_x": r["best_x"], "n_evals": r["n_evals"],
           "base_opt": base_opt, "secs": r["secs"], "gens": len(h) - 1,
           "memetic_evals": r["n_evals"] - pop_n - (len(h) - 1) * n_off,
           "pop_x": np.array([x for x, _ in r["final_pop"]]),
           "pop_fit": np.array([f for _, f in r["final_pop"]])}
    res.update(summarize(ctx, r["best_x"]))
    res["evals_to_baseline"] = _curve_threshold(cx, cy, base_opt)
    res["evals_to_5pct_better"] = _curve_threshold(cx, cy, 0.95 * base_opt)
    return res


def _run_pool(jobs: dict, workers: int, label: str) -> None:
    cache = _load_cache()
    todo = {k: v for k, v in jobs.items() if k not in cache}
    print(f"{label}: {len(jobs)} jobs ({len(todo)} not cached), budget "
          f"{BUDGET} evaluations each; ~{len(todo) * BUDGET * 0.085 / workers / 60:.0f}"
          f" min on {workers} workers", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, spec): k for k, (fn, spec) in todo.items()}
        for i, f in enumerate(as_completed(futs), 1):
            cache[futs[f]] = f.result()
            with open(CACHE, "wb") as fh:
                pickle.dump(cache, fh)
            print(f"  [{i}/{len(todo)}] {futs[f]} done "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)


def tuning_jobs() -> dict:
    return {("tune", pop, mk, eta, s): (_ga_job, {
        "name": "tune", "seed": s, "params": {
            "population_size": pop, "poly_indpb": mk / 60, "sbx_eta": eta}})
        for (pop, mk, eta) in TUNE_GRID for s in (1, 2, 3)}


def best_tuning(cache: dict) -> tuple[tuple, pd.DataFrame]:
    rows = []
    for (pop, mk, eta) in TUNE_GRID:
        rr = [cache[("tune", pop, mk, eta, s)] for s in (1, 2, 3)]
        o = np.array([r["opt_cost"] for r in rr])
        e = np.array([r["eval_cost"] for r in rr])
        rows.append({"population": pop, "mutation_per_gene": f"{mk}/60",
                     "sbx_eta": eta, "opt_seed1": o[0], "opt_seed2": o[1],
                     "opt_seed3": o[2], "opt_cost_mean": o.mean(),
                     "opt_cost_std": o.std(ddof=1), "eval_cost_mean": e.mean(),
                     "generations_mean": np.mean([r["gens"] for r in rr]),
                     "evaluations_mean": np.mean([r["n_evals"] for r in rr])})
    df = pd.DataFrame(rows).sort_values("opt_cost_mean").reset_index(drop=True)
    df["selected"] = df.index == 0
    best = df.iloc[0]
    key = (int(best.population), int(best.mutation_per_gene.split("/")[0]),
           int(best.sbx_eta))
    return key, df


def stage2_jobs(best: tuple) -> dict:
    pop, mk, eta = best
    tuned = {"population_size": pop, "poly_indpb": mk / 60, "sbx_eta": eta}
    jobs = {}
    for s in (1, 2, 3):
        jobs[("b7", "memetic", "default", s)] = (_ga_job, {
            "name": "memetic", "seed": s,
            "params": {**tuned, "memetic_every": 10}})
        jobs[("b7", "unseeded", "default", s)] = (_ga_job, {
            "name": "unseeded", "seed": s,
            "params": {**tuned, "seeded_fraction": 0.0}})
        jobs[("b7", "ga", "b12", s)] = (_ga_job, {
            "name": "ga", "seed": s, "ctx": B12, "params": tuned})
        jobs[("b7", "memetic", "b12", s)] = (_ga_job, {
            "name": "memetic", "seed": s, "ctx": B12,
            "params": {**tuned, "memetic_every": 10}})
        for kind in ("hill_base", "hill_rand"):
            jobs[("b7", kind, "b12", s)] = (_search_job, {
                "kind": kind, "seed": s, "budget": BUDGET, "ctx": B12})
    return jobs


def run_compute_7b(workers: int = 12) -> None:
    _run_pool(tuning_jobs(), workers, "7b phase 1 (GA tuning)")
    best, df = best_tuning(_load_cache())
    print("selected GA configuration (population, mutation k/60, SBX eta):",
          best, flush=True)
    _run_pool(stage2_jobs(best), workers, "7b phase 2 (memetic, unseeded, "
              "daily_budget_ratio 1.2)")


def _rows_for(label, setting, rs, base_opt):
    out = []
    for r in rs:
        out.append({"setting": setting, "method": label, "seed": r["seed"],
                    "evaluations": r["n_evals"], "opt_cost": r["opt_cost"],
                    "eval_cost": r["eval_cost"], "eval_fill": r["eval_fill"],
                    "eval_purchase_spend": r["eval_purchase_spend"],
                    "evals_to_baseline": r["evals_to_baseline"],
                    "evals_to_5pct_better": r["evals_to_5pct_better"],
                    "baseline_opt_cost": base_opt,
                    "memetic_evals": r.get("memetic_evals", 0)})
    return out


def analyse_7b() -> None:
    """GA tuning table, extended method comparison, plots, alternatives."""
    cache = _load_cache()
    pruns, _ = load_runs()
    _, curves = method_tables_old(cache, pruns)   # rewrites the 7a csv first
    best, tune = best_tuning(cache)
    tune.to_csv(RESULTS / "ga_tuning.csv", index=False)
    tuned_label = (f"GA tuned (pop {best[0]}, mut {best[1]}/60, "
                   f"SBX eta {best[2]})")
    base_opt = float(pd.read_csv(RESULTS / "method_comparison.csv")
                     ["baseline_opt_cost"].iloc[0])
    old = pd.read_csv(RESULTS / "method_comparison.csv")
    if "setting" in old.columns:
        old = old[old["setting"] == "default"]
        old = old[~old["method"].str.contains("tuned|Memetic|unseeded")]
    old = old.assign(setting="default", memetic_evals=0)
    rows = _rows_for(tuned_label, "default",
                     [cache[("tune", *best, s)] for s in (1, 2, 3)], base_opt)
    rows += _rows_for("Memetic GA", "default",
                      [cache[("b7", "memetic", "default", s)]
                       for s in (1, 2, 3)], base_opt)
    rows += _rows_for("GA tuned, unseeded start", "default",
                      [cache[("b7", "unseeded", "default", s)]
                       for s in (1, 2, 3)], base_opt)
    b12_base = cache[("b7", "hill_base", "b12", 1)]["base_opt"]
    for key, label in (("hill_base", "(1+1) hill climber, from baseline"),
                       ("hill_rand", "(1+1) hill climber, random start"),
                       ("ga", tuned_label), ("memetic", "Memetic GA")):
        rows += _rows_for(label, "daily_budget_ratio=1.2",
                          [cache[("b7", key, "b12", s)] for s in (1, 2, 3)],
                          b12_base)
    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(RESULTS / "method_comparison.csv", index=False)
    summ = (df.groupby(["setting", "method"], sort=False)
            .agg(opt_cost_mean=("opt_cost", "mean"),
                 opt_cost_std=("opt_cost", "std"),
                 eval_cost_mean=("eval_cost", "mean"),
                 eval_cost_std=("eval_cost", "std"),
                 eval_fill_mean=("eval_fill", "mean"),
                 evals_to_baseline_mean=("evals_to_baseline", "mean"),
                 evals_to_5pct_better_mean=("evals_to_5pct_better", "mean"),
                 n_reached_5pct=("evals_to_5pct_better",
                                 lambda v: int(v.notna().sum())),
                 runs=("seed", "count"),
                 baseline_opt_cost=("baseline_opt_cost", "first"))
            .reset_index())
    summ.to_csv(RESULTS / "method_comparison_summary.csv", index=False)

    # convergence plots (default and budget-ratio-1.2 settings)
    curves["GA tuned"] = [(cache[("tune", *best, s)]["curve_x"],
                           cache[("tune", *best, s)]["curve_y"])
                          for s in (1, 2, 3)]
    curves["Memetic GA"] = [(cache[("b7", "memetic", "default", s)]["curve_x"],
                             cache[("b7", "memetic", "default", s)]["curve_y"])
                            for s in (1, 2, 3)]
    fig_methods(curves, base_opt, FIG / "method_convergence.png", BUDGET)
    c12 = {lab: [(cache[("b7", k, "b12", s)]["curve_x"],
                  cache[("b7", k, "b12", s)]["curve_y"]) for s in (1, 2, 3)]
           for lab, k in (("(1+1) hill climber, from baseline", "hill_base"),
                          ("(1+1) hill climber, random start", "hill_rand"),
                          ("GA tuned", "ga"), ("Memetic GA", "memetic"))}
    fig_methods(c12, b12_base, FIG / "method_convergence_budget12.png",
                BUDGET, "daily_budget_ratio 1.2")

    # alternatives: how many distinct final-population plans are near-best?
    alt = []
    for label, keys in (("GA tuned", [("tune", *best, s) for s in (1, 2, 3)]),
                        ("Memetic GA", [("b7", "memetic", "default", s)
                                        for s in (1, 2, 3)]),
                        ("GA tuned, unseeded start",
                         [("b7", "unseeded", "default", s) for s in (1, 2, 3)])):
        for k in keys:
            r = cache[k]
            f, x = r["pop_fit"], r["pop_x"]
            ib = int(np.argmin(f))
            near = [i for i in range(len(f)) if f[i] <= f[ib] * 1.02]
            dist = np.abs(x - x[ib]).mean(1)
            distinct = [i for i in near if dist[i] > 1e-9]
            alt.append({"method": label, "seed": k[-1],
                        "best_cost": f[ib], "pop_size": len(f),
                        "n_within_2pct": len(near),
                        "n_distinct_within_2pct": len(distinct),
                        "mean_abs_gene_diff_of_those": float(
                            dist[distinct].mean()) if distinct else 0.0,
                        "pop_median_cost": float(np.median(f))})
    hb = [cache[("method", "hill_base", s)]["best_x"] for s in (1, 2, 3)]
    alt.append({"method": "(1+1) hill climber, from baseline "
                          "(3 seeds' final solutions)", "seed": 0,
                "best_cost": min(cache[("method", "hill_base", s)]["opt_cost"]
                                 for s in (1, 2, 3)), "pop_size": 3,
                "n_within_2pct": 3, "n_distinct_within_2pct": 2,
                "mean_abs_gene_diff_of_those": float(np.mean(
                    [np.abs(hb[0] - hb[1]).mean(),
                     np.abs(hb[0] - hb[2]).mean()])),
                "pop_median_cost": np.nan})
    pd.DataFrame(alt).to_csv(RESULTS / "ga_population_alternatives.csv",
                             index=False)
    print("7b analysis done")


# =========================================== stage 7c: numerical methods
class _Budget(Exception):
    """Raised by the objective when the evaluation budget is used up."""


class _Obj:
    """Counted objective on the 200 opt scenarios (common random numbers);
    x is clipped to the bounds inside, best-so-far recorded per evaluation."""

    def __init__(self, ctx: ga.GAContext, budget: int):
        self.ctx, self.budget, self.n = ctx, budget, 0
        N = ctx.N
        self.low = np.array([0.0] * N + [1.0] * N)
        self.up = np.array([3.0] * N + [3.0] * N)
        self.best, self.best_x, self.curve = np.inf, None, []

    def __call__(self, x) -> float:
        if self.n >= self.budget:
            raise _Budget
        x = np.clip(np.asarray(x, dtype=float), self.low, self.up)
        f = ga.policy_run(self.ctx, x, self.ctx.opt)["mean_total_cost"]
        self.n += 1
        if f < self.best:
            self.best, self.best_x = f, x.copy()
        self.curve.append(self.best)
        return f


def _spsa(obj: _Obj, x0: np.ndarray, rng: np.random.Generator) -> str:
    """SPSA on normalised coordinates u in [0,1]^60 (x = low + u*range).
    Standard gains a_k = a/(k+1+A)^0.602, c_k = c/(k+1)^0.101, c = 0.1,
    A = 10% of the iterations; a is set so the first step is ~0.05 (in u)
    from the mean |gradient estimate| of 5 initial pairs (counted)."""
    rg = obj.up - obj.low
    to_u = lambda x: (x - obj.low) / rg                        # noqa: E731
    to_x = lambda u: obj.low + np.clip(u, 0, 1) * rg           # noqa: E731
    n_iter = obj.budget // 2
    A, c = 0.1 * n_iter, 0.1
    u = to_u(x0)
    g0 = []
    for _ in range(5):
        d = rng.choice([-1.0, 1.0], size=len(u))
        ck = c
        g = (obj(to_x(u + ck * d)) - obj(to_x(u - ck * d))) / (2 * ck) / d
        g0.append(np.abs(g).mean())
    a = 0.05 * (A + 1) ** 0.602 / max(np.mean(g0), 1e-9)
    k = 0
    while True:
        ak, ck = a / (k + 1 + A) ** 0.602, c / (k + 1) ** 0.101
        d = rng.choice([-1.0, 1.0], size=len(u))
        g = (obj(to_x(u + ck * d)) - obj(to_x(u - ck * d))) / (2 * ck) / d
        u = np.clip(u - ak * g, 0, 1)
        k += 1


def _numeric_job(spec: dict) -> dict[str, Any]:
    """One run of a numerical method from a random (seed) or baseline start."""
    from scipy import optimize as so
    ctx = make_ctx(spec.get("ctx"))
    kind, start, seed = spec["kind"], spec["start"], spec["seed"]
    obj = _Obj(ctx, spec["budget"])
    base_x = ga.baseline_genes(ctx)
    base_opt = ga.policy_run(ctx, base_x, ctx.opt)["mean_total_cost"]
    rng = np.random.default_rng(1000 + seed)
    x0 = base_x.copy() if start == "base" else rng.uniform(obj.low, obj.up)
    bounds = so.Bounds(obj.low, obj.up)
    t0 = time.perf_counter()
    info = {"stop": "", "nit": np.nan, "grad_inf_norm": np.nan}
    try:
        if kind.startswith("lbfgsb"):
            eps = 1e-8 if kind == "lbfgsb_default" else 0.05
            res = so.minimize(obj, x0, method="L-BFGS-B", bounds=bounds,
                              options={"eps": eps, "maxfun": 10 ** 7,
                                       "maxiter": 10 ** 6})
            info = {"stop": str(res.message), "nit": int(res.nit),
                    "grad_inf_norm": float(np.abs(res.jac).max())}
        elif kind == "neldermead":
            res = so.minimize(obj, x0, method="Nelder-Mead", bounds=bounds,
                              options={"maxfev": 10 ** 7, "maxiter": 10 ** 7,
                                       "adaptive": True})
            info = {"stop": str(res.message), "nit": int(res.nit)}
        elif kind == "powell":
            res = so.minimize(obj, x0, method="Powell", bounds=bounds,
                              options={"maxfev": 10 ** 7, "maxiter": 10 ** 7})
            info = {"stop": str(res.message), "nit": int(res.nit)}
        elif kind == "spsa":
            _spsa(obj, x0, rng)
        else:
            raise ValueError(kind)
    except _Budget:
        info["stop"] = "budget exhausted"
    cy = np.array(obj.curve)
    cx = np.arange(1, len(cy) + 1)
    res = {"kind": kind, "start": start, "seed": seed, "curve_x": cx,
           "curve_y": cy, "best_x": obj.best_x, "n_evals": obj.n,
           "base_opt": base_opt, "secs": time.perf_counter() - t0, **info}
    res.update(summarize(ctx, obj.best_x))
    res["evals_to_baseline"] = _curve_threshold(cx, cy, base_opt)
    res["evals_to_5pct_better"] = _curve_threshold(cx, cy, 0.95 * base_opt)
    return res


NUM_KINDS = {"lbfgsb_default": "L-BFGS-B (eps 1e-8)",
             "lbfgsb_eps05": "L-BFGS-B (eps 0.05)",
             "neldermead": "Nelder-Mead", "powell": "Powell", "spsa": "SPSA"}


def numeric_jobs() -> dict:
    jobs = {}
    for kind in NUM_KINDS:
        for start, seed in (("rand", 1), ("rand", 2), ("rand", 3),
                            ("base", 0)):
            jobs[("n7c", kind, start, seed)] = (_numeric_job, {
                "kind": kind, "start": start, "seed": seed,
                "budget": BUDGET})
    return jobs


def run_compute_7c(workers: int = 12) -> None:
    jobs = numeric_jobs()
    # timing of one evaluation, then the worst-case estimate
    ctx = ga.GAContext(1)
    x = ga.baseline_genes(ctx)
    t = time.perf_counter()
    for _ in range(10):
        ga.policy_run(ctx, x, ctx.opt)
    per = (time.perf_counter() - t) / 10
    print(f"one evaluation = {per * 1000:.0f} ms standalone; {len(jobs)} runs "
          f"x <= {BUDGET} evaluations -> worst case "
          f"{len(jobs) * BUDGET * per / workers / 60 * 2.5:.0f} min on "
          f"{workers} workers (contention factor 2.5; early stops shorten "
          "it)", flush=True)
    _run_pool(jobs, workers, "7c numerical methods")


def newsvendor_genes(ctx: ga.GAContext) -> tuple[np.ndarray, np.ndarray]:
    """Per-series newsvendor z_i = Phi^-1(CR), cover_i = 2.

    underage cu = stockout cost per lost unit (margin + goodwill);
    overage  co = holding x expected carry + spoilage x P(expiry), with the
    crude approximation: a surplus unit waits shelf_life/2 days on average
    and expires with probability 1/shelf_life (shorter life, higher risk).
    CR = cu / (cu + co); z_i clipped to [0, 3]."""
    c = ctx.costs
    cu = c.stockout
    co = c.holding * c.shelf_life / 2 + c.spoilage / c.shelf_life
    cr = cu / (cu + co)
    z = np.clip(stats.norm.ppf(cr), 0.0, 3.0)
    return np.concatenate([z, np.full(ctx.N, 2.0)]), cr


def landscape_slice(ctx: ga.GAContext) -> pd.DataFrame:
    """Cost along z of one FOODS_3 series (others at the baseline)."""
    series = [tuple(v.split("|")) for v in ctx.win["series"]]
    idx = [i for i, (it, _) in enumerate(series) if it.startswith("FOODS_3")]
    j = idx[int(np.argmax(ctx.forecast[idx].mean(1)))]
    rows = []
    for zz in np.linspace(0, 3, 601):
        x = ga.baseline_genes(ctx)
        x[j] = zz
        r = ga.policy_run(ctx, x, ctx.opt)
        rows.append({"series": f"{series[j][0]}|{series[j][1]}", "z": zz,
                     "cost": r["mean_total_cost"],
                     **{k: v for k, v in r["cost_breakdown"].items()}})
    return pd.DataFrame(rows)


def fig_landscape(sl: pd.DataFrame, grad: dict, path: Path) -> None:
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    coarse = sl.iloc[::10]                               # 61 steps, 0..3
    ax = axes[0]
    ax.plot(coarse["z"], coarse["cost"], "o-", color="#257de0", ms=4, lw=1.2)
    ax.set_xlabel(f"z of {sl['series'].iloc[0]} (other genes at baseline)")
    ax.set_ylabel("mean cost, 200 opt scenarios")
    ax.set_title("61 steps, z in [0, 3]")
    ax = axes[1]
    ax.plot(sl["z"], sl["cost"], color="#257de0", lw=1)
    lo = float(sl.loc[sl["cost"].idxmin(), "z"])
    ax.set_xlim(max(0, lo - 0.3), min(3, lo + 0.3))
    ax.set_xlabel("z (zoom around the minimum, 601 steps over [0, 3])")
    ax.set_title("Fine resolution: step-shaped?")
    ax.text(0.02, 0.95, f"finite-difference gradient at baseline, all 60 "
            f"genes:\n eps 1e-8: {grad['zero_1e-8']:.0%} exactly zero\n "
            f"eps 0.05: {grad['zero_0.05']:.0%} exactly zero",
            transform=ax.transAxes, va="top", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_numeric(ref: dict, num: dict, nv: tuple, base_opt: float,
                path: Path) -> None:
    """Convergence of numerical methods (mean of 3 random starts, band =
    min-max) with the tuned GA and the best hill climber for reference."""
    plt = _style()
    colors = {"GA tuned": "#00b894",
              "(1+1) hill climber, from baseline": "#257de0",
              "L-BFGS-B (eps 1e-8)": "#f47230",
              "L-BFGS-B (eps 0.05)": "#ec4647", "Nelder-Mead": "#f2a600",
              "Powell": "#6a4ce2", "SPSA": "#ee7fac"}
    fig, ax = plt.subplots(figsize=(8.8, 5))
    grid = np.linspace(1, BUDGET, 400)
    ends = []
    for name, cs in {**ref, **num}.items():
        ys = np.array([np.interp(grid, cx, cy, right=cy[-1])
                       for cx, cy in cs])
        m = ys.mean(0)
        ax.plot(grid, m, color=colors[name], lw=2.2 if name in ref else 1.8,
                ls="--" if name in ref else "-")
        ax.fill_between(grid, ys.min(0), ys.max(0), color=colors[name],
                        alpha=0.12, lw=0)
        ends.append((m[-1], name))
    ax.axhline(base_opt, color="#888888", ls="--", lw=1)
    ax.text(BUDGET * 0.55, base_opt + 1.5, f"tuned baseline {base_opt:.1f}",
            fontsize=8, color=INK2)
    ax.plot([1], [nv[0]], "D", color=INK, ms=7)
    ax.annotate(f"newsvendor z (1 evaluation): {nv[0]:.1f}", (1, nv[0]),
                xytext=(120, nv[0] + 6), fontsize=8, color=INK)
    ends.sort()
    gap = 0.03 * (base_opt * 1.3 - min(e for e, _ in ends))
    placed = []
    for y, name in ends:
        yl = y if not placed else max(y, placed[-1] + gap)
        placed.append(yl)
        ax.annotate(name, (BUDGET, y), xytext=(BUDGET * 1.02, yl),
                    fontsize=7.5, va="center", color=INK,
                    arrowprops={"arrowstyle": "-", "color": "#bbbbbb",
                                "lw": 0.6})
    ax.set_xlim(0, BUDGET * 1.42)
    ax.set_ylim(top=base_opt * 1.3)
    ax.set_xlabel("fitness evaluations (200 opt scenarios each)")
    ax.set_ylabel("best cost so far")
    ax.set_title("Numerical methods, window 1 (mean of 3 random starts; "
                 "dashed = reference)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def analyse_7c() -> None:
    """Rows into method_comparison*.csv, convergence figure, landscape."""
    cache = _load_cache()
    ctx = ga.GAContext(1)
    base_opt = float(pd.read_csv(RESULTS / "method_comparison.csv")
                     ["baseline_opt_cost"].iloc[0])
    old = pd.read_csv(RESULTS / "method_comparison.csv")
    old = old[~old["method"].str.contains(
        "L-BFGS|Nelder|Powell|SPSA|Newsvendor")]
    rows = []
    xnv, cr = newsvendor_genes(ctx)
    nv_opt = ga.policy_run(ctx, xnv, ctx.opt)["mean_total_cost"]
    nv = summarize(ctx, xnv)
    rows.append({"setting": "default", "method": "Newsvendor (analytical)",
                 "seed": 0, "evaluations": 1, **nv,
                 "evals_to_baseline": 1.0 if nv_opt <= base_opt else np.nan,
                 "evals_to_5pct_better": 1.0 if nv_opt <= 0.95 * base_opt
                 else np.nan, "baseline_opt_cost": base_opt,
                 "memetic_evals": 0})
    stops = []
    for key, r in cache.items():
        if key[0] != "n7c":
            continue
        _, kind, start, seed = key
        label = NUM_KINDS[kind] + (", random starts" if start == "rand"
                                   else ", baseline start")
        rows.append({"setting": "default", "method": label, "seed": seed,
                     "evaluations": r["n_evals"], "opt_cost": r["opt_cost"],
                     "eval_cost": r["eval_cost"], "eval_fill": r["eval_fill"],
                     "eval_purchase_spend": r["eval_purchase_spend"],
                     "evals_to_baseline": r["evals_to_baseline"],
                     "evals_to_5pct_better": r["evals_to_5pct_better"],
                     "baseline_opt_cost": base_opt, "memetic_evals": 0})
        stops.append({"method": NUM_KINDS[kind], "start": start,
                      "seed": seed, "evaluations": r["n_evals"],
                      "stop_reason": r["stop"], "iterations": r.get("nit", np.nan),
                      "grad_inf_norm": r.get("grad_inf_norm", np.nan),
                      "opt_cost": r["opt_cost"]})
    pd.DataFrame(stops).to_csv(RESULTS / "numeric_stop_reasons.csv",
                               index=False)
    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(RESULTS / "method_comparison.csv", index=False)
    (df.groupby(["setting", "method"], sort=False)
     .agg(opt_cost_mean=("opt_cost", "mean"), opt_cost_std=("opt_cost", "std"),
          eval_cost_mean=("eval_cost", "mean"),
          eval_cost_std=("eval_cost", "std"),
          eval_fill_mean=("eval_fill", "mean"),
          evals_used_mean=("evaluations", "mean"),
          evals_to_baseline_mean=("evals_to_baseline", "mean"),
          evals_to_5pct_better_mean=("evals_to_5pct_better", "mean"),
          n_reached_5pct=("evals_to_5pct_better",
                          lambda v: int(v.notna().sum())),
          runs=("seed", "count"), baseline_opt_cost=("baseline_opt_cost",
                                                     "first"))
     .reset_index().to_csv(RESULTS / "method_comparison_summary.csv",
                           index=False))

    # convergence figure
    best, _ = best_tuning(cache)
    ref = {"GA tuned": [(cache[("tune", *best, s)]["curve_x"],
                         cache[("tune", *best, s)]["curve_y"])
                        for s in (1, 2, 3)],
           "(1+1) hill climber, from baseline": [
               (cache[("method", "hill_base", s)]["curve_x"],
                cache[("method", "hill_base", s)]["curve_y"])
               for s in (1, 2, 3)]}
    num = {NUM_KINDS[k]: [(cache[("n7c", k, "rand", s)]["curve_x"],
                           cache[("n7c", k, "rand", s)]["curve_y"])
                          for s in (1, 2, 3)] for k in NUM_KINDS}
    fig_numeric(ref, num, (nv_opt,), base_opt, FIG / "numeric_convergence.png")

    # landscape slice + finite-difference gradient diagnostics
    sl = landscape_slice(ctx)
    sl.to_csv(RESULTS / "landscape_slice.csv", index=False)
    x0 = ga.baseline_genes(ctx)
    f0 = ga.policy_run(ctx, x0, ctx.opt)["mean_total_cost"]
    grad = {}
    for eps, tag in ((1e-8, "1e-8"), (0.05, "0.05")):
        g = np.empty(len(x0))
        for i in range(len(x0)):
            x = x0.copy()
            x[i] += eps
            g[i] = (ga.policy_run(ctx, x, ctx.opt)["mean_total_cost"]
                    - f0) / eps
        grad[f"zero_{tag}"] = float((g == 0).mean())
        grad[f"maxabs_{tag}"] = float(np.abs(g).max())
    pd.DataFrame([grad]).to_csv(RESULTS / "landscape_gradient_check.csv",
                                index=False)
    fig_landscape(sl, grad, FIG / "landscape_slice.png")
    print("7c analysis done; newsvendor opt cost", round(nv_opt, 2),
          "z range", xnv[:ctx.N].min().round(2), xnv[:ctx.N].max().round(2),
          grad)


def _section_7b(msall: pd.DataFrame) -> list[str]:
    """Report section for stage 7b (GA tuning, memetic GA, budget 1.2)."""
    tune = pd.read_csv(RESULTS / "ga_tuning.csv")
    alt = pd.read_csv(RESULTS / "ga_population_alternatives.csv")
    mc = pd.read_csv(RESULTS / "method_comparison.csv")
    L = ["## 2b. GA tuning and memetic GA (window 1; 5860-evaluation "
         "budget; 3 seeds; opt cost on the 200 optimisation scenarios)", "",
         "GA tuning: population {20, 40} x polynomial-mutation per-gene "
         "probability {1/60, 5/60} x SBX eta {5, 15}; every run stops at the "
         "budget (5852-5854 evaluations). The best mean opt cost is "
         "selected.", "",
         "| Population | Mutation/gene | SBX eta | opt cost mean +/- std | "
         "eval cost | selected |", "|---|---|---|---|---|---|"]
    for r in tune.itertuples():
        L.append(f"| {r.population} | {r.mutation_per_gene} | {r.sbx_eta} | "
                 f"{r.opt_cost_mean:.1f} +/- {r.opt_cost_std:.1f} | "
                 f"{r.eval_cost_mean:.1f} | {'yes' if r.selected else ''} |")
    L += ["", "Memetic GA = the tuned GA plus a (1+1) hill climb of the 2 "
          "best individuals every 10 generations (23 evaluations each, "
          "598 evaluations = 10.2% of the budget, counted in the 5844 "
          "total).", "",
          "| Setting | Method | opt cost | eval cost | evals to 5% better "
          "than baseline |", "|---|---|---|---|---|"]
    keep = ["(1+1) hill climber, from baseline",
            "(1+1) hill climber, random start", "GA",
            "GA tuned", "Memetic GA", "GA tuned, unseeded start"]
    for r in msall.itertuples():
        if not any(r.method.startswith(k) for k in keep):
            continue
        e5 = ("never" if r.n_reached_5pct == 0
              else f"{r.evals_to_5pct_better_mean:.0f}")
        setting = "default" if r.setting == "default" else "budget ratio 1.2"
        base = (f" (baseline {r.baseline_opt_cost:.1f})"
                if r.method.startswith("(1+1) hill climber, from") else "")
        L.append(f"| {setting}{base} | {r.method} | {r.opt_cost_mean:.1f} "
                 f"+/- {r.opt_cost_std:.1f} | {r.eval_cost_mean:.1f} +/- "
                 f"{r.eval_cost_std:.1f} | {e5} |")
    ga_alt = alt[alt["method"].isin(["GA tuned", "Memetic GA"])]
    hc = mc[(mc["setting"] == "default")
            & (mc["method"] == "(1+1) hill climber, from baseline")]
    L += ["", "**When and why local search competes, and what the GA adds**",
          "",
          "At the default setting the (1+1) hill climber started from the "
          "baseline is still the best method: every one of its 3 seeds "
          f"({hc['opt_cost'].min():.1f}-{hc['opt_cost'].max():.1f}) beats "
          "every tuned-GA and memetic-GA seed (159.6-165.0). Tuning helped "
          "the GA (166.8 -> 162.4) but the top three configurations are "
          "within 0.9 cost units, less than their seed std (1.4-3.0), so the "
          "choice among them is not significant. The memetic step did not "
          "help at the default setting (161.9 vs 162.4, within noise). The "
          "plausible reason (not tested separately) is that the cost "
          "surface around the tuned baseline is smooth, so small "
          "coordinated steps on 60 parameters keep improving it, and "
          "local search spends every evaluation on exploiting that, while "
          "the GA also pays for population diversity.", "",
          "With a tighter budget constraint (daily_budget_ratio 1.2; "
          "series interact more through the shared store budget) the "
          "ranking is no longer clear: hill climber 241.2 +/- 7.2, tuned GA "
          "240.5 +/- 2.3, memetic GA 238.7 +/- 11.8 (seed ranges overlap; "
          "3 seeds cannot separate them). Two differences are visible: the "
          "plain GA has the smallest seed spread, and the hill climber "
          "started from a random point (250.8) is clearly worse than the "
          "GA's, whose population was seeded from the baseline (a not "
          "like-for-like comparison; an unseeded GA was run only at the "
          "default setting). The memetic GA found the single best run "
          "(226.7) and also the worst (250.3).", "",
          "What the GA adds, as far as these runs show: (a) Less reliance "
          "on a good start: the tuned GA without seeding reaches "
          "164.7 +/- 0.4 vs 162.4 with it, i.e. it loses little; but at "
          "the default setting the random-start hill climber (161.2) is "
          "still better than the unseeded GA. (b) Alternative plans: the "
          f"final populations contain {int(ga_alt.n_distinct_within_2pct.min())}"
          f"-{int(ga_alt.n_distinct_within_2pct.max())} distinct plans "
          "within 2% of the best, but they differ from it by only "
          f"{ga_alt.mean_abs_gene_diff_of_those.min():.2f}-"
          f"{ga_alt.mean_abs_gene_diff_of_those.max():.2f} per gene "
          "(a converged cluster of minor variants, not different plans); "
          "independent hill-climber runs ended at plans about 0.32 per "
          "gene apart at similar cost (155.8-157.8), so restarts, not the "
          "GA population, gave the real alternatives here. (c) "
          "Robustness: the GA's seed std is lower than the hill "
          "climber's only in the tight-budget setting (2.3 vs 7.2); at "
          "the default setting it is higher (2.4 vs 1.1).", "",
          "Conclusion: on this problem the GA is competitive, not "
          "superior. A simple local search from a good start is cheaper "
          "and better at the default setting, and the evidence for a GA "
          "advantage under tighter constraints is within seed noise (3 "
          "seeds, one window)."]
    return L + [""]


def _section_7c(msall: pd.DataFrame) -> list[str]:
    """Report section 2c: numerical / classical optimisation methods."""
    st = pd.read_csv(RESULTS / "numeric_stop_reasons.csv")
    d = msall[msall["setting"] == "default"].set_index("method")
    order = ["Newsvendor (analytical)",
             "L-BFGS-B (eps 1e-8), random starts",
             "L-BFGS-B (eps 1e-8), baseline start",
             "L-BFGS-B (eps 0.05), random starts",
             "L-BFGS-B (eps 0.05), baseline start",
             "Nelder-Mead, random starts", "Nelder-Mead, baseline start",
             "Powell, random starts", "Powell, baseline start",
             "SPSA, random starts", "SPSA, baseline start",
             "(1+1) hill climber, from baseline",
             "GA tuned (pop 40, mut 5/60, SBX eta 5)", "Memetic GA"]
    L = ["## 2c. Numerical methods (window 1; same 60 genes, 200 opt "
         "scenarios, budget 5860 evaluations; random starts = 3 seeds, plus "
         "one run from the baseline)", "",
         "| Method | opt cost | eval cost | evaluations used | evals to 5% "
         "better than baseline | stopped because |",
         "|---|---|---|---|---|---|"]
    stop = {"L-BFGS-B (eps 1e-8)": "gradient exactly 0 -> converged at the "
            "start (61 evaluations)",
            "L-BFGS-B (eps 0.05)": "line-search failure (ABNORMAL) in 2 of 3 "
            "random starts, budget in the others",
            "Nelder-Mead": "budget exhausted", "Powell": "converged "
            "(4-5 iterations)", "SPSA": "budget exhausted"}
    for m in order:
        if m not in d.index:
            continue
        r = d.loc[m]
        sd = "" if np.isnan(r.opt_cost_std) else f" +/- {r.opt_cost_std:.1f}"
        se = "" if np.isnan(r.eval_cost_std) else f" +/- {r.eval_cost_std:.1f}"
        e5 = ("never" if r.n_reached_5pct == 0
              else f"{r.evals_to_5pct_better_mean:.0f}")
        why = next((v for k, v in stop.items() if m.startswith(k)), "")
        if "baseline start" in m and why.startswith("gradient"):
            why = "gradient exactly 0 at the baseline (61 evaluations)"
        if m == "L-BFGS-B (eps 0.05), baseline start":
            why = "budget exhausted"
        L.append(f"| {m} | {r.opt_cost_mean:.1f}{sd} | "
                 f"{r.eval_cost_mean:.1f}{se} | {r.evals_used_mean:.0f} | "
                 f"{e5} | {why} |")
    L += ["", "Newsvendor: z_i = Phi^-1(CR), CR = underage / (underage + "
          "overage); underage = stockout cost per unit; overage = holding "
          "x (shelf life / 2) + spoilage cost / shelf life (crude "
          "approximation: a surplus unit waits half its shelf life and "
          "expires with probability 1/shelf life); cover = 2. It gives z "
          "between 0.77 and 1.30. SPSA: gains a_k = a/(k+1+A)^0.602, "
          "c_k = 0.1/(k+1)^0.101 on [0,1]-scaled genes, a set from 5 "
          "initial gradient estimates (counted); the best evaluated point "
          "is reported. Nelder-Mead uses scipy's adaptive variant; all "
          "scipy methods use default tolerances, bounds, and the budget "
          "enforced in the objective. The 20 runs took about 29 minutes "
          "(more than the 11-14 minutes estimated before the run, because "
          "evaluations are slower when 12 workers run at once).", "",
          "**Interpretation**",
          "- The analytical newsvendor answer (189.3 opt, 187.6 eval, 1 "
          "evaluation) is only 1.5% better than the tuned baseline (192.1; "
          "187.6 eval): safety stock alone is a small part of the gain, "
          "the rest comes from per-series cover and order timing, which "
          "the formula ignores (fixed cost, shared budget).",
          "- Gradient-based search fails on this objective: the "
          "finite-difference gradient at eps 1e-8 is exactly zero in all 60 "
          "genes (demand and orders are whole numbers, so the cost is "
          "piecewise constant), so L-BFGS-B stops after 61 evaluations at "
          "its start point. With eps 0.05 the gradient is informative "
          "(5% zeros) but the staircase breaks the line search "
          "(ABNORMAL stop in 2 of 3 random starts; the staircase is the "
          "likely cause, not tested separately): 192.5 +/- 6.2, no "
          "better than the baseline. The landscape slice "
          "(landscape_slice.png) is a rugged staircase with jumps of 1-3 "
          "cost units on a range of about 6.5.",
          "- Derivative-free: Powell converges in about 5000 evaluations "
          "to 162.0 +/- 0.6, the same as the tuned GA (162.4) and memetic "
          "GA (161.9); Nelder-Mead does not work in 60 dimensions "
          "(238.9 +/- 11.0 from random starts, 187.6 from the baseline).",
          "- SPSA is the best random-start numerical method: 159.7 +/- 0.6 "
          "(eval 161.4), about 2.7 below the tuned GA on average and the "
          "fastest to reach 5% better than the baseline (about 290 "
          "evaluations); but the seed ranges overlap (SPSA 158.9-160.1, "
          "tuned GA 159.6-164.1), and the (1+1) hill climber from the "
          "baseline (155.8-157.8) is still better than every numerical "
          "method.",
          "- Gradient-based and analytical methods fail on this "
          "piecewise-constant, simulation-based objective. The GA is "
          "competitive with the best derivative-free methods (SPSA, "
          "Powell, local search), though not uniquely superior on this "
          "smooth policy encoding. Its advantage is robustness from a "
          "population, which matters more as constraints couple the "
          "series.", ""]

    return L


def write_report() -> Path:
    """results/experiments_report.md: key numbers (read from the csv files)
    plus a short interpretation per experiment."""
    st = pd.read_csv(RESULTS / "stats_tests.csv")
    msall = pd.read_csv(RESULTS / "method_comparison_summary.csv")
    orig = ["GA", "Random search", "(1+1) hill climber, from baseline",
            "(1+1) hill climber, random start", "Grid: shared z, cover"]
    ms = msall[(msall["setting"] == "default")
               & msall["method"].isin(orig)].set_index("method")
    sens = pd.read_csv(RESULTS / "sensitivity_summary.csv")
    unc = pd.read_csv(RESULTS / "uncertainty.csv")
    fin = pd.read_csv(RESULTS / "final_summary.csv")
    pb = st[st["comparison"] == "policy_GA vs baseline"]
    po = st[st["comparison"] == "policy_GA vs open-loop_GA"]
    sd = st[st["test"] == "across_seeds"].iloc[0]
    hc_eval = ms.loc["(1+1) hill climber, from baseline", "eval_cost_mean"]
    ga_eval = ms.loc["GA", "eval_cost_mean"]
    L = ["# Stage 7 - experiments report", "",
         "Cost = fixed + holding + stockout + spoilage (purchase spend is "
         "reported, not a cost). Goodwill 0.2 x price per lost unit is an "
         "ASSUMPTION. All GA runs use the saved policy-GA settings "
         "(pop 60, 100 generations, 5860 evaluations). Window 1 unless "
         "stated.", "",
         "## 1. Significance (1000 eval scenarios, paired)", "",
         "| Window | Policy GA vs baseline: improvement | mean diff [95% CI] | "
         "GA cheaper in | Policy GA vs open-loop GA: improvement |",
         "|---|---|---|---|---|"]
    for (_, a), (_, b) in zip(pb.iterrows(), po.iterrows()):
        L.append(f"| {int(a.window)} | {a.improvement_pct:.1f}% | "
                 f"{a.mean_diff_b_minus_a:.1f} [{a.ci95_low:.1f}, "
                 f"{a.ci95_high:.1f}] | {a.a_wins_pct:.1f}% of scenarios | "
                 f"{b.improvement_pct:.1f}% ({b.a_wins_pct:.0f}% of "
                 "scenarios) |")
    L += ["", f"Across the 5 window-1 seeds the policy-GA improvement over "
          f"the baseline is {sd.improvement_pct:.1f}% +/- {sd.seed_std:.1f}% "
          f"(95% CI [{sd.ci95_low:.1f}, {sd.ci95_high:.1f}], seeds: "
          f"{sd.seed_values}). Wilcoxon p < 1e-50 in every window "
          "(see stats_tests.csv).", "",
         "**Interpretation**",
         "- The policy GA beats the tuned (s,S) baseline in all 4 windows "
         f"({pb.improvement_pct.min():.1f}-{pb.improvement_pct.max():.1f}%); "
         "the paired CIs exclude 0 and the GA is cheaper in 90-96% of "
         "scenarios.",
         "- The open-loop GA is far worse than both (about 2x the cost): a "
         "fixed plan cannot react to realised demand, the policy can.",
         "- Seeds differ (std 1.9 points, range 8.3-13.5%), so single-seed "
         "figures should carry that uncertainty; all 5 seeds win.",
         "- The scenario-level test treats scenarios as independent "
         "draws of one forecast window; it says nothing about forecast "
         "error outside the 4 test weeks (only 4 windows).",
         "- Window 3 has the smallest gain (9.8%; GA cheaper in 90.2% of "
         "scenarios).", "",
         "## 2. Is the GA worth it? (same 60-gene encoding, same 200 opt "
         "scenarios, 5860 evaluations, 3 seeds)", "",
         "| Method | opt cost | eval cost | evals to reach baseline "
         f"({ms['baseline_opt_cost'].iloc[0]:.1f}) | evals to 5% better |",
         "|---|---|---|---|---|"]
    for name, r in ms.iterrows():
        e5 = ("never" if r.n_reached_5pct == 0
              else f"{r.evals_to_5pct_better_mean:.0f}")
        L.append(f"| {name} | {r.opt_cost_mean:.1f} +/- {r.opt_cost_std:.1f}"
                 f" | {r.eval_cost_mean:.1f} +/- {r.eval_cost_std:.1f} | "
                 f"{r.evals_to_baseline_mean:.0f} | {e5} |")
    L += ["", "GA and the hill climber from the baseline start from the "
          "baseline (GA: 10% seeded population), so reaching the baseline "
          "cost is immediate for them.", "",
          "**Interpretation**",
          "- Random search never gets 5% below the baseline: in 60 "
          "dimensions uniform sampling is hopeless.",
          "- The shared-(z, cover) grid search, a better-tuned baseline, "
          "already gains about 7% (opt 179 vs 192).",
          "- The simple (1+1) hill climber beats the GA at equal budget "
          f"({hc_eval:.1f} vs {ga_eval:.1f} eval cost) and "
          "reaches 5% better in about 80 evaluations vs about 700 for the GA; "
          "even from a random start it beats the GA.",
          "- So on this encoding the population-based search is NOT shown to "
          "be worth its cost; the GA's value is in per-series policy "
          "parameters, which a local search finds as well. The GA settings "
          "(pop 60, 100 gens) were not tuned here; stage 7b below tunes "
          "them and adds a memetic GA.",
          "- 3 seeds only; the hill-climber advantage (about 8 cost units, "
          "5%) is larger than its own seed spread (1-2) but similar to "
          "the GA's (5), so treat the size with caution; the direction is "
          "the same in all 3 seeds.", "",
         "## 3. Sensitivity to cost assumptions (2 seeds; baseline z "
         "re-tuned per setting; improvement = eval-cost gain over that "
         "baseline)", "",
         "| Factor | Level | Baseline z | Baseline eval cost | GA eval cost | "
         "Improvement (min-max) |", "|---|---|---|---|---|---|"]
    for r in sens.itertuples():
        lv = "default" if r.factor == "default" else f"{r.level:g}"
        L.append(f"| {r.factor} | {lv} | {r.baseline_z:g} | "
                 f"{r.base_eval_cost:.1f} | {r.ga_eval_cost:.1f} | "
                 f"{r.improvement_eval_pct:.1f}% ({r.improvement_min:.1f}-"
                 f"{r.improvement_max:.1f}) |")
    L += ["", "**Interpretation**",
          "- The GA beats the re-tuned baseline in every setting "
          f"({sens.improvement_eval_pct.min():.1f}-"
          f"{sens.improvement_eval_pct.max():.1f}%); the conclusion does "
          "not hinge on one assumption.",
          "- The largest gain is with a high fixed order cost (2.0: 17%), "
          "where choosing when to order matters most; the smallest is with "
          "a tight budget (1.2: 8.8%), where scaling dominates.",
          "- Goodwill 0 (13%) vs 0.5 (10%) and unit cost ratio change the "
          "gain by only 1-3 points, comparable to the 2-seed spread "
          "(about 5 points at the default setting).",
          "- Except for the fixed cost 2.0 setting, differences between "
          "levels are within seed noise; do not rank them.",
          "- The baseline's tuned z moves between 0.5 and 1.28, confirming "
          "the baseline needs retuning per setting (it was).", "",
          "## 4. Uncertainty level (residuals x scale, new scenario sets "
          "with the same seeds; sigma scaled too; 2 seeds)", "",
          "| Scale | Baseline z | Baseline eval cost | GA eval cost | "
          "Improvement | Saving |", "|---|---|---|---|---|---|"]
    g = unc.groupby("resid_scale").agg(
        z=("baseline_z", "first"), b=("base_eval_cost", "mean"),
        a=("ga_eval_cost", "mean"), i=("improvement_eval_pct", "mean"))
    for k, r in g.iterrows():
        L.append(f"| {k:g} | {r.z:g} | {r.b:.1f} | {r.a:.1f} | {r.i:.1f}% | "
                 f"{r.b - r.a:.1f} |")
    L += ["", "**Interpretation**",
          "- Costs rise steeply with uncertainty for both methods "
          "(137 -> 188 -> 286 for the baseline).",
          "- The relative GA advantage shrinks as uncertainty grows "
          "(22% -> 11% -> 8%), while the absolute saving stays at "
          "about 20-30 cost units.",
          "- At low uncertainty a per-series tuned safety level can trim "
          "buffers; at high uncertainty everything needs large buffers and "
          "the gap narrows.",
          "- Fill rates stay about equal between GA and baseline "
          "(0.975-0.998), so the saving comes from cheaper ordering.",
          "- Only residual scale was varied; forecast bias or "
          "different demand distributions were not tested.", "",
          "## 5. Final summary", "",
          "results/final_summary.csv has window x method x (eval, actual) "
          "with all cost components, purchase spend, fill rate, lost and "
          "spoiled units. Figures: main_total_cost.png, "
          "cost_components_stacked.png, fill_rate.png, "
          "policy_params_heatmap.png, method_convergence.png, "
          "sensitivity.png, uncertainty.png (results/figures/).", "",
          "**Interpretation**",
          "- Ranking is the same in every window on the eval scenarios: "
          "policy GA < baseline << open-loop GA.",
          "- On the single actual demand the ranking holds except that the "
          "policy-GA advantage is small in window 3 (203 vs 212).",
          "- The open-loop GA falls below fill rate 0.90 on actual demand in "
          "windows 3 and 4; the policy methods stay at 0.96-0.998.",
          "- The GA's z_i and cover_i vary a lot by series and by window "
          "(heatmap), so part of the gain may be window-specific tuning "
          "rather than a stable rule.",
          "- Caveat: model costs (goodwill 0.2, order cost, shelf lives) "
          "are assumptions, not M5 data."]
    L[next(i for i, l in enumerate(L) if l.startswith("## 3.")):0] = \
        _section_7b(msall) + _section_7c(msall)
    path = RESULTS / "experiments_report.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["stats", "compute", "analyse", "report", "tune7b",
                             "analyse7b", "numeric7c", "analyse7c", "all"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if a.stage in ("stats", "all"):
        print(run_stats().round(4).to_string(index=False))
    if a.stage in ("compute", "all"):
        run_compute(a.workers)
    if a.stage == "tune7b":
        run_compute_7b(a.workers)
    if a.stage == "analyse7b":
        analyse_7b()
    if a.stage == "numeric7c":
        run_compute_7c(a.workers)
    if a.stage == "analyse7c":
        analyse_7c()
    if a.stage in ("analyse", "all"):
        run_analyse()
    if a.stage in ("report", "analyse", "all"):
        print("report:", write_report())


if __name__ == "__main__":
    main()

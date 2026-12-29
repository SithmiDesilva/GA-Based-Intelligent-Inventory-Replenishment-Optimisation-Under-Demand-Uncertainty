"""Revised experiments (Tasks 2-9): independent scenarios, fair baselines,
gene sharing, joint replenishment.

    python -m src.experiments --stage main       # baselines + GA variants + hill/SPSA/Powell, all windows
    python -m src.experiments --stage joint      # per_store_delivery and daily_budget_ratio 1.2 (final GA variant)
    python -m src.experiments --stage analyse    # tables, tests, figures
    python -m src.experiments --stage report     # results/experiments_report.md
    python -m src.experiments --stage all

Rules: nothing is tuned on ACTUAL demand (it is used only to score the final
policies); opt scenarios are the only ones used for fitting and grid search;
the final GA variant is chosen from opt / eval scenario cost (see
`select_final_variant`). Long runs are cached in results/experiments_cache.pkl
(re-running skips finished jobs). The old (shared-split) experiments are in
src/experiments_legacy.py.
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
FIG = RESULTS / "figures"
CACHE = RESULTS / "experiments_cache.pkl"
TEST_FC = ROOT / "data" / "processed" / "test_forecasts.parquet"
WINDOWS = (1, 2, 3, 4)
BUDGET = int(ga.load_policy_config()["max_evals"])

#: GA variants: name -> ga_policy overrides
GA_VARIANTS = {
    "series": {"gene_sharing": "series", "shrinkage_lambda": 0.0},
    "item": {"gene_sharing": "item", "shrinkage_lambda": 0.0},
    "dept": {"gene_sharing": "dept", "shrinkage_lambda": 0.0},
    "store": {"gene_sharing": "store", "shrinkage_lambda": 0.0},
    "series_lam0.5": {"gene_sharing": "series", "shrinkage_lambda": 0.5},
    "series_lam2": {"gene_sharing": "series", "shrinkage_lambda": 2.0},
    # extra experiment (added after the main run was specified): dept genes,
    # population seeded with the window's tuned_shared (z, cover) and
    # shrinkage (lambda 2, the largest value of the Task-4 grid) towards it
    "dept_seeded": {"gene_sharing": "dept", "shrinkage_lambda": 2.0,
                    "seed_from": "tuned_shared",
                    "shrink_target": "tuned_shared"}}
MAIN_VARIANTS = ("series", "item", "dept", "store", "series_lam0.5",
                 "series_lam2")
EXTRA_VARIANTS = ("dept_seeded",)
N_GENES = {"series": 60, "item": 20, "dept": 6, "store": 6,
           "series_lam0.5": 60, "series_lam2": 60, "dept_seeded": 6}
SETTINGS = {"main": {},
            "store_delivery": {"cost": {"fixed_cost_mode":
                                        "per_store_delivery"}},
            "budget1.2": {"cost": {"daily_budget_ratio": 1.2}}}
JOINT_WINDOWS = WINDOWS
LABEL = {"rule_z_fixed": "rule_z_fixed (baseline)",
         "tuned_shared": "tuned_shared (baseline)", "hill": "hill climber",
         "spsa": "SPSA", "powell": "Powell"}


def ga_seeds(window: int) -> list[int]:
    cfg = ga.load_policy_config()
    return list(cfg["seeds"] if window == 1 else cfg["other_window_seeds"])


# ============================================================ shared helpers
def scaled_scenarios(window: int, k: float):
    """Scenario sets with the residuals scaled by k (same seeds / split).

    Returns (opt [200,N,T], eval [1000,N,T], sigma [N]); sigma is the std of
    the scaled OPT-source residuals (what the policy 'knows')."""
    z = np.load(sim.scenario_dir() / f"window_{window}.npz",
                allow_pickle=True)
    series = [tuple(x.split("|")) for x in z["series"]]
    win = scn.planning_windows(pd.read_parquet(TEST_FC), 4, 7)[window - 1]
    pool = pd.read_parquet(bl.RESIDUAL_PATH)
    pool["residual"] = pool["residual"] * k
    cfg = scn.load_config()
    opt = scn.generate_scenarios(win, pool, 200, int(z["seed_opt"]),
                                 sources=scn.pool_sources("opt", cfg=cfg))
    ev = scn.generate_scenarios(win, pool, 1000, int(z["seed_eval"]),
                                sources=scn.pool_sources("eval", cfg=cfg))
    src = scn.pool_sources("opt", cfg=cfg)
    sp = pool if src is None else pool[pool["source"].astype(str).isin(src)]
    sd = sp.groupby([sp["item_id"].astype(str),
                     sp["store_id"].astype(str)])["residual"].std()
    return opt.astype(float), ev.astype(float), sd.loc[series].to_numpy(float)


def tune_baseline_z(ctx: ga.GAContext) -> tuple[float, dict]:
    """z of rule_z_fixed: lowest opt-scenario cost over the config z grid."""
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
    (`spec['cost']`), simulator options (`spec['sim']`) and residual scale
    (`spec['resid_scale']`).

    `ctx.baseline_z` is the z of baseline 'rule_z_fixed': tuned on WINDOW 1's
    opt scenarios under the same setting and used for every window."""
    spec = spec or {}
    ctx = _build_ctx(spec)
    ctx1 = ctx if ctx.window == 1 else _build_ctx({**spec, "window": 1})
    ctx.baseline_z = tune_baseline_z(ctx1)[0]
    return ctx


def chain_actual(ctxs: list[ga.GAContext], xs: list[np.ndarray]
                 ) -> list[dict[str, Any]]:
    """Run the windows one after another on the ACTUAL demand, carrying the
    end-of-window stock (with ages) into the next window (sim.chain_windows).
    Window 1 starts from its normal opening stock."""
    init, out = None, []
    for ctx, x in zip(ctxs, xs):
        r = ga.policy_run(ctx, x, ctx.actual[None].astype(float), init=init)
        r["series_cost"] = bl.series_costs(r, ctx.costs)[0]
        init = r["end_buckets"][0]
        out.append(r)
    return out


def calibrate_store_delivery_cost(window: int = 1) -> dict[str, float]:
    """costs.store_delivery_cost for fixed_cost_mode 'per_store_delivery':
    the rule_z_fixed baseline pays the same mean fixed spend as under
    per_line, F = (mean per_line fixed spend) / (mean store-days with an
    order), both on the window's opt scenarios."""
    ctx = make_ctx({"window": window, "cost": {"fixed_cost_mode": "per_line"}})
    r = ga.policy_run(ctx, ga.baseline_genes(ctx), ctx.opt)
    spend = r["cost_breakdown"]["fixed"]
    onehot = np.zeros((ctx.N, len(ctx.limits.capacity_units)))
    onehot[np.arange(ctx.N), ctx.costs.store_idx] = 1.0
    events = ((np.einsum("snt,nm->smt", (r["plan"] > 0).astype(float), onehot)
               > 0).sum((1, 2))).mean()
    return {"per_line_fixed_spend": spend, "store_delivery_events": events,
            "store_delivery_cost": spend / events}


# ===================================================== statistics (Task 2)
def series_actual_cost(ctx: ga.GAContext, x: np.ndarray) -> np.ndarray:
    """Cost of each of the N series on the ACTUAL demand of the window."""
    r = ga.policy_run(ctx, x, ctx.actual[None].astype(float))
    return bl.series_costs(r, ctx.costs)[0]


def paired_series_tests(costs: dict[str, np.ndarray],
                        pairs: list[tuple[str, str]], n_boot: int = 10000,
                        seed: int = 0, stores=None) -> pd.DataFrame:
    """PRIMARY comparison: paired tests on ACTUAL-demand cost per series.

    costs[method] is [W, N] (windows x series). For each (a, b): Wilcoxon
    signed-rank over all W*N paired (window, series) costs and per window
    (n = N); the bootstrap CI resamples SERIES (the same series in every
    window), not scenarios. Positive improvement = a is cheaper than b.

    Series of the same store share scenario blocks and the same store-level
    budget / capacity, so the W*N pairs are not fully independent. Two
    coarser tests are reported next to it: Wilcoxon on the W*3
    store-window totals (`stores` = store of each series) and on the W
    window totals (with W = 4 the smallest possible two-sided p is 0.125,
    so that test can only show the direction)."""
    rng = np.random.default_rng(seed)
    rows = []
    for a, b in pairs:
        ca, cb = np.asarray(costs[a], float), np.asarray(costs[b], float)
        W, N = ca.shape
        d = cb - ca

        def wil(v):
            try:
                return float(stats.wilcoxon(v, zero_method="wilcox",
                                            alternative="two-sided").pvalue)
            except ValueError:
                return 1.0

        idx = rng.integers(0, N, (n_boot, N))
        imp = 100 * d[:, idx].sum(axis=(0, 2)) / cb[:, idx].sum(axis=(0, 2))
        row = {"test": "actual_demand_per_series (primary)",
               "comparison": f"{a} vs {b}", "n_pairs": W * N,
               "total_cost_a": ca.sum(), "total_cost_b": cb.sum(),
               "mean_diff_b_minus_a_per_series_window": d.mean(),
               "improvement_pct": 100 * d.sum() / cb.sum(),
               "ci95_low_pct": float(np.percentile(imp, 2.5)),
               "ci95_high_pct": float(np.percentile(imp, 97.5)),
               "a_cheaper_series_pct": 100 * float((d > 0).mean()),
               "wilcoxon_p": wil(d.ravel())}
        dw = d.sum(1)
        row["window_totals_a_cheaper"] = f"{int((dw > 0).sum())}/{W}"
        row["wilcoxon_p_window_totals"] = wil(dw)
        if stores is not None:
            st = np.asarray(stores)
            dsw = np.array([d[:, st == u].sum(1) for u in np.unique(st)]
                           ).ravel()
            row["store_window_pairs"] = len(dsw)
            row["store_windows_a_cheaper"] = int((dsw > 0).sum())
            row["wilcoxon_p_store_windows"] = wil(dsw)
        for w in range(W):
            row[f"diff_b_minus_a_window{w + 1}"] = float(dw[w])
            row[f"p_window{w + 1}"] = wil(d[w])
            row[f"improvement_pct_window{w + 1}"] = (100 * d[w].sum()
                                                     / cb[w].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def paired_row(window: int, name: str, a: np.ndarray, b: np.ndarray,
               rng: np.random.Generator) -> dict[str, Any]:
    """Held-out eval scenario cost: per-scenario costs a (candidate) vs b
    (reference) on the eval scenarios, which are disjoint from the opt
    scenarios; positive difference = a is cheaper. SECONDARY result."""
    d = b - a
    boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    try:
        w = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        stat, p = float(w.statistic), float(w.pvalue)
    except ValueError:
        stat, p = np.nan, 1.0
    return {"test": "held-out eval scenario cost",
            "window": window, "comparison": name, "n": len(d),
            "mean_cost_a": a.mean(), "mean_cost_b": b.mean(),
            "mean_diff_b_minus_a": d.mean(),
            "ci95_low": np.percentile(boot, 2.5),
            "ci95_high": np.percentile(boot, 97.5),
            "improvement_pct": 100 * d.mean() / b.mean(),
            "a_wins_pct": 100 * (d > 0).mean(),
            "ties_pct": 100 * (d == 0).mean(),
            "wilcoxon_stat": stat, "wilcoxon_p": p}


# ======================================================== search algorithms
class _Budget(Exception):
    """Raised by the objective when the evaluation budget is used up."""


class _Obj:
    """Counted objective on the 200 opt scenarios; x is clipped to the
    bounds, the best-so-far curve is recorded per evaluation."""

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


def _hill(obj: _Obj, x0: np.ndarray, rng: np.random.Generator) -> None:
    """(1+1) hill climber from x0: Gaussian step (10% of the range) on about
    3 genes, accept if not worse."""
    n2 = len(x0)
    x, f = x0.copy(), obj(x0)
    while True:
        child = x.copy()
        mask = rng.random(n2) < 3.0 / n2
        if not mask.any():
            mask[rng.integers(n2)] = True
        child[mask] += rng.normal(0, 0.1 * (obj.up - obj.low)[mask])
        child = np.clip(child, obj.low, obj.up)
        fc = obj(child)
        if fc <= f:
            x, f = child, fc


def _spsa(obj: _Obj, x0: np.ndarray, rng: np.random.Generator) -> None:
    """SPSA on normalised coordinates u in [0,1]^60 with standard gains
    (a_k = a/(k+1+A)^0.602, c_k = c/(k+1)^0.101, c = 0.1, A = 10% of the
    iterations, a set from 5 counted initial gradient pairs)."""
    rg = obj.up - obj.low
    to_u = lambda x: (x - obj.low) / rg                        # noqa: E731
    to_x = lambda u: obj.low + np.clip(u, 0, 1) * rg           # noqa: E731
    n_iter = obj.budget // 2
    A, c = 0.1 * n_iter, 0.1
    u = to_u(x0)
    g0 = []
    for _ in range(5):
        d = rng.choice([-1.0, 1.0], size=len(u))
        g = (obj(to_x(u + c * d)) - obj(to_x(u - c * d))) / (2 * c) / d
        g0.append(np.abs(g).mean())
    a = 0.05 * (A + 1) ** 0.602 / max(np.mean(g0), 1e-9)
    k = 0
    while True:
        ak, ck = a / (k + 1 + A) ** 0.602, c / (k + 1) ** 0.101
        d = rng.choice([-1.0, 1.0], size=len(u))
        g = (obj(to_x(u + ck * d)) - obj(to_x(u - ck * d))) / (2 * ck) / d
        u = np.clip(u - ak * g, 0, 1)
        k += 1


def _powell(obj: _Obj, x0: np.ndarray) -> None:
    from scipy import optimize as so
    so.minimize(obj, x0, method="Powell", bounds=so.Bounds(obj.low, obj.up),
                options={"maxfev": 10 ** 7, "maxiter": 10 ** 7})


# ================================================================ one job
def _finish(ctx: ga.GAContext, x: np.ndarray) -> dict[str, Any]:
    """Score one policy x on opt, eval (disjoint) and ACTUAL demand."""
    o = ga.policy_run(ctx, x, ctx.opt)
    e = ga.policy_run(ctx, x, ctx.ev)
    a = ga.policy_run(ctx, x, ctx.actual[None].astype(float))
    return {
        "x": np.asarray(x, float), "opt_cost": o["mean_total_cost"],
        "eval_cost": e["mean_total_cost"],
        "eval_scn": e["per_scenario_cost"].astype(np.float32),
        "eval_fill": e["fill_rate"], "eval_breakdown": e["cost_breakdown"],
        "eval_p5": float(np.percentile(e["per_scenario_cost"], 5)),
        "eval_p95": float(np.percentile(e["per_scenario_cost"], 95)),
        "actual_cost": a["mean_total_cost"], "actual_fill": a["fill_rate"],
        "actual_breakdown": a["cost_breakdown"],
        "actual_purchase": a["purchase_spend"],
        "actual_series": bl.series_costs(a, ctx.costs)[0],
        "baseline_z": ctx.baseline_z}


def run_job(spec: dict) -> dict[str, Any]:
    """One worker job. spec: method (rule_z_fixed | tuned_shared | ga:<variant>
    | hill | spsa | powell), setting, window, seed."""
    t0 = time.perf_counter()
    ctx = make_ctx({**SETTINGS[spec["setting"]], "window": spec["window"],
                    **spec.get("ctx", {})})
    m, seed = spec["method"], spec["seed"]
    base_x = ga.baseline_genes(ctx)
    base_opt = ga.policy_run(ctx, base_x, ctx.opt)["mean_total_cost"]
    curve = None
    n_evals, extra = 0, {}
    if m == "rule_z_fixed":
        x = base_x
    elif m == "tuned_shared":
        x = ga.tuned_shared_genes(ctx)
    elif m.startswith("ga:"):
        r = ga.run_policy_ga(ctx.window, seed, {
            **GA_VARIANTS[m[3:]], **spec.get("ga_params", {})}, ctx=ctx)
        x, n_evals = r["best_x"], r["n_evals"]
        h = r["history"]
        curve = (h["evals"].to_numpy(), h["best"].to_numpy())
        extra = {"n_genes": r["n_genes"], "gens": len(h) - 1,
                 "best_fitness": r["best_fitness"]}
    else:
        obj = _Obj(ctx, int(spec.get("budget", BUDGET)))
        rng = np.random.default_rng(1000 + seed)
        try:
            if m == "hill":
                _hill(obj, base_x, rng)
            elif m == "spsa":
                _spsa(obj, base_x, rng)
            elif m == "powell":
                _powell(obj, base_x)
            else:
                raise ValueError(m)
        except _Budget:
            pass
        x, n_evals = obj.best_x, obj.n
        curve = (np.arange(1, len(obj.curve) + 1), np.array(obj.curve))
    res = _finish(ctx, x)
    res.update({"setting": spec["setting"], "method": m,
                "window": spec["window"], "seed": seed, "n_evals": n_evals,
                "base_opt": base_opt, "curve": curve,
                "secs": time.perf_counter() - t0, **extra})
    if m == "tuned_shared":
        res["shared_z"], res["shared_cover"] = float(x[0]), float(x[ctx.N])
    return res


def job_key(spec: dict) -> tuple:
    return (spec["setting"], spec["method"], spec["window"], spec["seed"])


def _load_cache() -> dict:
    if CACHE.exists():
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    return {}


def run_pool(specs: list[dict], workers: int, label: str) -> None:
    cache = _load_cache()
    todo = [s for s in specs if job_key(s) not in cache]
    print(f"{label}: {len(specs)} jobs, {len(todo)} not cached; budget "
          f"{BUDGET} evaluations per search run", flush=True)
    if not todo:
        return
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_job, s): s for s in todo}
        for i, f in enumerate(as_completed(futs), 1):
            cache[job_key(futs[f])] = f.result()
            with open(CACHE, "wb") as fh:
                pickle.dump(cache, fh)
            print(f"  [{i}/{len(todo)}] {job_key(futs[f])} done "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)


# ====================================================== job lists (phases)
def main_specs() -> list[dict]:
    specs = []
    for w in WINDOWS:
        for m in ("rule_z_fixed", "tuned_shared"):
            specs.append({"setting": "main", "method": m, "window": w,
                          "seed": 0})
        for v in MAIN_VARIANTS:
            for s in ga_seeds(w):
                specs.append({"setting": "main", "method": f"ga:{v}",
                              "window": w, "seed": s})
        for s in (1, 2, 3):
            for m in ("hill", "spsa"):
                specs.append({"setting": "main", "method": m, "window": w,
                              "seed": s})
        specs.append({"setting": "main", "method": "powell", "window": w,
                      "seed": 0})
    return specs


def extra_specs() -> list[dict]:
    """Extra experiment (optional step 7): GA dept seeded with tuned_shared,
    same seeds and budget as the other variants."""
    return [{"setting": "main", "method": f"ga:{v}", "window": w, "seed": s}
            for v in EXTRA_VARIANTS for w in WINDOWS for s in ga_seeds(w)]


def joint_ga_variants(final_variant: str) -> list[str]:
    """GA variants run under the Task-8 settings: the final one plus the
    dept and item variants."""
    return list(dict.fromkeys([final_variant, "dept", "item"]))


def joint_specs(final_variant: str) -> list[dict]:
    specs = []
    for setting in ("store_delivery", "budget1.2"):
        for w in JOINT_WINDOWS:
            for m in ("rule_z_fixed", "tuned_shared"):
                specs.append({"setting": setting, "method": m, "window": w,
                              "seed": 0})
            for s in (1, 2, 3):
                for m in ([f"ga:{v}" for v in joint_ga_variants(final_variant)]
                          + ["hill", "spsa"]):
                    specs.append({"setting": setting, "method": m,
                                  "window": w, "seed": s})
            specs.append({"setting": setting, "method": "powell",
                          "window": w, "seed": 0})
    return specs


# ============================================================== analysis
def baseline_evals() -> dict[str, int]:
    """Simulations (opt-scenario sets) used by the grid-searched baselines:
    rule_z_fixed = its z grid (window 1, reused for all windows),
    tuned_shared = z grid x cover grid per window."""
    c = bl.load_baseline_config()
    g = c["tuned_shared"]
    n = lambda d: len(np.arange(d["start"], d["stop"] + 1e-9,  # noqa: E731
                                d["step"]))
    return {"rule_z_fixed": len(c["z_grid"]),
            "tuned_shared": n(g["z_grid"]) * n(g["cover_grid"])}


def runs_table(cache: dict) -> pd.DataFrame:
    be = baseline_evals()
    rows = []
    for (setting, m, w, s), r in cache.items():
        bd = r["actual_breakdown"]
        rows.append({
            "setting": setting, "method": m, "window": w, "seed": s,
            "n_genes": r.get("n_genes", np.nan),
            "evals": be.get(m, r["n_evals"]),
            "opt_cost": r["opt_cost"],
            "heldout_eval_scenario_cost": r["eval_cost"],
            "eval_p5": r["eval_p5"], "eval_p95": r["eval_p95"],
            "eval_fill": r["eval_fill"], "actual_cost": r["actual_cost"],
            "actual_fill": r["actual_fill"],
            "actual_fixed": bd["fixed"], "actual_holding": bd["holding"],
            "actual_stockout": bd["stockout"],
            "actual_spoilage": bd["spoilage"],
            "actual_purchase": r["actual_purchase"],
            "secs": r["secs"]})
    return pd.DataFrame(rows).sort_values(
        ["setting", "method", "window", "seed"]).reset_index(drop=True)


def select_final_variant(runs: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """Final GA variant from OPT and EVAL scenario cost only (never actual
    demand): the variant with the lowest eval-scenario cost, averaged over
    seeds and then windows (setting 'main'); a variant within 0.25% of the
    best is replaced by the one with fewer genes (Occam). Ties among
    equally small chromosomes go to the lower eval cost."""
    g = runs[(runs.setting == "main") & runs.method.str.startswith("ga:")]
    per = (g.groupby(["method", "window"])[["opt_cost",
                                            "heldout_eval_scenario_cost"]]
           .mean().groupby("method").mean())
    per["variant"] = [m[3:] for m in per.index]
    per["n_genes"] = per["variant"].map(N_GENES)
    best = per["heldout_eval_scenario_cost"].min()
    ok = per[per["heldout_eval_scenario_cost"] <= best * 1.0025]
    pick = ok.sort_values(["n_genes", "heldout_eval_scenario_cost"]).iloc[0]
    per["selected"] = per["variant"] == pick["variant"]
    return str(pick["variant"]), per.reset_index().rename(
        columns={"method": "method_id"})


def posthoc_rules(runs: pd.DataFrame) -> pd.DataFrame:
    """POST-HOC sensitivity check (not the selection): which variant other
    candidate rules would have picked. The selection is
    `select_final_variant`, fixed before any actual-demand result was
    seen."""
    final, per = select_final_variant(runs)
    g = runs[(runs.setting == "main") & runs.method.str.startswith("ga:")]
    act = (g.groupby(["method", "window"])["actual_cost"].mean()
           .groupby("method").mean())
    per = per.set_index("method_id")
    per["actual_cost"] = act
    by = lambda c: per.sort_values([c, "n_genes"]).iloc[0]  # noqa: E731
    fewest = per.sort_values(["n_genes", "heldout_eval_scenario_cost"]).iloc[0]
    rows = [("pre-coded rule (used): lowest eval cost, 0.25% Occam", final),
            ("lowest eval-scenario cost (no Occam)",
             by("heldout_eval_scenario_cost")["variant"]),
            ("lowest opt-scenario cost", by("opt_cost")["variant"]),
            ("fewest genes (ties: lowest eval cost)", fewest["variant"]),
            ("lowest ACTUAL cost (hindsight; not a usable rule)",
             by("actual_cost")["variant"])]
    out = pd.DataFrame(rows, columns=["rule", "picks"])
    out["actual_cost_mean_per_window_of_pick"] = [
        per.set_index("variant").loc[v, "actual_cost"] for v in out.picks]
    return out


def calibration_table() -> pd.DataFrame:
    """Scenario calibration against the ACTUAL test demand (diagnostic only;
    nothing is tuned on it). Per window and pool (opt / eval): share of the
    N x 7 actual values inside the scenarios' 5-95% band, below and above
    it, mean (scenario mean - actual), mean band width and scenario std;
    and the mean / std of the pool's residuals against the mean / std of
    the test-period forecast errors (actual - forecast)."""
    cfg = scn.load_config()
    pool = pd.read_parquet(bl.RESIDUAL_PATH)
    pool["source"] = pool["source"].astype(str)
    rows = []
    for w in list(WINDOWS) + ["all"]:
        ws = WINDOWS if w == "all" else (w,)
        ctxs = [ga.GAContext(k) for k in ws]
        act = np.concatenate([c.actual for c in ctxs], 1).astype(float)
        fc = np.concatenate([c.forecast for c in ctxs], 1)
        err = act - fc
        for role, attr in (("opt", "opt"), ("eval", "ev")):
            sc = np.concatenate([getattr(c, attr) for c in ctxs], 2)
            lo, hi = np.percentile(sc, [5, 95], axis=0)
            src = scn.pool_sources(role, cfg=cfg)
            pr = pool if src is None else pool[pool.source.isin(src)]
            rows.append({
                "window": w, "pool": role,
                "sources": ",".join(src) if src else "all",
                "coverage_90_pct": 100 * float(((act >= lo) & (act <= hi))
                                               .mean()),
                "below_band_pct": 100 * float((act < lo).mean()),
                "above_band_pct": 100 * float((act > hi).mean()),
                "scenario_mean_minus_actual": float((sc.mean(0) - act)
                                                    .mean()),
                "mean_band_width": float((hi - lo).mean()),
                "scenario_std": float(sc.std(0).mean()),
                "pool_resid_mean": float(pr.residual.mean()),
                "pool_resid_std": float(pr.residual.std()),
                "test_error_mean": float(err.mean()),
                "test_error_std": float(err.std()),
                "rms_scenario_minus_forecast": float(np.sqrt(
                    ((sc - fc[None]) ** 2).mean((0, 2))).mean()),
                "rms_actual_minus_forecast": float(np.sqrt(
                    ((act - fc) ** 2).mean(1)).mean()),
                "median_series_width_ratio": float(np.median(
                    np.sqrt(((sc - fc[None]) ** 2).mean((0, 2)))
                    / np.maximum(np.sqrt(((act - fc) ** 2).mean(1)), 0.1))),
                "zero_share_scenarios_pct": 100 * float((sc == 0).mean()),
                "zero_share_actual_pct": 100 * float((act == 0).mean()),
                "mean_actual": float(act.mean()),
                "mean_forecast": float(fc.mean())})
    return pd.DataFrame(rows)


def cost_rank_table(cache: dict, methods: list[str]) -> pd.DataFrame:
    """Where the ACTUAL-demand cost falls in the eval-scenario cost
    distribution of the same policy (percentile rank; ~50 if the actual
    week looks like a typical scenario)."""
    rows = []
    for m in methods:
        for w in WINDOWS:
            r = best_by_opt(cache, "main", m, w)
            e = r["eval_scn"].astype(float)
            rows.append({"method": m, "window": w,
                         "eval_mean": e.mean(),
                         "eval_p5": np.percentile(e, 5),
                         "eval_p95": np.percentile(e, 95),
                         "actual_cost": r["actual_cost"],
                         "actual_percentile_in_eval": 100 * float(
                             (e < r["actual_cost"]).mean())})
    return pd.DataFrame(rows)


def best_by_opt(cache: dict, setting: str, method: str, w: int) -> dict:
    """Run of a method in a window with the lowest OPT cost (selection never
    looks at actual demand)."""
    rs = [r for (st, m, ww, s), r in cache.items()
          if st == setting and m == method and ww == w]
    return min(rs, key=lambda r: r["opt_cost"])


def actual_table(cache: dict, setting: str, methods: list[str]
                 ) -> pd.DataFrame:
    """Actual-demand cost per window; search methods = best run by opt cost
    (plus the seed mean in `total_seedmean`)."""
    rows = []
    for m in methods:
        row = {"method": m}
        means = []
        for w in WINDOWS:
            try:
                row[f"w{w}"] = best_by_opt(cache, setting, m, w)["actual_cost"]
                rs = [r["actual_cost"] for (st, mm, ww, s), r in cache.items()
                      if st == setting and mm == m and ww == w]
                means.append(np.mean(rs))
            except ValueError:
                row[f"w{w}"] = np.nan
                means.append(np.nan)
        row["total"] = np.nansum([row[f"w{w}"] for w in WINDOWS])
        row["total_seedmean"] = np.nansum(means)
        be = baseline_evals()
        if m in be:
            row["evals_per_window"] = be[m]
            row["runs_per_window"] = 1
        else:
            ev = [r["n_evals"] for (st, mm, ww, s), r in cache.items()
                  if st == setting and mm == m]
            row["evals_per_window"] = float(np.mean(ev)) if ev else np.nan
            row["runs_per_window"] = len(ev) / len(WINDOWS)
        rows.append(row)
    return pd.DataFrame(rows)


def bias_variance_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Number of genes vs opt / held-out eval scenario / actual cost (Task 4)."""
    g = runs[(runs.setting == "main") & runs.method.str.startswith("ga:")]
    cols = ["opt_cost", "heldout_eval_scenario_cost", "actual_cost"]
    # mean over seeds within a window, then over windows (window 1 has more
    # seeds; this weights every window equally, as in the selection rule)
    t = g.groupby(["method", "window"])[cols].mean().groupby("method").mean()
    ts = g.groupby(["method", "window"])[cols].std().groupby("method").mean()
    out = pd.DataFrame({"variant": [m[3:] for m in t.index]}, index=t.index)
    out["n_genes"] = out["variant"].map(N_GENES)
    for c in cols:
        out[f"{c}_mean_per_window"] = t[c]
        out[f"{c}_seed_std"] = ts[c]
    out["actual_minus_opt_gap"] = (out["actual_cost_mean_per_window"]
                                   - out["opt_cost_mean_per_window"])
    sh = runs[(runs.setting == "main") & (runs.method == "tuned_shared")]
    out = out.sort_values("n_genes", ascending=False).reset_index(drop=True)
    out.attrs["shared"] = sh[cols].mean().to_dict()
    return out


def stats_tables(cache: dict, final: str) -> pd.DataFrame:
    """stats_tests.csv: primary actual-demand per-series tests (setting
    'main'), the same tests for the Task-8 settings (GA dept / item vs
    tuned_shared), then the held-out eval scenario-level tests."""
    names = {"rule_z_fixed": "rule_z_fixed", "tuned_shared": "tuned_shared",
             "hill": "hill", "spsa": "spsa", "powell": "powell"}
    for v in GA_VARIANTS:
        if all(any(k[:3] == ("main", f"ga:{v}", w) for k in cache)
               for w in WINDOWS):
            names[f"ga_{v}"] = f"ga:{v}"
    series_cost = {label: np.array([best_by_opt(cache, "main", m, w)
                                    ["actual_series"] for w in WINDOWS])
                   for label, m in names.items()}
    fin = f"ga_{final}"
    pairs = [(fin, "tuned_shared"), (fin, "rule_z_fixed"),
             ("tuned_shared", "rule_z_fixed"), ("hill", "tuned_shared"),
             ("spsa", "tuned_shared"), ("powell", "tuned_shared"),
             (fin, "hill"), (fin, "spsa"), (fin, "powell")]
    pairs += [(k, "tuned_shared") for k in names
              if k.startswith("ga_") and k != fin]
    stores = [v.split("|")[1] for v in ga.GAContext(1).win["series"]]
    prim = paired_series_tests(series_cost, pairs, stores=stores)
    prim.insert(1, "setting", "main")
    joint = joint_series_tests(cache, final, stores)
    rng = np.random.default_rng(0)
    rows = []
    for w in WINDOWS:
        eva = {k: best_by_opt(cache, "main", m, w)["eval_scn"].astype(float)
               for k, m in (("ga", f"ga:{final}"), ("shared", "tuned_shared"),
                            ("rule", "rule_z_fixed"))}
        rows += [paired_row(w, f"{fin} vs tuned_shared", eva["ga"],
                            eva["shared"], rng),
                 paired_row(w, f"{fin} vs rule_z_fixed", eva["ga"],
                            eva["rule"], rng),
                 paired_row(w, "tuned_shared vs rule_z_fixed", eva["shared"],
                            eva["rule"], rng)]
    sc = pd.DataFrame(rows)
    sc.insert(1, "setting", "main")
    return pd.concat([prim, joint, sc], ignore_index=True)


JOINT_TEST_VARIANTS = ("dept", "item")


def joint_series_tests(cache: dict, final: str, stores: list[str]
                       ) -> pd.DataFrame:
    """Paired actual-demand tests for the Task-8 settings (store_delivery,
    budget1.2): GA dept / item vs tuned_shared, same method as the primary
    test (per GA variant and window the run with the lowest opt cost among
    seeds 1-3). Empty if those settings were not run."""
    out = []
    for setting in ("store_delivery", "budget1.2"):
        names = {"tuned_shared": "tuned_shared"}
        for v in dict.fromkeys([final, *JOINT_TEST_VARIANTS]):
            if all(any(k[:3] == (setting, f"ga:{v}", w) for k in cache)
                   for w in JOINT_WINDOWS):
                names[f"ga_{v}"] = f"ga:{v}"
        if len(names) < 2 or not all(
                any(k[:3] == (setting, "tuned_shared", w) for k in cache)
                for w in JOINT_WINDOWS):
            continue
        cost = {lab: np.array([best_by_opt(cache, setting, m, w)
                               ["actual_series"] for w in JOINT_WINDOWS])
                for lab, m in names.items()}
        t = paired_series_tests(cost, [(k, "tuned_shared") for k in names
                                       if k != "tuned_shared"],
                                stores=stores)
        t["test"] = "actual_demand_per_series (joint setting)"
        t.insert(1, "setting", setting)
        out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def cover_bound_table(cache: dict) -> pd.DataFrame:
    """tuned_shared's chosen (z, cover) per setting and window, and whether
    each sits on the edge of its grid (the GA uses the same cover range)."""
    g = bl.load_baseline_config()["tuned_shared"]
    rows = []
    for (st, m, w, s), r in sorted(cache.items(), key=lambda kv: str(kv[0])):
        if m == "tuned_shared":
            rows.append({"setting": st, "window": w, "z": r["shared_z"],
                         "cover": r["shared_cover"],
                         "cover_at_upper_bound": bool(np.isclose(
                             r["shared_cover"], g["cover_grid"]["stop"])),
                         "z_at_bound": bool(
                             np.isclose(r["shared_z"], g["z_grid"]["stop"])
                             or np.isclose(r["shared_z"],
                                           g["z_grid"]["start"]))})
    return pd.DataFrame(rows)


def joint_table(runs: pd.DataFrame, final: str) -> pd.DataFrame:
    """Mean and seed spread per method for each Task-8 setting (totals over
    JOINT_WINDOWS) next to the 'main' setting on the same windows and seeds
    1-3. A method/seed is counted only if it ran in every joint window."""
    g = runs[runs.setting.isin(["main", "store_delivery", "budget1.2"])
             & runs.window.isin(JOINT_WINDOWS) & (runs.seed <= 3)]
    keep = (["rule_z_fixed", "tuned_shared"]
            + [f"ga:{v}" for v in joint_ga_variants(final)]
            + ["hill", "spsa", "powell"])
    g = g[g.method.isin(keep)]
    grp = g.groupby(["setting", "method", "seed"])
    tot = grp[["opt_cost", "heldout_eval_scenario_cost", "actual_cost",
               "actual_fixed"]].sum()
    tot = tot[grp["window"].nunique() == len(JOINT_WINDOWS)].reset_index()
    out = (tot.groupby(["setting", "method"], observed=True)
           .agg(n_seeds=("seed", "nunique"), opt_mean=("opt_cost", "mean"),
                heldout_eval_mean=("heldout_eval_scenario_cost", "mean"),
                heldout_eval_std=("heldout_eval_scenario_cost", "std"),
                actual_mean=("actual_cost", "mean"),
                actual_std=("actual_cost", "std"),
                actual_min=("actual_cost", "min"),
                actual_max=("actual_cost", "max"),
                fixed_mean=("actual_fixed", "mean")).reset_index())
    out["method"] = pd.Categorical(out["method"], keep, ordered=True)
    out["setting"] = pd.Categorical(
        out["setting"], ["main", "store_delivery", "budget1.2"], ordered=True)
    out = out.sort_values(["setting", "method"]).reset_index(drop=True)
    for st in out.setting.unique():
        m = out.setting == st
        ref = out[m & (out.method == "tuned_shared")]["heldout_eval_mean"].iloc[0]
        out.loc[m, "heldout_eval_vs_tuned_shared_pct"] = (
            100 * (ref - out.loc[m, "heldout_eval_mean"]) / ref)
        refa = out[m & (out.method == "tuned_shared")]["actual_mean"].iloc[0]
        out.loc[m, "actual_vs_tuned_shared_pct"] = (
            100 * (refa - out.loc[m, "actual_mean"]) / refa)
    out["method"] = out["method"].astype(str)
    out["setting"] = out["setting"].astype(str)
    return out


def write_policy_params(cache: dict, final: str) -> None:
    """Per-series parameters of the saved best (by opt cost) policies for the
    API fast path: results/ga_policy_params_<variant>_w<k>.csv and, for the
    final variant, results/ga_policy_params_w<k>.csv; hill-climber genes in
    results/hill_policy_genes.csv."""
    for w in WINDOWS:
        ctx = make_ctx({"window": w})
        for v in GA_VARIANTS:
            x = best_by_opt(cache, "main", f"ga:{v}", w)["x"]
            t = ga.policy_params_table(ctx, x)
            t.to_csv(RESULTS / f"ga_policy_params_{v}_w{w}.csv", index=False)
            if v == final:
                t.to_csv(RESULTS / f"ga_policy_params_w{w}.csv", index=False)
    # hill-climber genes per (window, seed) for the API's saved path, so the
    # API does not need the large experiments_cache.pkl
    rows = [{"window": w, "seed": s, **{f"x{i}": v for i, v in
                                        enumerate(r["x"])}}
            for (st, m, w, s), r in sorted(cache.items(), key=str)
            if st == "main" and m == "hill"]
    pd.DataFrame(rows).to_csv(RESULTS / "hill_policy_genes.csv", index=False)


# =============================================================== figures
C = {"rule_z_fixed": "#8A8A99", "tuned_shared": "#5B8DB8",
     "ga": "#8C7AB8", "hill": "#5FA37E", "spsa": "#C97B5D",
     "powell": "#B39B2E"}


def make_figures(cache: dict, runs: pd.DataFrame, final: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    ms = ["rule_z_fixed", "tuned_shared", f"ga:{final}", "hill", "spsa",
          "powell"]
    tab = actual_table(cache, "main", ms)
    fig, ax = plt.subplots(figsize=(9, 4))
    wd = 0.13
    for i, m in enumerate(ms):
        col = C["ga"] if m.startswith("ga") else C[m]
        ax.bar(np.arange(5) + (i - 2.5) * wd,
               [tab.loc[tab.method == m, f"w{w}"].iloc[0] for w in WINDOWS]
               + [tab.loc[tab.method == m, "total"].iloc[0] / 4],
               wd, color=col, label=LABEL.get(m, m), edgecolor="white")
    ax.set_xticks(range(5), [f"window {w}" for w in WINDOWS] + ["mean"])
    ax.set_ylabel("cost on ACTUAL demand")
    ax.set_title("Actual-demand cost per window (best run by opt cost)")
    ax.legend(ncol=6, frameon=False, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(); fig.savefig(FIG / "actual_cost_by_window.png", dpi=150,
                                    bbox_inches="tight")
    plt.close(fig)

    bv = bias_variance_table(runs)
    sh = bv.attrs["shared"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, ref, lab, col in (
            ("opt_cost_mean_per_window", "opt_cost", "opt scenarios",
             "#5B8DB8"),
            ("heldout_eval_scenario_cost_mean_per_window",
             "heldout_eval_scenario_cost", "held-out eval scenarios",
             "#5FA37E"),
            ("actual_cost_mean_per_window", "actual_cost", "actual demand",
             "#C97B5D")):
        ax.plot(bv["n_genes"], bv[key], "o-", color=col, label=lab)
        ax.axhline(sh[ref], color=col, lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_xlabel("number of genes (log scale)")
    ax.set_ylabel("mean cost per window")
    ax.set_title("Genes vs cost (dotted = tuned_shared)")
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(FIG / "genes_vs_cost.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, w in zip(axes, (1, 2)):
        for m in ("ga:" + final, "hill", "spsa"):
            for (st, mm, ww, s), r in cache.items():
                if st == "main" and mm == m and ww == w and r["curve"]:
                    ax.plot(*r["curve"], lw=0.9, alpha=0.8,
                            color=C["ga"] if m.startswith("ga") else C[m])
        for m in ("tuned_shared", "rule_z_fixed"):
            ax.axhline(best_by_opt(cache, "main", m, w)["opt_cost"],
                       color=C[m], ls="--", lw=1)
        ax.set_title(f"window {w}: opt cost vs evaluations")
        ax.set_xlabel("evaluations")
    axes[0].set_ylabel("best opt cost")
    fig.tight_layout(); fig.savefig(FIG / "convergence.png", dpi=150)
    plt.close(fig)

    d = np.array([best_by_opt(cache, "main", "tuned_shared", w)
                  ["actual_series"] - best_by_opt(cache, "main", f"ga:{final}",
                                                  w)["actual_series"]
                  for w in WINDOWS])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(d.ravel(), bins=30, color=C["ga"], edgecolor="white")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("tuned_shared cost - GA cost per series and window "
                  "(actual demand; > 0: GA cheaper)")
    ax.set_ylabel("series-windows")
    fig.tight_layout(); fig.savefig(FIG / "ga_minus_shared_per_series.png",
                                    dpi=150); plt.close(fig)


# ================================================================= report
def _md(df: pd.DataFrame, floatfmt: str = ".2f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else
                             (f"{v:.2e}" if (abs(v) < 1e-3 and v != 0)
                              else format(v, floatfmt)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main_methods(cache: dict) -> list[str]:
    """Methods of setting 'main' (GA variants only if run in every window)."""
    ga_ms = [f"ga:{v}" for v in GA_VARIANTS
             if all(any(k[:3] == ("main", f"ga:{v}", w) for k in cache)
                    for w in WINDOWS)]
    return ["rule_z_fixed", "tuned_shared"] + ga_ms + ["hill", "spsa",
                                                       "powell"]


def calibration_sentence(cal: pd.DataFrame, crk: pd.DataFrame) -> str:
    a = cal[cal.window.astype(str) == "all"].set_index("pool")
    return (f"Over all windows the 5-95% band covers "
            f"{a.loc['opt', 'coverage_90_pct']:.1f}% (opt) and "
            f"{a.loc['eval', 'coverage_90_pct']:.1f}% (eval) of the actual "
            f"values (target 90%), the mean bias is "
            f"{a.loc['opt', 'scenario_mean_minus_actual']:+.2f} (opt) and "
            f"{a.loc['eval', 'scenario_mean_minus_actual']:+.2f} (eval) "
            f"units per series-day, and the pool residual std "
            f"({a.loc['opt', 'pool_resid_std']:.2f}) compares with the "
            f"test forecast-error std ({a.loc['opt', 'test_error_std']:.2f}). "
            f"Zero-demand series-days are {a.loc['eval', 'zero_share_scenarios_pct']:.1f}% "
            f"of the eval scenarios and {a.loc['opt', 'zero_share_scenarios_pct']:.1f}% "
            f"of the opt scenarios against "
            f"{a.loc['opt', 'zero_share_actual_pct']:.1f}% of the actual "
            f"test demand, and the median series is "
            f"{a.loc['eval', 'median_series_width_ratio']:.2f}x (eval) as "
            f"wide as its actual errors over all windows (per window: "
            + ", ".join(f"{r.median_series_width_ratio:.2f}" for r in
                        cal[(cal.pool == 'eval')
                            & (cal.window.astype(str) != 'all')]
                        .itertuples())
            + f"). The median percentile of the actual cost within the eval "
            f"cost distribution is "
            f"{crk['actual_percentile_in_eval'].median():.0f}; the actual cost "
            f"is below the eval median in "
            f"{int((crk['actual_percentile_in_eval'] < 50).sum())} of "
            f"{len(crk)} policy-windows.")


def write_report(cache: dict, runs: pd.DataFrame, final: str,
                 sel: pd.DataFrame) -> Path:
    ov = pd.read_csv(scn.OVERLAP_PATH)
    old_p = RESULTS / "scenario_overlap_shared.csv"
    ov_old = pd.read_csv(old_p) if old_p.exists() else None
    st = pd.read_csv(RESULTS / "stats_tests.csv")
    prim = st[st.test.str.startswith("actual_demand")
              & (st.setting == "main")]
    jst = st[st.test == "actual_demand_per_series (joint setting)"]
    prim, jst = prim.copy(), jst.copy()
    for t in (prim, jst):
        t["store_windows_a_cheaper"] = [
            f"{int(a)}/{int(n)}" for a, n in zip(t.store_windows_a_cheaper,
                                                 t.store_window_pairs)]
    cbt = pd.read_csv(RESULTS / "tuned_shared_params.csv")
    lim = cbt[cbt.setting.isin(["main", "budget1.2"])]
    lim_all = cbt[cbt.setting == "store_delivery"]
    cover_hi = bl.load_baseline_config()["tuned_shared"]["cover_grid"]["stop"]
    ms = main_methods(cache)
    at = actual_table(cache, "main", ms)
    at["method"] = at["method"].map(lambda m: LABEL.get(m, m))
    cal = pd.read_csv(RESULTS / "scenario_calibration.csv")
    crk = pd.read_csv(RESULTS / "cost_calibration.csv")
    post = pd.read_csv(RESULTS / "ga_variant_posthoc_rules.csv")
    bv = bias_variance_table(runs)
    bv_show = bv[["variant", "n_genes", "opt_cost_mean_per_window",
                  "heldout_eval_scenario_cost_mean_per_window",
                  "actual_cost_mean_per_window", "actual_cost_seed_std",
                  "actual_minus_opt_gap"]]
    cb = []
    for m in ("rule_z_fixed", "tuned_shared", f"ga:{final}"):
        pick = [best_by_opt(cache, "main", m, w) for w in WINDOWS]
        cb.append({"method": f"GA ({final})" if m.startswith("ga")
                   else LABEL[m],
                   **{k: sum(p["actual_breakdown"][k] for p in pick)
                      for k in ("fixed", "holding", "stockout", "spoilage")},
                   "total": sum(p["actual_cost"] for p in pick),
                   "fill_rate": float(np.mean([p["actual_fill"]
                                               for p in pick]))})
    cbd = pd.DataFrame(cb)
    cbd["fixed_share_%"] = 100 * cbd["fixed"] / cbd["total"]
    jp = RESULTS / "joint_replenishment.csv"
    joint = pd.read_csv(jp) if jp.exists() else None
    pf = prim[prim.comparison == f"ga_{final} vs tuned_shared"].iloc[0]
    pr = prim[prim.comparison == f"ga_{final} vs rule_z_fixed"].iloc[0]
    ps = prim[prim.comparison == "tuned_shared vs rule_z_fixed"].iloc[0]
    cfg = ga.load_policy_config()
    L = ["# Experiments report (revised pipeline)", "",
         "All numbers are produced by `python -m src.experiments` from "
         "`results/experiments_cache.pkl`; nothing is edited by hand. "
         "Costs are totals over the four 7-day test windows "
         "(2016-04-25 to 2016-05-22) for the 30 series unless stated. "
         "Actual demand is used only to score the final policies; fitting "
         "and grid search use the 200 optimisation scenarios and the final "
         "GA variant is chosen from optimisation / evaluation scenario cost.",
         "", "## 1. Opt / eval scenario independence (Task 2)", "",
         "Residual blocks for the optimisation scenarios come from the "
         "cross-validation folds, those for the evaluation scenarios from "
         "the validation residuals only (`scenarios.residual_split: "
         "disjoint`). A block never straddles two sources, so no source day "
         "is shared. Overlap per store and window (share of evaluation "
         "store-blocks equal to an optimisation block; share of evaluation "
         "source days that are also optimisation days):", "",
         _md(ov[["window", "store", "opt_distinct_blocks",
                 "eval_distinct_blocks", "identical_block_pct",
                 "shared_day_pct"]], ".1f"), ""]
    if ov_old is not None:
        L += [f"Before the fix (`shared`): "
              f"{ov_old.identical_block_pct.min():.0f}-"
              f"{ov_old.identical_block_pct.max():.0f}% of evaluation "
              "store-blocks were identical to an optimisation block. "
              f"Caveat: the disjoint evaluation set has only "
              f"{int(ov.eval_distinct_blocks.max())} distinct source blocks "
              "per store (the 28 validation days), so the 1000 evaluation "
              "scenarios contain far fewer independent draws than 1000; "
              "the primary tests therefore use actual demand per series.",
              ""]
    L += ["## 2. Primary result: actual-demand cost (Tasks 2, 3)", "",
          "Total cost on the actual demand of each window. Search methods "
          "show the run with the lowest optimisation cost in each window; "
          "`total_seedmean` is the mean over all seeds (windows summed).",
          "`evals_per_window` = simulations of the 200-scenario "
          "optimisation set used per run and window (rule_z_fixed: its z "
          "grid, tuned once on window 1; tuned_shared: 13 x 9 grid; search "
          "methods: the evaluation budget). `ga:dept_seeded` is an extra "
          "experiment added after the main design (see section 3).",
          "", _md(at), "",
          "### Paired tests on actual-demand cost", "",
          "Primary: Wilcoxon signed-rank over the 30 series x 4 windows = "
          "120 paired costs; confidence intervals resample SERIES (not "
          "scenarios). Improvement > 0 means the first method is cheaper. "
          "Caveat: series in the same store share scenario blocks (and the "
          "store's budget / capacity), so the 120 pairs are not fully "
          "independent and the p-values are optimistic. Two coarser tests "
          "are shown alongside: the 12 store-window totals and the 4 window "
          "totals (with 4 pairs the smallest possible two-sided Wilcoxon p "
          "is 0.125, so it can only show the direction).", "",
          _md(prim[["comparison", "n_pairs", "total_cost_a", "total_cost_b",
                    "improvement_pct", "ci95_low_pct", "ci95_high_pct",
                    "a_cheaper_series_pct", "wilcoxon_p",
                    "store_windows_a_cheaper", "wilcoxon_p_store_windows",
                    "window_totals_a_cheaper", "wilcoxon_p_window_totals"]],
              ".3f"), "",
          "Per-window comparison (cost of the second method minus the "
          "first, on actual demand; > 0: first method cheaper):", "",
          _md(prim[["comparison"] + [f"diff_b_minus_a_window{w}"
                                     for w in WINDOWS]]), "",
          f"Selected final GA variant: **{final}** ({N_GENES[final]} genes). "
          f"GA({final}) vs tuned_shared: {pf.improvement_pct:+.2f}% "
          f"(95% series-bootstrap CI {pf.ci95_low_pct:+.2f} to "
          f"{pf.ci95_high_pct:+.2f}%, Wilcoxon p = {pf.wilcoxon_p:.3g}). "
          f"GA vs rule_z_fixed: {pr.improvement_pct:+.2f}% "
          f"(p = {pr.wilcoxon_p:.3g}). tuned_shared vs rule_z_fixed: "
          f"{ps.improvement_pct:+.2f}% (p = {ps.wilcoxon_p:.3g}).", ""]
    if pf.ci95_low_pct <= 0 or pf.improvement_pct <= 0:
        L += ["**On actual demand the GA is not shown to beat the "
              "per-window tuned shared (z, cover) baseline** (confidence "
              "interval includes 0 or the sign is negative). Any larger gain "
              "versus rule_z_fixed reflects the weaker baseline.", ""]
    L += ["## 3. Gene sharing and shrinkage (Task 4)", "",
          "Cost per window: mean over seeds within each window, then over "
          "windows; `actual_cost_seed_std` = seed std within a window, "
          "averaged over windows; "
          "`actual_minus_opt_gap` = actual - opt (a growing gap with more "
          "genes indicates overfitting to the optimisation scenarios).", "",
          _md(bv_show), "",
          f"tuned_shared (2 parameters per window) for reference: opt "
          f"{bv.attrs['shared']['opt_cost']:.2f}, held-out eval scenario "
          f"{bv.attrs['shared']['heldout_eval_scenario_cost']:.2f}, actual "
          f"{bv.attrs['shared']['actual_cost']:.2f}. The shrinkage penalty "
          "is lambda x mean((z_i - mean z)^2 + (cover_i - mean cover)^2) in "
          "cost units (for `dept_seeded`: towards the window's tuned_shared "
          "(z, cover) instead of the mean). `dept_seeded` is the extra "
          "experiment: dept genes, initial population seeded with "
          "tuned_shared's (z, cover), shrinkage lambda 2 towards it.", "",
          "![genes vs cost](figures/genes_vs_cost.png)", "",
          "## 4. Final variant selection rule (Task 5)", "",
          f"GA settings (config `ga_policy`): population "
          f"{cfg['population_size']}, SBX eta {cfg['sbx_eta']}, "
          f"polynomial mutation eta {cfg['poly_eta']} with per-gene "
          f"probability {cfg['poly_indpb_k']}/n_genes, tournament "
          f"{cfg['tournament_size']}, elitism {cfg['elitism']}, 10% seeded "
          f"with the baseline, budget {cfg['max_evals']} evaluations per "
          "run. These come from the earlier tuning experiment, which was "
          "run on the old (shared-split) scenarios and was not repeated.", "",
          "Rule: the variant with the lowest held-out eval scenario "
          "cost (eval scenarios are disjoint from the opt scenarios), averaged over seeds and windows; a variant "
          "within 0.25% of the best is replaced by the one with fewer "
          "genes. Actual demand plays no role. The rule was coded before any "
          "actual-demand result of the new pipeline was seen and was not "
          "changed afterwards.", "",
          _md(sel[["variant", "n_genes", "opt_cost",
                   "heldout_eval_scenario_cost", "selected"]]), "",
          "**Post-hoc sensitivity check (NOT the selection).** What other "
          "candidate rules would have picked; the last row uses actual "
          "demand and is shown only to make the gap visible:", "",
          _md(post), "",
          "## 5. Scenario calibration (diagnostic)", "",
          "Coverage of the ACTUAL test demand (30 series x 7 days per "
          "window) by the 5-95% band of each scenario set, the scenario "
          "bias (mean scenario demand - actual), band width and spread, and "
          "the residual pools against the test-period forecast errors "
          "(actual - forecast). Not used for any tuning.", "",
          _md(cal[["window", "pool", "coverage_90_pct", "below_band_pct",
                   "above_band_pct", "scenario_mean_minus_actual",
                   "mean_band_width", "scenario_std", "pool_resid_mean",
                   "pool_resid_std", "test_error_mean", "test_error_std"]]),
          "", "Per-series spread (root-mean-square deviation from the "
          "forecast, averaged over series; ratio > 1 = scenarios wider than "
          "the actual errors) and share of zero-demand series-days:", "",
          _md(cal[["window", "pool", "rms_scenario_minus_forecast",
                   "rms_actual_minus_forecast", "median_series_width_ratio",
                   "zero_share_scenarios_pct", "zero_share_actual_pct"]]),
          "",
          "Where the actual-demand cost falls in the eval-scenario cost "
          "distribution of the same policy:", "", _md(crk), "",
          calibration_sentence(cal, crk), "",
          "## 6. Cost breakdown on actual demand", "", _md(cbd), "",
          f"The fixed ordering cost is {cbd.iloc[0]['fixed_share_%']:.0f}% "
          f"of the objective for rule_z_fixed, "
          f"{cbd.iloc[1]['fixed_share_%']:.0f}% for tuned_shared and "
          f"{cbd.iloc[2]['fixed_share_%']:.0f}% for the GA, so differences "
          "between policies are largely differences in the number of "
          "orders placed.", ""]
    if joint is not None:
        L += ["## 7. Joint replenishment and tight budget (Task 8)", "",
              "Windows 1-4 (totals over windows); mean and seed spread of 3 "
              f"seeds (GA variants {', '.join(joint_ga_variants(final))}); "
              "`main` = the default setting on the same windows (GA seeds "
              "1-3 only, so the spread is comparable). `store_delivery`: "
              "fixed cost "
              f"{sim.load_cost_config()['store_delivery_cost']} once per "
              "store-day with any order, calibrated so rule_z_fixed pays the "
              "same fixed spend as under per_line (see config). "
              "`budget1.2`: daily_budget_ratio 1.2.", "",
              _md(joint[["setting", "method", "n_seeds", "opt_mean",
                         "heldout_eval_mean", "heldout_eval_std", "actual_mean",
                         "actual_std", "actual_min", "actual_max",
                         "heldout_eval_vs_tuned_shared_pct",
                         "actual_vs_tuned_shared_pct"]]), ""]
        if len(jst):
            L += ["Paired tests on actual-demand cost in these settings "
                  "(same method as section 2: per window the GA run with "
                  "the lowest opt cost among seeds 1-3, so the GA totals can "
                  "differ from the seed means above; Wilcoxon over 30 series "
                  "x 4 windows = 120 pairs, CI resamples series; > 0: GA "
                  "cheaper):", "",
                  _md(jst[["setting", "comparison", "total_cost_a",
                           "total_cost_b", "improvement_pct", "ci95_low_pct",
                           "ci95_high_pct", "wilcoxon_p",
                           "store_windows_a_cheaper",
                           "wilcoxon_p_store_windows",
                           "window_totals_a_cheaper",
                           "wilcoxon_p_window_totals"]], ".3f"), "",
                  "Per-window difference (tuned_shared cost - GA cost):", "",
                  _md(jst[["setting", "comparison"]
                          + [f"diff_b_minus_a_window{w}"
                             for w in JOINT_WINDOWS]]), ""]
    L += ["## 8. Limitations", "",
          "- Only 22 distinct evaluation blocks per store (28 validation "
          "days): scenario-level statistics are weak, and conclusions rest "
          "on the actual demand of one 28-day test period (30 series, 4 "
          "windows).",
          "- One residual model (block bootstrap of RF residuals); the "
          "optimisation set uses cross-validation residuals, which come "
          "from models trained on less data than the final forecaster.",
          "- Costs, the goodwill ratio, case pack, budget and capacity are "
          "assumptions (M5 has no cost data). No series changes its sell "
          "price during the test period, so per-window prices (Task 6) do "
          "not change any number here.",
          "- `sim.lead_time_days`, `sim.terminal_value` and "
          "`sim.chain_windows` are implemented and tested but not used in "
          "the headline experiments (defaults off); no result here depends "
          "on them.",
          "- The 120 series-window pairs of the primary test are not "
          "independent (series of a store share scenario blocks and "
          "constraints); the store-window and window-total tests are "
          "coarser but have little power (4 windows).",
          "- The tuned GA settings (population, SBX eta, mutation rate) "
          "come from tuning on the old shared-split scenarios and were not "
          "re-tuned.",
          "- `ga:dept_seeded` was added after the main design as an extra "
          "experiment; it is a candidate under the same pre-coded selection "
          "rule (which did not pick it), and it was not run under the Task-8 "
          "settings (those cover the selected `dept` variant and `item`).",
          f"- tuned_shared chose cover = {cover_hi:g} (the upper bound of "
          f"the cover range [1, {cover_hi:g}]) in "
          f"{int(lim.cover_at_upper_bound.sum())} of {len(lim)} main / "
          f"budget1.2 windows (store_delivery: "
          f"{int(lim_all.cover_at_upper_bound.sum())} of {len(lim_all)}). "
          "All methods share this range, so the bound was often active and "
          "results could change with a wider range; it was not "
          "widened because that would mean changing the design after "
          "seeing results (choices in `results/tuned_shared_params.csv`).",
          "- Powell stops when its own convergence test is met, so it used "
          "fewer evaluations than the 5,860 budget in some windows.",
          "- Not re-run under the new scenarios: the cost-ratio sensitivity "
          "and residual-scale uncertainty experiments and the open-loop "
          "210-gene GA; their old results are in "
          "`results/legacy_shared_split/` and must not be quoted as current.",
          "- The legacy numerical-method evidence (finite-difference "
          "gradient of zero almost everywhere because order quantities are "
          "whole cases, L-BFGS-B stalling at its start point, the "
          "newsvendor comparison) was not re-run, but it does not depend on "
          "the scenario split: it follows from the piecewise-constant "
          "objective, which is the same for any scenario set.", ""]
    p = RESULTS / "experiments_report.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p


# ============================================================= CLI stages
def run_analyse() -> str:
    cache = _load_cache()
    runs = runs_table(cache)
    runs.to_csv(RESULTS / "runs_all.csv", index=False)
    final, sel = select_final_variant(runs)
    sel.to_csv(RESULTS / "ga_variant_selection.csv", index=False)
    print("final GA variant (opt/eval scenario cost only):", final)
    bias_variance_table(runs).to_csv(RESULTS / "bias_variance_genes.csv",
                                     index=False)
    stats_tables(cache, final).to_csv(RESULTS / "stats_tests.csv",
                                      index=False)
    cover_bound_table(cache).to_csv(RESULTS / "tuned_shared_params.csv",
                                    index=False)
    posthoc_rules(runs).to_csv(RESULTS / "ga_variant_posthoc_rules.csv",
                               index=False)
    calibration_table().to_csv(RESULTS / "scenario_calibration.csv",
                               index=False)
    ms = main_methods(cache)
    cost_rank_table(cache, ["rule_z_fixed", "tuned_shared", f"ga:{final}"]
                    ).to_csv(RESULTS / "cost_calibration.csv", index=False)
    actual_table(cache, "main", ms).to_csv(
        RESULTS / "actual_cost_by_window.csv", index=False)
    g = runs[runs.setting == "main"]
    (g.groupby(["method", "window"])
      .agg(seeds=("seed", "nunique"), evals=("evals", "mean"),
           opt_mean=("opt_cost", "mean"), opt_std=("opt_cost", "std"),
           heldout_eval_mean=("heldout_eval_scenario_cost", "mean"),
           actual_mean=("actual_cost", "mean"),
           actual_std=("actual_cost", "std"),
           actual_min=("actual_cost", "min"),
           actual_max=("actual_cost", "max"))
      .reset_index().to_csv(RESULTS / "method_comparison_summary.csv",
                            index=False))
    rows = []
    for w in WINDOWS:
        for m in ("rule_z_fixed", "tuned_shared", f"ga:{final}"):
            r = best_by_opt(cache, "main", m, w)
            rows.append({"window": w, "method": m, "opt_cost": r["opt_cost"],
                         "heldout_eval_scenario_cost": r["eval_cost"],
                         "actual_cost": r["actual_cost"],
                         "actual_fill": r["actual_fill"],
                         **{f"actual_{k}": v for k, v in
                            r["actual_breakdown"].items()}})
    pd.DataFrame(rows).to_csv(RESULTS / "final_summary.csv", index=False)
    if any(k[0] != "main" for k in cache):
        joint_table(runs, final).to_csv(RESULTS / "joint_replenishment.csv",
                                        index=False)
    write_policy_params(cache, final)
    make_figures(cache, runs, final)
    return final


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all",
                    choices=["main", "joint", "extra", "analyse", "report",
                             "all"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if a.stage in ("main", "all"):
        run_pool(main_specs(), a.workers,
                 "main (baselines, GA variants, hill, SPSA, Powell)")
    if a.stage in ("joint", "all"):
        final, _ = select_final_variant(runs_table(_load_cache()))
        run_pool(joint_specs(final), a.workers,
                 f"joint (per_store_delivery, budget 1.2; GA {final})")
    if a.stage in ("extra", "all"):
        run_pool(extra_specs(), a.workers,
                 "extra (GA dept seeded with tuned_shared)")
    final = None
    if a.stage in ("analyse", "all", "report"):
        final = run_analyse()
    if a.stage in ("report", "all"):
        cache = _load_cache()
        runs = runs_table(cache)
        _, sel = select_final_variant(runs)
        print("wrote", write_report(cache, runs, final, sel))


if __name__ == "__main__":
    main()

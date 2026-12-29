"""Baseline (s, S) periodic-review policy (stage 6b).

Daily review, lead time 0, same 7-day forecast as the GA. For series i, day t:
    sigma_i  = std of the series' residuals (train CV folds + validation)
    s_t      = f_t + z * sigma_i                 reorder point
    S_t      = f_t + f_{t+1} + z * sigma_i       order-up-to (f_8 := f_7)
    position = on-hand after expiry at the start of day t (before delivery)
    if position < s_t: order ceil((S_t - position) / case_pack) cases
The order depends on the stock, so the baseline is a POLICY run per scenario.
If a store-day breaks the daily budget or the on-hand capacity, that store's
orders are scaled down proportionally and floored to whole cases.

Run `python src/baseline.py` to tune z, write results/*.csv, print checks.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src import inventory_sim as sim

ROOT = sim.ROOT
RESULTS = ROOT / "results"
RESIDUAL_PATH = ROOT / "data" / "processed" / "residual_pool.parquet"


def load_baseline_config() -> dict[str, Any]:
    """`baseline` section of config.yaml (z, z_grid)."""
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        full = yaml.safe_load(f)
    return full["baseline"]


def _grid(g: dict[str, float]) -> np.ndarray:
    return np.round(np.arange(g["start"], g["stop"] + g["step"] / 2,
                              g["step"]), 6)


def tune_shared(forecast: np.ndarray, opt: np.ndarray, init: np.ndarray,
                costs: sim.SimCosts, limits: sim.SimLimits,
                sigma: np.ndarray, grids: dict | None = None
                ) -> tuple[float, float, pd.DataFrame]:
    """Baseline 'tuned_shared': ONE (z, cover) shared by all series, found by
    grid search on the window's OPTIMISATION scenarios only (never on eval
    or actual demand). Returns (z, cover, table of all grid cost values)."""
    g = grids or load_baseline_config()["tuned_shared"]
    rows = []
    for z in _grid(g["z_grid"]):
        for cov in _grid(g["cover_grid"]):
            r = simulate_policy(forecast, opt, init, costs, limits, float(z),
                                sigma, cover=float(cov))
            rows.append({"z": float(z), "cover": float(cov),
                         "mean_total_cost": r["mean_total_cost"]})
    tab = pd.DataFrame(rows)
    best = tab.loc[tab["mean_total_cost"].idxmin()]
    return float(best["z"]), float(best["cover"]), tab


def residual_sigma(series: list[tuple[str, str]],
                   path: Path = RESIDUAL_PATH,
                   sources: list[str] | str | None = "config") -> np.ndarray:
    """Residual std [N] per series from the residual pool (CV + val only).

    sources="config": with scenarios.residual_split = "disjoint" only the
    optimisation sources (CV folds) are used, so the policy never sees the
    validation residuals that generate the evaluation scenarios;
    with "shared" the whole pool (old behaviour). A list selects explicitly.
    """
    pool = pd.read_parquet(path)
    if set(pool["source"].astype(str)) - {"cv_fold_1", "cv_fold_2",
                                          "cv_fold_3", "val"}:
        raise ValueError("residual pool contains non-train/val sources")
    if isinstance(sources, str) and sources == "config":
        with open(ROOT / "config.yaml", encoding="utf-8") as f:
            sc = yaml.safe_load(f)["scenarios"]
        sources = (sc["opt_sources"]
                   if sc.get("residual_split", "shared") == "disjoint"
                   else None)
    if sources is not None:
        pool = pool[pool["source"].astype(str).isin(sources)]
    sd = pool.groupby([pool["item_id"].astype(str),
                       pool["store_id"].astype(str)])["residual"].std()
    return sd.loc[series].to_numpy(float)


def simulate_policy(forecast: np.ndarray, demand: np.ndarray,
                    init_stock: np.ndarray, costs: sim.SimCosts,
                    limits: sim.SimLimits, z: float | np.ndarray,
                    sigma: np.ndarray, enforce_limits: bool = True,
                    cover: float | np.ndarray = 2.0) -> dict[str, Any]:
    """Run the (s, S) policy day by day on demand [S, N, T].

    Uses the simulator's own `day_step`, so stock/FIFO/expiry logic is shared.
    Returns the same keys as `sim.simulate` (budget/capacity violation are
    measured on the orders actually placed, i.e. after scaling) plus
    plan [S,N,T] (cases), scaled_budget / scaled_capacity (mean number of
    store-days per scenario that were scaled down), n_store_days and
    detail arrays sold/lost/spoiled/received/end_stock/onhand.
    """
    demand = np.asarray(demand, dtype=float)
    S, N, T = demand.shape
    pack, c = costs.case_pack, costs.unit_cost
    L = int(costs.shelf_life.max())
    expire_mask = np.arange(L)[None, :] >= (costs.shelf_life[:, None] - 1)
    M = len(limits.capacity_units)
    onehot = np.zeros((N, M)); onehot[np.arange(N), costs.store_idx] = 1.0
    # z and cover: scalar (the baseline: one z, cover = 2 days) or per series
    # [N] (policy GA). S_t = `cover` days of forecast starting at day t
    # (whole days + a fraction of the next; beyond day T the last forecast
    # is repeated) + z * sigma. cover = 2 reproduces f_t + f_{t+1} exactly.
    # With a lead time L (sim.lead_time_days) the policy also covers the L
    # days until an order arrives: s_t = f_t + ... + f_{t+L} + z*sigma and
    # S_t covers `cover` + L days. L = 0 is the old policy exactly.
    lead = int(costs.lead_time)
    zs = (np.asarray(z, dtype=float) * sigma)[:, None]          # [N, 1]
    cov = np.broadcast_to(np.asarray(cover, dtype=float), (N,)) + lead
    fut = lambda k: forecast[:, np.minimum(np.arange(T) + k, T - 1)]  # noqa
    s_pt = sum(fut(k) for k in range(lead + 1)) + zs            # [N, T]
    cover_fc = np.zeros((N, T))
    for k in range(4 + lead):
        w = np.clip(cov - k, 0.0, 1.0)[:, None]                 # [N, 1]
        cover_fc = cover_fc + w * fut(k)
    S_pt = cover_fc + zs

    stock = sim.init_buckets(init_stock, S, N, L)
    pipe = [np.zeros((S, N)) for _ in range(lead)]              # on order
    plan = np.zeros((S, N, T), dtype=int)
    sold = np.zeros((S, N, T)); spoiled = np.zeros((S, N, T))
    hold = np.zeros((S, N, T)); onhand = np.zeros((S, N, T))
    received = np.zeros((S, N, T))
    n_bud = n_cap = 0
    viol_b = 0.0
    for t in range(T):
        pos = stock.sum(2) + (sum(pipe) if lead else 0.0)       # [S, N]
        need = np.where(pos < s_pt[:, t], S_pt[:, t] - pos, 0.0)
        cases = np.ceil(np.clip(need, 0, None) / pack).astype(int)
        if enforce_limits:
            units = cases * pack
            spend = (units * c) @ onehot                        # [S, M]
            room = limits.capacity_units[None, :] - pos @ onehot
            ustore = units @ onehot
            with np.errstate(divide="ignore", invalid="ignore"):
                f_b = np.where(spend > 0, limits.daily_budget / spend, 1.0)
                f_c = np.where(ustore > 0, np.clip(room, 0, None) / ustore,
                               1.0)
            n_bud += int((f_b < 1).sum()); n_cap += int((f_c < 1).sum())
            f = np.minimum(1.0, np.minimum(f_b, f_c))[:, costs.store_idx]
            cases = np.where(f < 1, np.floor(cases * f + 1e-9),
                             cases).astype(int)
        plan[:, :, t] = cases
        if lead:                       # order of day t arrives on day t + lead
            pipe.append(cases * pack)
            arriving = pipe.pop(0)
        else:
            arriving = cases * pack
        received[:, :, t] = arriving
        stock, onhand[:, :, t], sold[:, :, t], spoiled[:, :, t], \
            hold[:, :, t] = sim.day_step(stock, arriving,
                                         demand[:, :, t], expire_mask)
    units = plan * pack[None, :, None]
    lost = demand - sold
    fixed_s = sim.fixed_cost_per_series(plan, costs)            # [S, N]
    spoil_s = (spoiled * costs.spoilage[None, :, None]).sum(2)  # [S, N]
    term_s = np.zeros((S, N))
    if costs.terminal_value:
        term_s = sim.terminal_charge(stock, sum(pipe) if lead else None,
                                     costs)
    br = {
        "fixed": fixed_s.sum(1),
        "holding": (hold * costs.holding[None, :, None]).sum((1, 2)),
        "stockout": (lost * costs.stockout[None, :, None]).sum((1, 2)),
        "spoilage": spoil_s.sum(1) + term_s.sum(1),
    }
    per_scn = sum(br.values())
    spend = np.einsum("snt,nm->smt", units * c[None, :, None], onehot)
    bviol = np.clip(spend - limits.daily_budget[None, :, None], 0, None)
    stock_store = np.einsum("snt,nm->smt", onhand, onehot)
    cviol = np.clip(stock_store - limits.capacity_units[None, :, None], 0,
                    None).sum((1, 2))
    return {
        "mean_total_cost": float(per_scn.mean()),
        "cost_breakdown": {k: float(v.mean()) for k, v in br.items()},
        "per_scenario_cost": per_scn,
        "purchase_spend": float((units * c[None, :, None]).sum((1, 2)).mean()),
        "fill_rate": float(sold.sum() / max(demand.sum(), 1e-12)),
        "lost_units": float(lost.sum((1, 2)).mean()),
        "spoiled_units": float(spoiled.sum((1, 2)).mean()),
        "budget_violation": float(bviol.sum((1, 2)).max()),
        "capacity_violation": float(cviol.max()),
        "scaled_budget": n_bud / S, "scaled_capacity": n_cap / S,
        "n_store_days": M * T,
        "plan": plan, "sold": sold, "lost": lost, "spoiled": spoiled,
        "received": received, "end_stock": stock.sum(2),
        "onhand": onhand, "hold": hold, "end_buckets": stock,
        "fixed_series": fixed_s, "terminal_series": term_s,
        "on_order": sum(pipe) if lead else np.zeros((S, N)),
    }


def series_costs(res: dict[str, Any], costs: sim.SimCosts) -> np.ndarray:
    """Cost of each series [S, N] from a `simulate_policy` result
    (fixed + holding + stockout + spoilage; sums to per_scenario_cost)."""
    return (res["fixed_series"]
            + (res["hold"] * costs.holding[None, :, None]
               + res["lost"] * costs.stockout[None, :, None]
               + res["spoiled"] * costs.spoilage[None, :, None]).sum(2)
            + res["terminal_series"])


def capacity_diagnosis(window: int = 1) -> pd.DataFrame:
    """Where does the forecast plan's capacity overflow come from?

    Splits end-of-window on-hand (units, per store, mean over eval
    scenarios) into: opening stock + forecast ordered (exact, unrounded)
    + case-pack rounding surplus - sold - spoiled. Prints per store/day
    violation and on-hand vs capacity.
    """
    costs, limits, init, win = sim.load_sim_setup(window)
    plan = sim.forecast_plan(win["forecast"], costs)
    ev = win["scenarios_eval"].astype(float)
    r = sim.simulate(plan, ev, init, costs, limits, True)
    oh = np.eye(len(limits.store_ids))[costs.store_idx]
    st = np.einsum("snt,nm->smt", r["onhand"], oh)
    cap = limits.capacity_units
    viol = np.clip(st - cap[None, :, None], 0, None).mean(0)
    days = [f"d{t + 1}" for t in range(st.shape[2])]
    ids = list(limits.store_ids)
    print(f"Window {window}: forecast plan, on-hand after delivery")
    print("capacity violation per store/day (units, mean over scenarios):")
    print(pd.DataFrame(viol, index=ids, columns=days).round(1).to_string())
    print("mean on-hand after delivery per store/day vs capacity:")
    print(pd.DataFrame(st.mean(0), index=ids, columns=days).round(0)
          .assign(capacity=cap).to_string())
    units = plan * costs.case_pack[:, None]
    parts = pd.DataFrame({
        "capacity": cap,
        "opening_stock": init @ oh,
        "forecast_ordered": win["forecast"].sum(1) @ oh,
        "rounding_surplus": (units - win["forecast"]).sum(1) @ oh,
        "mean_demand": ev.sum(2).mean(0) @ oh,
        "spoiled": r["spoiled"].sum(2).mean(0) @ oh,
        "end_stock": r["end_stock"].mean(0) @ oh,
    }, index=ids)
    print("7-day stock balance per store (units):")
    print(parts.round(0).to_string())
    return parts


def _row(window: int, z: float, r: dict[str, Any], tag: str) -> dict:
    return {"window": window, "z": z, "scenarios": tag,
            "mean_total_cost": r["mean_total_cost"],
            "purchase_spend": r["purchase_spend"],
            **{f"cost_{k}": v for k, v in r["cost_breakdown"].items()},
            "fill_rate": r["fill_rate"], "lost_units": r["lost_units"],
            "spoiled_units": r["spoiled_units"],
            "scaled_budget_store_days": r["scaled_budget"],
            "scaled_capacity_store_days": r["scaled_capacity"],
            "n_store_days": r["n_store_days"]}


def run_baseline_checks() -> bool:
    """Print PASS/FAIL for the baseline policy checks."""
    results = []

    def check(name, cond, detail=""):
        results.append(bool(cond))
        print(f"{'PASS' if cond else 'FAIL'}  {name}"
              + (f"  [{detail}]" if detail else ""))

    cfg = load_baseline_config()
    costs, limits, init, win = sim.load_sim_setup(1)
    series = [tuple(x.split("|")) for x in win["series"]]
    sigma = residual_sigma(series)
    fc = win["forecast"]
    opt = win["scenarios_opt"].astype(float)

    perfect = np.broadcast_to(fc, (3,) + fc.shape).copy()
    r = simulate_policy(fc, perfect, init, costs, limits, 0.0, sigma)
    share = r["spoiled_units"] / perfect.sum((1, 2)).mean()
    check("1 z=0, demand=forecast: fill rate ~1, minimal spoilage",
          r["fill_rate"] > 0.999 and share < 0.01,
          f"fill {r['fill_rate']:.4f}, spoiled {r['spoiled_units']:.1f} u "
          f"({share:.2%} of demand)")

    grid = sorted(cfg["z_grid"])
    fills = [simulate_policy(fc, opt, init, costs, limits, z, sigma)
             ["fill_rate"] for z in grid]
    check("2 fill rate non-decreasing in z, tolerance 0.002 (budget/capacity "
          "scaling can cause tiny dips at large z; 200 opt scenarios)",
          all(b >= a - 2e-3 for a, b in zip(fills, fills[1:])),
          ", ".join(f"z={z}: {f:.4f}" for z, f in zip(grid, fills)))

    z = cfg["z"]
    r = simulate_policy(fc, opt, init, costs, limits, z, sigma)
    check("3 never exceeds budget / capacity after scaling",
          r["budget_violation"] <= 1e-9 and r["capacity_violation"] <= 1e-9,
          f"max budget viol {r['budget_violation']:.2e}, max capacity viol "
          f"{r['capacity_violation']:.2e}; scaled store-days/scenario: "
          f"budget {r['scaled_budget']:.2f}, capacity "
          f"{r['scaled_capacity']:.2f} of {r['n_store_days']}")
    lhs = init[None, :] + r["received"].sum(2)
    rhs = r["sold"].sum(2) + r["spoiled"].sum(2) + r["end_stock"]
    check("4 units conserved", np.allclose(lhs, rhs),
          f"max err {np.abs(lhs - rhs).max():.1e}")
    # independent cross-check: replay each scenario's realised plan in simulate()
    diff = max(abs(sim.simulate(r["plan"][s], opt[s:s + 1], init, costs,
                                limits)["mean_total_cost"]
                   - r["per_scenario_cost"][s]) for s in range(5))
    check("4b policy cost == simulate() replay of its realised orders "
          "(5 scenarios)", diff < 1e-8, f"max diff {diff:.1e}")

    r2 = simulate_policy(fc, opt, init, costs, limits, z, residual_sigma(
        series))
    costs_b, limits_b, init_b, win_b = sim.load_sim_setup(1)
    r3 = simulate_policy(win_b["forecast"], win_b["scenarios_opt"], init_b,
                         costs_b, limits_b, z, sigma)
    check("5 same seed/scenario file -> identical results",
          np.array_equal(r2["per_scenario_cost"], r3["per_scenario_cost"])
          and np.array_equal(r2["plan"], r3["plan"]))

    ev = win["scenarios_eval"].astype(float)
    fp = sim.simulate(sim.forecast_plan(fc, costs), ev, init, costs, limits)
    pb = simulate_policy(fc, ev, init, costs, limits, z, sigma)
    tab = pd.DataFrame({"forecast_plan": fp["cost_breakdown"],
                        f"(s,S) z={z}": pb["cost_breakdown"]})
    tab.loc["TOTAL"] = [fp["mean_total_cost"], pb["mean_total_cost"]]
    tab.loc["purchase_spend"] = [fp["purchase_spend"], pb["purchase_spend"]]
    tab.loc["fill_rate"] = [fp["fill_rate"], pb["fill_rate"]]
    tab.loc["lost_units"] = [fp["lost_units"], pb["lost_units"]]
    tab.loc["spoiled_units"] = [fp["spoiled_units"], pb["spoiled_units"]]
    tab.loc["budget_viol"] = [fp["budget_violation"], pb["budget_violation"]]
    tab.loc["capacity_viol"] = [fp["capacity_violation"],
                                pb["capacity_violation"]]
    print("\n6 Window 1, 1000 eval scenarios: forecast plan vs (s,S)")
    print(tab.round(3).to_string())

    # 7 sanity: objective ranks zero orders > forecast plan > tuned baseline
    tuned = pd.read_csv(RESULTS / "baseline_z_tuning.csv")
    zt = float(tuned.loc[tuned["mean_total_cost"].idxmin(), "z"])
    zero_r = sim.simulate(np.zeros_like(fc, dtype=int), opt, init, costs,
                          limits)
    fc_r = sim.simulate(sim.forecast_plan(fc, costs), opt, init, costs, limits)
    bl_r = simulate_policy(fc, opt, init, costs, limits, zt, sigma)
    print("\n7 sanity on window 1, 200 opt scenarios:")
    for name, rr in (("zero orders", zero_r), ("forecast plan", fc_r),
                     (f"tuned baseline z={zt}", bl_r)):
        print(f"   {name:22s} cost {rr['mean_total_cost']:9.2f}   fill "
              f"{rr['fill_rate']:.3f}")
    check("7 cost(zero orders) > cost(forecast plan) > cost(tuned baseline)",
          zero_r["mean_total_cost"] > fc_r["mean_total_cost"]
          > bl_r["mean_total_cost"])
    # 8 tuned_shared (per-window shared z, cover) is the grid argmin on opt
    zs, cs, tab = tune_shared(fc, opt, init, costs, limits, sigma)
    rs = simulate_policy(fc, opt, init, costs, limits, zs, sigma, cover=cs)
    check("8 tuned_shared = grid argmin on the opt scenarios and <= any "
          "grid point (z, cover=2)",
          abs(rs["mean_total_cost"] - tab["mean_total_cost"].min()) < 1e-9
          and tab["mean_total_cost"].min()
          <= tab.query("cover == 2.0")["mean_total_cost"].min() + 1e-9,
          f"z={zs}, cover={cs}, cost {rs['mean_total_cost']:.2f} vs rule "
          f"{bl_r['mean_total_cost']:.2f}")
    print(f"\n{sum(results)}/{len(results)} baseline checks passed")
    return all(results)


def main() -> None:
    """Diagnose, tune z on window-1 opt scenarios, write results, check."""
    RESULTS.mkdir(exist_ok=True)
    print("=== 0. capacity diagnosis ===")
    capacity_diagnosis(1)

    cfg = load_baseline_config()
    costs, limits, init, win = sim.load_sim_setup(1)
    series = [tuple(x.split("|")) for x in win["series"]]
    sigma = residual_sigma(series)
    rows = []
    for z in cfg["z_grid"]:
        r = simulate_policy(win["forecast"], win["scenarios_opt"], init,
                            costs, limits, z, sigma)
        rows.append(_row(1, z, r, "opt200"))
    tune = pd.DataFrame(rows)
    tune.to_csv(RESULTS / "baseline_z_tuning.csv", index=False)
    z_best = float(tune.loc[tune["mean_total_cost"].idxmin(), "z"])
    print("\n=== 2. z tuning (window 1, 200 optimisation scenarios) ===")
    print(tune.round(3).to_string(index=False))
    print(f"chosen z = {z_best}")

    ev_rows, act_rows = [], []
    for k in range(1, 5):
        costs, limits, init, win = sim.load_sim_setup(k)
        fc = win["forecast"]
        ev_rows.append(_row(k, z_best, simulate_policy(
            fc, win["scenarios_eval"], init, costs, limits, z_best, sigma),
            "eval1000"))
        act_rows.append(_row(k, z_best, simulate_policy(
            fc, win["actual"][None].astype(float), init, costs, limits,
            z_best, sigma), "actual"))
    ev = pd.DataFrame(ev_rows)
    ev.to_csv(RESULTS / "baseline_window_results.csv", index=False)
    pd.DataFrame(act_rows).to_csv(RESULTS / "baseline_actual_results.csv",
                                  index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print("\n=== 3. baseline, eval scenarios, all windows ===")
    print(ev.round(3).to_string(index=False))
    print("\nbaseline on ACTUAL test demand:")
    print(pd.DataFrame(act_rows).round(3).to_string(index=False))
    print("\n=== 4. checks ===")
    if not run_baseline_checks():
        raise SystemExit("Baseline checks failed")


if __name__ == "__main__":
    main()

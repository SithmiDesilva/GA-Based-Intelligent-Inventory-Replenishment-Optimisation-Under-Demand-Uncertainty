"""Stage 5 - demand scenario generator (forecast + bootstrapped residuals).

Demand uncertainty is modelled as: demand = max(0, round(forecast + e)),
where e comes from a block bootstrap of out-of-sample forecast residuals.
Residuals are never taken from the test period.
"""

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import forecast as fc

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
POOL_PATH = PROC_DIR / "residual_pool.parquet"
SCENARIO_ROOT = PROC_DIR / "scenarios"
SERIES_COLS = ["item_id", "store_id"]
OVERLAP_PATH = ROOT / "results" / "scenario_overlap.csv"


def residual_split(cfg: dict[str, Any] | None = None) -> str:
    """'shared' (old) or 'disjoint' (opt: CV folds, eval: validation)."""
    split = (cfg or load_config())["scenarios"].get("residual_split",
                                                   "shared")
    if split not in ("shared", "disjoint"):
        raise ValueError(f"scenarios.residual_split must be 'shared' or "
                         f"'disjoint', got {split!r}")
    return split


def scenario_dir(split: str | None = None) -> Path:
    """Folder of the window_k.npz files for a residual split."""
    return SCENARIO_ROOT / (split or residual_split())


def pool_sources(role: str, split: str | None = None,
                 cfg: dict[str, Any] | None = None) -> list[str] | None:
    """Residual-pool sources for role 'opt' or 'eval' (None = whole pool)."""
    cfg = cfg or load_config()
    split = split or residual_split(cfg)
    if split == "shared":
        return None
    return list(cfg["scenarios"][f"{role}_sources"])


# ----------------------------------------------------------------- setup
def load_config() -> dict[str, Any]:
    """Read config.yaml; the 'scenarios' section is required."""
    cfg = fc.load_config()
    if "scenarios" not in cfg:
        raise KeyError("config.yaml has no 'scenarios' section")
    return cfg


def best_params_from_cv(path: str | Path = ROOT / "results"
                        / "forecast_cv_results.csv") -> dict[str, Any]:
    """Best Random Forest hyper-parameters (first row of the sorted CV)."""
    row = pd.read_csv(path).iloc[0]
    depth = None if pd.isna(row["max_depth"]) else int(row["max_depth"])
    return {"n_estimators": int(row["n_estimators"]), "max_depth": depth,
            "min_samples_leaf": int(row["min_samples_leaf"])}


def series_order(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Fixed series order (item_id, store_id) used for every array."""
    pairs = zip(df["item_id"].astype(str), df["store_id"].astype(str))
    return sorted(set(pairs))


# --------------------------------------------------------- residual pool
def cv_oof_residuals(train: pd.DataFrame, cfg: dict[str, Any],
                     best: dict[str, Any]) -> pd.DataFrame:
    """Out-of-fold residuals from the rolling-origin CV folds in TRAIN.

    For each fold the model (best hyper-parameters) is fitted on the data
    before the fold and predicts the next 28 days; residual = actual -
    clipped forecast. Only train rows are used.
    """
    if set(train["split"].astype(str)) != {"train"}:
        raise ValueError("cv_oof_residuals must receive train rows only")
    f = cfg["forecast"]
    x, y = fc.to_matrix(train), train["sales"].to_numpy(float)
    parts = []
    for k, (tr, va) in enumerate(fc.rolling_origin_folds(
            train, f["cv_folds"], f["cv_fold_days"]), 1):
        model = fc.make_rf(best, cfg).fit(x[tr], y[tr])
        pred = np.clip(model.predict(x[va]), 0, None)
        part = fc.build_predictions(train[va], pred)
        part["source"] = f"cv_fold_{k}"
        parts.append(part)
    pool = pd.concat(parts, ignore_index=True)
    pool["forecast"] = pool["forecast_rf"]
    pool["residual"] = pool["actual"] - pool["forecast"]
    return pool[["item_id", "store_id", "date", "dow", "demand_type",
                 "forecast", "actual", "residual", "source"]]


def build_residual_pool(cv_resid: pd.DataFrame, val_resid: pd.DataFrame,
                        test_start: pd.Timestamp) -> pd.DataFrame:
    """Combine CV out-of-fold residuals and the validation residuals.

    Raises if any residual dates from the test period.
    """
    val = val_resid.copy()
    val["source"] = "val"
    cols = ["item_id", "store_id", "date", "dow", "demand_type", "forecast",
            "actual", "residual", "source"]
    pool = pd.concat([cv_resid[cols], val[cols]], ignore_index=True)
    if (pool["date"] >= test_start).any():
        raise ValueError("Residual pool contains test-period dates")
    if pool.duplicated(SERIES_COLS + ["date"]).any():
        raise ValueError("Residual pool has duplicate series-days")
    return pool.sort_values(SERIES_COLS + ["date"]).reset_index(drop=True)


# ------------------------------------------------------------- generator
def _valid_block_starts(dates: np.ndarray, sources: np.ndarray,
                        block_len: int) -> np.ndarray:
    """Start indices whose block is consecutive days from ONE source."""
    ok = []
    for i in range(len(dates) - block_len + 1):
        span = dates[i:i + block_len]
        consecutive = (np.diff(span).astype("timedelta64[D]")
                       == np.timedelta64(1, "D")).all()
        if consecutive and len(set(sources[i:i + block_len])) == 1:
            ok.append(i)
    return np.array(ok, dtype=int)


def generate_scenarios(forecasts_7d: pd.DataFrame,
                       residual_pool: pd.DataFrame, n_scenarios: int,
                       seed: int, block_len: int = 7,
                       min_residuals: int = 28,
                       return_info: bool = False,
                       sources: list[str] | None = None,
                       min_blocks: int = 20):
    """Demand scenarios, array [S, n_series, block_len] of non-negative ints.

    forecasts_7d : item_id, store_id, date, forecast; exactly `block_len`
                   consecutive days per series. Series order = series_order().
    residual_pool: item_id, store_id, date, demand_type, residual, source.

    Method (block bootstrap):
    * per scenario and per STORE one block start is drawn; every item of
      that store uses residuals from the same source days (keeps the
      day-to-day correlation and the cross-item correlation in a store);
    * a block is `block_len` consecutive days from a single source segment;
    * `sources` restricts the pool to those residual sources (e.g. the CV
      folds for the optimisation set, "val" for the evaluation set); a
      block never straddles two sources, so disjoint source sets give
      scenario sets that share no source day;
    * demand = max(0, round(forecast + residual));
    * a series with fewer than `min_residuals` residuals (or a gap in the
      drawn block) borrows the block of a random series of the same
      demand_type; if that is also missing, a pooled-by-type residual is
      drawn at random.
    """
    order = series_order(forecasts_7d)
    n_series = len(order)
    fcast = np.zeros((n_series, block_len))
    fdf = forecasts_7d.assign(item_id=forecasts_7d["item_id"].astype(str),
                              store_id=forecasts_7d["store_id"].astype(str))
    for s, (item, store) in enumerate(order):
        g = fdf[(fdf["item_id"] == item) & (fdf["store_id"] == store)
                ].sort_values("date")
        if len(g) != block_len:
            raise ValueError(f"{item}/{store}: expected {block_len} forecast "
                             f"days, got {len(g)}")
        fcast[s] = g["forecast"].to_numpy(float)

    pool = residual_pool.assign(
        item_id=residual_pool["item_id"].astype(str),
        store_id=residual_pool["store_id"].astype(str))
    if sources is not None:
        pool = pool[pool["source"].astype(str).isin(sources)]
        if pool.empty:
            raise ValueError(f"no residuals for sources {sources}")
    wide = pool.pivot(index=SERIES_COLS, columns="date", values="residual")
    missing = [p for p in order if p not in wide.index]
    resid = wide.reindex(pd.MultiIndex.from_tuples(order)).to_numpy(float)
    dates = np.array(wide.columns, dtype="datetime64[ns]")
    src = (pool.drop_duplicates("date").set_index("date")["source"]
           .reindex(wide.columns).to_numpy())
    starts_ok = _valid_block_starts(dates, src, block_len)
    if len(starts_ok) == 0:
        raise ValueError("No valid residual blocks in the pool")
    if len(starts_ok) < min_blocks:
        msg = (f"only {len(starts_ok)} valid {block_len}-day blocks in the "
               f"residual pool (sources={sources}); fewer than {min_blocks}")
        warnings.warn(msg)
        print("WARNING:", msg)

    dtype_of = (pool.drop_duplicates(SERIES_COLS)
                .set_index(SERIES_COLS)["demand_type"])
    types = np.array([dtype_of.get((i, s), "unknown") for i, s in order])
    n_valid = np.isfinite(resid).sum(axis=1)
    short = n_valid < min_residuals
    donors = {t: np.where((types == t) & ~short)[0] for t in set(types)}

    rng = np.random.default_rng(seed)
    out = np.zeros((n_scenarios, n_series, block_len), dtype=np.int32)
    offs = np.arange(block_len)
    stores = sorted({s for _, s in order})
    n_borrowed = 0
    drawn = []
    for store in stores:
        starts = rng.choice(starts_ok, size=n_scenarios)
        drawn.append(starts)
        idx = starts[:, None] + offs[None, :]
        for s in [i for i, (_, st) in enumerate(order) if st == store]:
            block = resid[s][idx] if not short[s] else np.full(idx.shape,
                                                               np.nan)
            for r in np.where(np.isnan(block).any(axis=1))[0]:
                cands = [d for d in donors.get(types[s], []) if d != s]
                for d in rng.permutation(cands):
                    if np.isfinite(resid[d][idx[r]]).all():
                        block[r] = resid[d][idx[r]]
                        n_borrowed += 1
                        break
                else:                              # pooled i.i.d. fallback
                    allv = resid[types == types[s]]
                    allv = allv[np.isfinite(allv)]
                    block[r] = rng.choice(allv, size=block_len)
                    n_borrowed += 1
            out[:, s, :] = np.maximum(0, np.rint(fcast[s][None, :] + block)
                                      ).astype(np.int32)
    if return_info:
        return out, {"order": order, "types": types,
                     "n_valid_blocks": len(starts_ok),
                     "stores": stores, "sources": sources,
                     "block_len": block_len,
                     # first source day of every drawn block [S, n_stores]
                     "block_start_dates": dates[np.array(drawn).T],
                     "n_borrowed_rows": n_borrowed,
                     "missing_series": missing}
    return out


# ----------------------------------------------- opt / eval independence
def block_overlap(info_opt: dict, info_eval: dict,
                  window: int | None = None) -> pd.DataFrame:
    """How much the evaluation blocks reuse the optimisation blocks.

    One row per store: the share of evaluation store-blocks whose first
    source day equals the first day of some optimisation block
    ('identical_block_pct'), and the share of the source days used by
    evaluation blocks that are also used by optimisation blocks
    ('shared_day_pct'). Both are 0 for residual_split = 'disjoint'.
    """
    bl = info_opt["block_len"]
    rows = []
    for j, store in enumerate(info_opt["stores"]):
        a = info_opt["block_start_dates"][:, j]
        b = info_eval["block_start_dates"][:, j]
        ua, ub = np.unique(a), np.unique(b)
        span = np.arange(bl).astype("timedelta64[D]")
        da = set((ua[:, None] + span[None, :]).ravel().tolist())
        db = set((ub[:, None] + span[None, :]).ravel().tolist())
        rows.append({"window": window, "store": store,
                     "opt_distinct_blocks": len(ua),
                     "eval_distinct_blocks": len(ub),
                     "identical_block_pct": 100 * float(np.isin(b, ua).mean()),
                     "shared_day_pct": 100 * len(da & db) / len(db)})
    return pd.DataFrame(rows)


def scenarios_for_window(win: pd.DataFrame, pool: pd.DataFrame, k: int,
                         cfg: dict[str, Any] | None = None,
                         split: str | None = None):
    """(opt, eval, info_opt, info_eval, seeds) of planning window k (1-based)
    under the configured residual split."""
    cfg = cfg or load_config()
    sc = cfg["scenarios"]
    split = split or residual_split(cfg)
    bl = sc["block_len"]
    s_opt, s_eval = sc["seed_opt"] + k, sc["seed_eval"] + k
    common = dict(block_len=bl, min_residuals=sc["min_residuals"],
                  return_info=True, min_blocks=sc.get("min_blocks", 20))
    opt, i_opt = generate_scenarios(
        win, pool, sc["n_scenarios_opt"], s_opt,
        sources=pool_sources("opt", split, cfg), **common)
    ev, i_ev = generate_scenarios(
        win, pool, sc["n_scenarios_eval"], s_eval,
        sources=pool_sources("eval", split, cfg), **common)
    return opt, ev, i_opt, i_ev, (s_opt, s_eval)


def regenerate_windows(split: str | None = None, write: bool = True
                       ) -> pd.DataFrame:
    """Rebuild the 4 window_k.npz files for a residual split from the saved
    residual pool and test forecasts; returns the opt/eval overlap table."""
    cfg = load_config()
    split = split or residual_split(cfg)
    sc = cfg["scenarios"]
    pool = pd.read_parquet(POOL_PATH)
    test_fc = pd.read_parquet(PROC_DIR / "test_forecasts.parquet")
    windows = planning_windows(test_fc, sc["n_windows"], sc["block_len"])
    order = series_order(test_fc)
    out, parts = scenario_dir(split), []
    for k, w in enumerate(windows, 1):
        opt, ev, i_opt, i_ev, seeds = scenarios_for_window(w, pool, k, cfg,
                                                           split)
        if write:
            save_window(out / f"window_{k}.npz", k, w, opt, ev, seeds, order,
                        sc["block_len"])
        parts.append(block_overlap(i_opt, i_ev, k).assign(split=split))
    table = pd.concat(parts, ignore_index=True)
    if write:
        table.to_csv(OVERLAP_PATH if split == residual_split(cfg)
                     else OVERLAP_PATH.with_name(
                         f"scenario_overlap_{split}.csv"), index=False)
    return table


# ------------------------------------------------------- planning windows
def planning_windows(test_fc: pd.DataFrame, n_windows: int,
                     block_len: int) -> list[pd.DataFrame]:
    """Split the test forecasts into consecutive `block_len`-day windows."""
    days = np.sort(test_fc["date"].unique())
    if len(days) < n_windows * block_len:
        raise ValueError("Not enough test days for the planning windows")
    windows = []
    for k in range(n_windows):
        chunk = days[k * block_len:(k + 1) * block_len]
        windows.append(test_fc[test_fc["date"].isin(chunk)].copy())
    return windows


def actual_matrix(window: pd.DataFrame, order: list[tuple[str, str]],
                  block_len: int) -> np.ndarray:
    """Actual demand [n_series, block_len] in the series order."""
    w = window.assign(item_id=window["item_id"].astype(str),
                      store_id=window["store_id"].astype(str))
    out = np.zeros((len(order), block_len))
    for s, (item, store) in enumerate(order):
        g = w[(w["item_id"] == item) & (w["store_id"] == store)
              ].sort_values("date")
        out[s] = g["actual"].to_numpy(float)
    return out


def save_window(path: Path, k: int, window: pd.DataFrame,
                opt: np.ndarray, ev: np.ndarray, seeds: tuple[int, int],
                order: list[tuple[str, str]], block_len: int) -> None:
    """Write one planning window (opt set, eval set, actual) to .npz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    days = np.sort(window["date"].unique())
    fdf = window.assign(item_id=window["item_id"].astype(str),
                        store_id=window["store_id"].astype(str))
    forecast = np.vstack([
        fdf[(fdf["item_id"] == i) & (fdf["store_id"] == s)]
        .sort_values("date")["forecast"].to_numpy(float) for i, s in order])
    np.savez_compressed(
        path, window=k, scenarios_opt=opt, scenarios_eval=ev,
        actual=actual_matrix(window, order, block_len), forecast=forecast,
        series=np.array([f"{i}|{s}" for i, s in order]),
        dates=np.array([str(pd.Timestamp(d).date()) for d in days]),
        seed_opt=seeds[0], seed_eval=seeds[1])


# ----------------------------------------------------------- diagnostics
def coverage_by_type(eval_sets: list[np.ndarray], actuals: list[np.ndarray],
                     types: np.ndarray, lo: float = 0.05,
                     hi: float = 0.95) -> pd.DataFrame:
    """Share of actual days inside the scenario [lo, hi] quantile band.

    eval_sets: list over windows of [S, n_series, days]; actuals the
    matching [n_series, days]. Returns coverage overall and per type.
    """
    inside = []
    for ev, act in zip(eval_sets, actuals):
        q_lo = np.quantile(ev, lo, axis=0)
        q_hi = np.quantile(ev, hi, axis=0)
        inside.append((act >= q_lo) & (act <= q_hi))
    inside = np.concatenate(inside, axis=1)          # [n_series, all days]
    rows = [{"group": "all", "cells": inside.size,
             "coverage": float(inside.mean())}]
    for t in sorted(set(types)):
        m = types == t
        rows.append({"group": t, "cells": int(inside[m].size),
                     "coverage": float(inside[m].mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ self checks
def run_scenario_checks() -> bool:
    """PASS/FAIL checks of the residual split and the opt/eval overlap."""
    ck = fc.Checker()
    cfg = load_config()
    pool = pd.read_parquet(POOL_PATH)
    test_fc = pd.read_parquet(PROC_DIR / "test_forecasts.parquet")
    sc = cfg["scenarios"]
    w1 = planning_windows(test_fc, sc["n_windows"], sc["block_len"])[0]
    res = {}
    for split in ("shared", "disjoint"):
        opt, ev, i_opt, i_ev, _ = scenarios_for_window(w1, pool, 1, cfg, split)
        res[split] = (opt, ev, block_overlap(i_opt, i_ev, 1), i_opt, i_ev)
    ov_s, ov_d = res["shared"][2], res["disjoint"][2]
    ck.check("shared split: eval blocks reuse opt blocks (old behaviour)",
             ov_s["identical_block_pct"].min() > 50,
             f"{ov_s['identical_block_pct'].round(1).tolist()} %")
    ck.check("disjoint split: no eval block equals an opt block",
             (ov_d["identical_block_pct"] == 0).all())
    ck.check("disjoint split: opt and eval share no source day",
             (ov_d["shared_day_pct"] == 0).all())
    _, _, _, i_opt, i_ev = res["disjoint"]
    ck.check("disjoint pools have >= min_blocks valid blocks",
             min(i_opt["n_valid_blocks"], i_ev["n_valid_blocks"])
             >= sc.get("min_blocks", 20),
             f"opt {i_opt['n_valid_blocks']}, eval {i_ev['n_valid_blocks']}")
    src = pool.drop_duplicates("date").set_index("date")["source"]
    d_opt = pd.DatetimeIndex(np.unique(i_opt["block_start_dates"]))
    d_ev = pd.DatetimeIndex(np.unique(i_ev["block_start_dates"]))
    ck.check("opt blocks start in CV folds only, eval blocks in val only",
             set(src.reindex(d_opt)) <= set(sc["opt_sources"])
             and set(src.reindex(d_ev)) <= set(sc["eval_sources"]))
    last = d_ev + pd.Timedelta(days=sc["block_len"] - 1)
    ck.check("no block straddles a pool boundary",
             (src.reindex(last).to_numpy() == src.reindex(d_ev).to_numpy()
              ).all())
    ck.check("shared split reproduces the saved old scenario files",
             not scenario_dir("shared").exists()
             or np.array_equal(
                 np.load(scenario_dir("shared") / "window_1.npz")[
                     "scenarios_opt"], res["shared"][0]))
    return ck.summary()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--regenerate", action="store_true",
                    help="rebuild the window_k.npz files of the config split")
    ap.add_argument("--split", default=None)
    a = ap.parse_args()
    if a.regenerate:
        print(regenerate_windows(a.split).round(1).to_string())
    raise SystemExit(0 if run_scenario_checks() else 1)

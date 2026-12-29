"""FastAPI service for the GA-based inventory replenishment project.

Run:  uvicorn api.main:app --reload
      dashboard at http://127.0.0.1:8000, raw API docs at /docs

No new modelling: every endpoint calls the existing modules in `src/`
(simulator, (s,S) baseline, policy GA, experiments helpers) and the saved
results (`results/ga_policy_params_w*.csv`, `results/hill_policy_genes.csv`,
`results/tuned_shared_params.csv`,
`data/processed/scenarios/*.npz`, `models/rf_forecaster.joblib`).
"""
from __future__ import annotations

import hashlib
import pickle
import platform
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import src.baseline as bl            # noqa: E402
import src.experiments as exp        # noqa: E402
import src.ga as ga                        # noqa: E402
import src.inventory_sim as sim      # noqa: E402

from api import schemas as S     # noqa: E402

VERSION = "1.0.0"
MODEL_PATH = ROOT / "models" / "rf_forecaster.joblib"
CONFIG_PATH = ROOT / "config.yaml"
RESULTS = ROOT / "results"
N_WINDOWS = 4
STORES = ("CA_1", "TX_1", "WI_1")

DESCRIPTION = """\
Forecast demand, optimise (s,S) replenishment with a genetic algorithm and place daily store orders.

* `GET /health` - status, model and config identity
* `GET /series` - the 30 item/store series
* `POST /forecast` - 7-day demand forecast for a window
* `POST /optimise` - GA / basic rule / tuned rule / hill-climber policy, day-1 order and expected cost
* `POST /simulate` - evaluate a policy on 1000 scenarios and actual demand
* `POST /order` - today's orders for one store
* `GET /results/summary` - the saved evaluation tables (read-only)

A dashboard for non-technical users is served at `/`.
"""
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="GA inventory replenishment API",
    version=VERSION,
    description=DESCRIPTION,
    docs_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/docs", include_in_schema=False)
def custom_docs():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url or "/openapi.json", title="GA Inventory API",
        swagger_css_url="/static/pastel.css",
        swagger_favicon_url="/static/favicon.svg",
        swagger_ui_parameters={"docExpansion": "none",
                               "defaultModelsExpandDepth": -1,
                               "syntaxHighlight.theme": "nord",
                               "tryItOutEnabled": True})


@app.get("/", include_in_schema=False)
def root():
    """Dashboard for non-technical users (static page calling this API)."""
    return FileResponse(STATIC / "index.html", media_type="text/html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(STATIC / "favicon.svg", media_type="image/svg+xml")


_LOCK = threading.Lock()          # GA / hill climber use global RNG state
_CTX: dict = {}
_GENES: dict = {}


# ------------------------------------------------------------------ helpers
def _windows() -> dict[str, int]:
    """window start date -> window number (from the saved scenario files)."""
    if "windows" not in _CTX:
        out = {}
        for k in range(1, N_WINDOWS + 1):
            with np.load(sim.scenario_dir() / f"window_{k}.npz",
                          allow_pickle=True) as d:
                out[str(d["dates"][0])] = k
        _CTX["windows"] = out
    return _CTX["windows"]


def _window(start: str) -> int:
    w = _windows()
    if start not in w:
        raise HTTPException(422, f"Unknown window_start '{start}'. "
                                 f"Valid values: {sorted(w)}")
    return w[start]


def _ctx(w: int, budget_ratio: float | None = None) -> ga.GAContext:
    key = (w, budget_ratio)
    if key not in _CTX:
        if budget_ratio is None:
            _CTX[key] = ga.GAContext(w)
        else:
            _CTX[key] = exp.make_ctx(
                {"window": w, "cost": {"daily_budget_ratio": budget_ratio}})
    return _CTX[key]


def _series(ctx: ga.GAContext) -> list[tuple[str, str]]:
    return [tuple(s.split("|")) for s in ctx.win["series"]]


def _cost_table() -> pd.DataFrame:
    if "ct" not in _CTX:
        _CTX["ct"] = pd.read_csv(sim.COST_TABLE_PATH)
    return _CTX["ct"]


def _vec(v, ctx: ga.GAContext, name: str) -> np.ndarray:
    """list (30) or dict 'item|store' -> array in series order."""
    keys = list(ctx.win["series"])
    if isinstance(v, dict):
        bad = sorted(set(v) - set(keys))
        miss = [k for k in keys if k not in v]
        if bad or miss:
            raise HTTPException(
                422, f"{name}: unknown keys {bad[:3]}, missing {miss[:3]} "
                     f"(expected the 30 'item_id|store_id' keys of GET /series)")
        return np.array([v[k] for k in keys], float)
    if len(v) != len(keys):
        raise HTTPException(422, f"{name}: expected {len(keys)} values, "
                                 f"got {len(v)}")
    return np.array(v, float)


def _on_hand(req: dict | None, ctx: ga.GAContext) -> np.ndarray:
    if req is None:
        return ctx.init.astype(float)
    keys = list(ctx.win["series"])
    bad = sorted(set(req) - set(keys))
    if bad:
        raise HTTPException(422, f"on_hand: unknown series {bad[:3]}; "
                                 f"keys look like '{keys[0]}'")
    x = ctx.init.astype(float).copy()
    for k, v in req.items():
        x[keys.index(k)] = v
    return x


def _saved_policy(w: int, ctx: ga.GAContext,
                  gene_sharing: str | None = None) -> np.ndarray | None:
    """Saved best (by opt cost) GA parameters; None if not saved. With
    `gene_sharing` the file of that variant, else the final variant's."""
    name = (f"ga_policy_params_{gene_sharing}_w{w}.csv" if gene_sharing
            else f"ga_policy_params_w{w}.csv")
    if not (RESULTS / name).exists():
        return None
    df = pd.read_csv(RESULTS / name)
    df["key"] = df["item_id"] + "|" + df["store_id"]
    df = df.set_index("key").loc[list(ctx.win["series"])]
    return np.concatenate([df["z_ga"].to_numpy(), df["cover_ga"].to_numpy()])


def _cached_hill(seed: int, w: int):
    """Saved hill-climber genes: results/hill_policy_genes.csv (written by
    `python -m src.experiments --stage analyse`), else the experiments
    cache if present."""
    csv = RESULTS / "hill_policy_genes.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        row = df[(df.window == w) & (df.seed == seed)]
        if len(row):
            return row.filter(regex=r"^x\d+$").iloc[0].to_numpy(float)
    p = RESULTS / "experiments_cache.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        c = pickle.load(f)
    r = c.get(("main", "hill", w, seed))
    return None if r is None else np.asarray(r["x"], float)


def _tuned_shared(w: int, ratio: float | None) -> tuple[float, float, str]:
    """tuned_shared's saved (z, cover) for window w: the 'main' setting, or
    'budget1.2' when budget_ratio is 1.2 (the only other saved budget)."""
    if ratio is None:
        setting = "main"
    elif abs(ratio - 1.2) < 1e-9:
        setting = "budget1.2"
    else:
        raise HTTPException(
            422, "tuned_shared parameters are saved only for the normal "
                 "budget (omit budget_ratio) and for budget_ratio 1.2")
    csv = RESULTS / "tuned_shared_params.csv"
    if not csv.exists():
        raise HTTPException(
            503, "results/tuned_shared_params.csv is missing. Run "
                 "`python -m src.experiments --stage analyse`.")
    df = pd.read_csv(csv)
    row = df[(df.setting == setting) & (df.window == w)]
    if row.empty:
        raise HTTPException(503, f"No tuned_shared row for setting "
                                 f"'{setting}', window {w}")
    return float(row.z.iloc[0]), float(row.cover.iloc[0]), setting


def _genes(w: int, method: str, seed: int, n_gen, ratio,
           gene_sharing: str | None = None) -> tuple:
    """-> (genes [60], ctx, source). Uses saved results unless a re-run is
    requested (n_generations or budget_ratio given) or none is saved."""
    ctx = _ctx(w, ratio)
    rerun = n_gen is not None or ratio is not None
    if method == "baseline":
        return (ga.baseline_genes(ctx), ctx,
                "basic rule (rule_z_fixed, z tuned on week 1, cover 2)")
    if method == "tuned_shared":
        z, cover, setting = _tuned_shared(w, ratio)
        return (np.concatenate([np.full(ctx.N, z), np.full(ctx.N, cover)]),
                ctx, f"tuned rule (tuned_shared, one z and cover per week; "
                     f"saved, results/tuned_shared_params.csv, {setting})")
    key = (w, method, seed, n_gen, ratio, gene_sharing)
    if key in _GENES:
        return _GENES[key]
    if method == "policy_ga":
        saved = None if rerun else _saved_policy(w, ctx, gene_sharing)
        if saved is not None:
            out = (saved, ctx, "saved")
        else:
            with _LOCK:
                r = ga.run_policy_ga(
                    w, seed, {"generations": n_gen or 30, "max_evals": 0,
                              "gene_sharing": gene_sharing or "series"},
                    ctx=ctx)
            out = (np.asarray(r["best_x"], float), ctx, "rerun")
    else:  # hill_climber
        x = _cached_hill(seed, w) if not rerun else None
        if x is not None:
            out = (x, ctx, "saved")
        else:
            budget = int(min(max((n_gen or 20) * 58, 60), 5860))
            spec = {"setting": "main", "method": "hill", "window": w,
                    "seed": seed, "budget": budget,
                    "ctx": ({"cost": {"daily_budget_ratio": ratio}}
                            if ratio is not None else {})}
            with _LOCK:
                r = exp.run_job(spec)
            out = (np.asarray(r["x"], float), ctx, "rerun")
    _GENES[key] = out
    return out


def _metrics(res: dict, demand_is_scenarios: bool = True) -> dict:
    out = {
        "cost_mean": res["mean_total_cost"],
        "cost_breakdown": res["cost_breakdown"],
        "fill_rate": res["fill_rate"],
        "lost_units": res["lost_units"],
        "spoiled_units": res["spoiled_units"],
        "purchase_spend": res["purchase_spend"],
        "budget_violation": res["budget_violation"],
        "capacity_violation": res["capacity_violation"],
        "store_days_scaled_for_budget": res.get("scaled_budget", 0.0),
        "store_days_scaled_for_capacity": res.get("scaled_capacity", 0.0),
    }
    if demand_is_scenarios:
        c = np.asarray(res["per_scenario_cost"])
        out["cost_p5"] = float(np.percentile(c, 5))
        out["cost_p95"] = float(np.percentile(c, 95))
    return out


def _day_orders(ctx: ga.GAContext, x: np.ndarray, on_hand: np.ndarray,
                t: int = 0) -> np.ndarray:
    """Cases ordered today (day t of the window) for stock `on_hand` [N].
    Exact: the policy looks ahead with the last forecast repeated, so
    running it on forecast[:, t:] gives the same day-t decision."""
    fc = ctx.forecast[:, t:]
    zero = np.zeros((1, ctx.N, fc.shape[1]))
    r = bl.simulate_policy(fc, zero, on_hand, ctx.costs, ctx.limits,
                           x[:ctx.N], ctx.sigma, cover=x[ctx.N:])
    return r["plan"][0, :, 0].astype(int)


# ---------------------------------------------------------------- endpoints
@app.get("/health", response_model=S.Health, tags=["meta"])
def health():
    """Liveness plus model / config identity."""
    import fastapi
    import numpy
    import pydantic
    cfg = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
    st = MODEL_PATH.stat() if MODEL_PATH.exists() else None
    return S.Health(
        status="ok" if st else "degraded: forecaster file missing",
        version=VERSION,
        model={"name": "RandomForest 7-day-ahead forecaster",
               "path": str(MODEL_PATH.relative_to(ROOT)),
               "size_mb": round(st.st_size / 1e6, 1) if st else None,
               "modified": datetime.fromtimestamp(
                   st.st_mtime, timezone.utc).isoformat() if st else None},
        config_sha256=cfg,
        windows=sorted(_windows()),
        packages={"python": platform.python_version(),
                  "numpy": numpy.__version__, "pandas": pd.__version__,
                  "fastapi": fastapi.__version__,
                  "pydantic": pydantic.__version__})


@app.get("/series", response_model=list[S.SeriesInfo], tags=["data"])
def list_series():
    """The 30 series (10 items x 3 stores) in model order."""
    ctx = _ctx(1)
    ct = _cost_table()
    info: dict[tuple[str, str], dict] = {
        (str(row["item_id"]), str(row["store_id"])): row
        for row in ct.to_dict(orient="records")}
    out = []
    for item, store in _series(ctx):
        r = info[(item, store)]
        out.append(S.SeriesInfo(item_id=item, store_id=store,
                                dept_id=str(r["dept_id"]),
                                shelf_life_days=int(r["shelf_life"]),
                                case_pack=int(r["case_pack"])))
    return out


@app.post("/forecast", response_model=S.ForecastResponse, tags=["forecast"])
def forecast(req: S.ForecastRequest):
    """7-day random-forest forecast per series (saved test forecasts),
    with the realised demand for comparison."""
    w = _window(req.window_start)
    ctx = _ctx(w)
    return S.ForecastResponse(
        window_start=req.window_start,
        dates=[str(d) for d in ctx.win["dates"]],
        model="rf_forecaster (data/processed/test_forecasts.parquet)",
        series=[S.ForecastItem(item_id=i, store_id=s,
                               forecast=ctx.forecast[n].round(3).tolist(),
                               actual=ctx.actual[n].tolist())
                for n, (i, s) in enumerate(_series(ctx))])


@app.post("/optimise", response_model=S.OptimiseResponse, tags=["optimise"])
def optimise(req: S.OptimiseRequest):
    """Policy parameters (z, cover per series), day-1 order for the current
    stock and expected cost over the 1000 evaluation scenarios.

    Default = saved best policy-GA parameters (fast). `n_generations` or
    `budget_ratio` re-runs the search (policy_ga: ~2 s per generation).
    `baseline` is the basic rule (rule_z_fixed); `tuned_shared` is the tuned
    rule, read from results/tuned_shared_params.csv (nothing is re-tuned)."""
    t0 = time.perf_counter()
    w = _window(req.window_start)
    x, ctx, source = _genes(w, req.method, req.seed, req.n_generations,
                            req.budget_ratio, req.gene_sharing)
    oh = _on_hand(req.on_hand, ctx)
    r = ga.policy_run(ctx, x, ctx.ev)
    base = ga.policy_run(ctx, ga.baseline_genes(ctx), ctx.ev)["mean_total_cost"]
    cases = _day_orders(ctx, x, oh, 0)
    pack = ctx.costs.case_pack
    c = np.asarray(r["per_scenario_cost"])
    return S.OptimiseResponse(
        window_start=req.window_start, method=req.method, source=source,
        seed=req.seed, n_eval_scenarios=int(len(c)),
        expected_cost=S.CostSummary(mean=float(c.mean()),
                                    p5=float(np.percentile(c, 5)),
                                    p95=float(np.percentile(c, 95))),
        cost_breakdown=r["cost_breakdown"], fill_rate=r["fill_rate"],
        purchase_spend=r["purchase_spend"], baseline_expected_cost=base,
        improvement_vs_baseline_pct=float(100 * (base - c.mean()) / base),
        runtime_seconds=round(time.perf_counter() - t0, 3),
        series=[S.SeriesDecision(
            item_id=i, store_id=s, z=float(x[n]),
            cover_days=float(x[ctx.N + n]), on_hand=float(oh[n]),
            day1_order_cases=int(cases[n]),
            day1_order_units=int(cases[n] * pack[n]))
            for n, (i, s) in enumerate(_series(ctx))])


@app.post("/simulate", response_model=S.SimulateResponse, tags=["simulate"])
def simulate(req: S.SimulateRequest):
    """Evaluate a policy on the 1000 evaluation scenarios and on the actual
    demand of the window. Give `method` (saved policy) or explicit `params`."""
    w = _window(req.window_start)
    ctx = _ctx(w)
    label: str
    if req.params is not None:
        x = np.concatenate([_vec(req.params.z, ctx, "z"),
                            _vec(req.params.cover, ctx, "cover")])
        label = "custom params"
    elif req.method is not None:
        x, ctx, _ = _genes(w, req.method, req.seed, None, None)
        label = req.method
    else:  # unreachable: SimulateRequest requires exactly one of the two
        raise HTTPException(422, "give exactly one of 'method' or 'params'")
    ev = ga.policy_run(ctx, x, ctx.ev)
    ac = ga.policy_run(ctx, x, ctx.actual[None])
    return S.SimulateResponse(
        window_start=req.window_start, policy=label,
        eval_scenarios={"n": int(ctx.ev.shape[0]), **_metrics(ev)},
        actual_demand=_metrics(ac, demand_is_scenarios=False))


@app.post("/order", response_model=S.OrderResponse, tags=["operations"])
def order(req: S.OrderRequest):
    """Today's orders for one store from the stored policy, given on-hand."""
    if req.store_id not in STORES:
        raise HTTPException(404, f"Unknown store_id '{req.store_id}'. "
                                 f"Valid values: {list(STORES)}")
    where = None
    for start, w in _windows().items():
        dates = [str(d) for d in _ctx(w).win["dates"]]
        if req.date in dates:
            where = (w, dates.index(req.date), start)
    if where is None:
        allowed = [str(d) for w in _windows().values()
                   for d in _ctx(w).win["dates"]]
        raise HTTPException(422, f"Date '{req.date}' is outside the test "
                                 f"period. Valid dates: {min(allowed)} to "
                                 f"{max(allowed)}")
    w, t, start = where
    x, ctx, _ = _genes(w, req.method, 1, None, None)
    ser = _series(ctx)
    idx = [n for n, (_, s) in enumerate(ser) if s == req.store_id]
    items = [ser[n][0] for n in idx]
    bad = sorted(set(req.on_hand) - set(items))
    miss = [i for i in items if i not in req.on_hand]
    if bad or miss:
        raise HTTPException(422, f"on_hand must list exactly the items of "
                                 f"{req.store_id}: {items}. Unknown: {bad}, "
                                 f"missing: {miss}")
    oh = ctx.init.astype(float).copy()
    for n, i in zip(idx, items):
        oh[n] = req.on_hand[i]
    cases = _day_orders(ctx, x, oh, t)
    pack, uc = ctx.costs.case_pack, ctx.costs.unit_cost
    m = int(ctx.costs.store_idx[idx[0]])
    in_store = np.array(idx)
    total_stock = float(oh[in_store].sum())
    spend = float((cases[in_store] * pack[in_store] * uc[in_store]).sum())
    return S.OrderResponse(
        store_id=req.store_id, date=req.date, window_start=start, day_index=t,
        method=req.method,
        orders=[S.OrderLine(item_id=i, on_hand=float(oh[n]),
                            order_cases=int(cases[n]),
                            order_units=int(cases[n] * pack[n]))
                for n, i in zip(idx, items)],
        total_cases=int(cases[in_store].sum()), spend=round(spend, 2),
        daily_budget=float(ctx.limits.daily_budget[m]),
        capacity_units=float(ctx.limits.capacity_units[m]),
        capacity_room_units=float(ctx.limits.capacity_units[m] - total_stock))


# --------------------------------------------------------- saved results
_SUMMARY_FILES = {
    "actual_cost_by_window": "actual_cost_by_window.csv",
    "genes_vs_cost": "bias_variance_genes.csv",
    "joint_replenishment": "joint_replenishment.csv",
    "headline_stats": "stats_tests.csv",
    "tuned_rule_params": "tuned_shared_params.csv",
    "variant_selection": "ga_variant_selection.csv",
}


def _records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-safe records (NaN -> null)."""
    df = df.astype(object).where(df.notna(), None)
    return df.to_dict(orient="records")


@app.get("/results/summary", tags=["results"])
def results_summary():
    """The already-generated evaluation tables in `results/` as JSON
    (read-only; nothing is computed or re-run): actual-demand cost per
    window and method, genes vs cost, joint replenishment, the paired
    actual-demand tests, tuned_shared's (z, cover) per window and the GA
    variant selection."""
    missing = [f for f in _SUMMARY_FILES.values()
               if not (RESULTS / f).exists()]
    if missing:
        raise HTTPException(
            503, f"Results are not generated yet (missing {missing}). Run "
                 f"`python -m src.experiments --stage analyse`.")
    t = {k: pd.read_csv(RESULTS / f) for k, f in _SUMMARY_FILES.items()}
    st = t["headline_stats"]
    st = st[st["test"].astype(str).str.startswith("actual_demand")]
    keep = ["test", "setting", "comparison", "n_pairs", "total_cost_a",
            "total_cost_b", "improvement_pct", "ci95_low_pct",
            "ci95_high_pct", "wilcoxon_p", "store_window_pairs",
            "store_windows_a_cheaper", "wilcoxon_p_store_windows",
            "window_totals_a_cheaper", "wilcoxon_p_window_totals"]
    sel = t["variant_selection"]
    final = sel.loc[sel["selected"].astype(bool), "variant"]
    return {
        "final_variant": str(final.iloc[0]) if len(final) else None,
        "weeks": [{"week": w, "start": d}
                  for d, w in sorted(_windows().items(), key=lambda kv: kv[1])],
        "actual_cost_by_window": _records(t["actual_cost_by_window"]),
        "genes_vs_cost": _records(t["genes_vs_cost"]),
        "joint_replenishment": _records(t["joint_replenishment"]),
        "headline_stats": _records(st[[c for c in keep if c in st.columns]]),
        "tuned_rule_params": _records(t["tuned_rule_params"]),
        "variant_selection": _records(sel),
        "source_files": sorted(_SUMMARY_FILES.values()),
    }

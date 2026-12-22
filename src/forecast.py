"""Stage 4 - demand forecasting (7-day-ahead) for the 30 selected series.

Horizon rule: orders are planned 7 days ahead, so every feature must be
known 7 days before the target day. The Stage 3 features lag_1 and
rolling_* (built on shift(1)) are therefore NOT used; they are replaced by
lag_7/14/28 and rolling_*_h7 (built on shift(7)).

Models: seasonal naive (sales on the same weekday last week) and one global
Random Forest tuned with rolling-origin CV inside the train split only.
"""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

from src import preprocessing as pp

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "models" / "rf_forecaster.joblib"
FIG_DIR = ROOT / "results" / "forecast_figures"
SERIES = ["item_id", "store_id"]

# Every model column with the smallest number of days between the newest
# sales value it depends on and the target day. None = no dependence on
# sales (calendar, event, SNAP, planned price, identifiers).
FEATURE_MIN_LAG: dict[str, int | None] = {
    "dow": None, "month": None, "year": None, "week_of_year": None,
    "is_weekend": None, "has_event": None, "event_type_code": None,
    "snap": None, "sell_price": None, "price_change": None,
    "item_code": None, "store_code": None,
    "lag_7": 7, "lag_14": 14, "lag_28": 28,
    "rolling_mean_7_h7": 7, "rolling_mean_28_h7": 7, "rolling_std_7_h7": 7,
}
MODEL_COLUMNS = list(FEATURE_MIN_LAG)
SALES_FEATURES = ["lag_7", "lag_14", "lag_28", "rolling_mean_7_h7",
                  "rolling_mean_28_h7", "rolling_std_7_h7"]


# ----------------------------------------------------------------- data
def load_config(path: str | Path = ROOT / "config.yaml") -> dict[str, Any]:
    """Read config.yaml and check the forecast section exists."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "forecast" not in cfg:
        raise KeyError("config.yaml has no 'forecast' section")
    return cfg


def load_features(path: str | Path = PROC_DIR / "features.parquet"
                  ) -> pd.DataFrame:
    """Load the Stage 3 table (has the 'split' column)."""
    return pd.read_parquet(path)


def check_feature_registry(horizon: int) -> None:
    """Raise if any model column depends on sales newer than t - horizon."""
    bad = {k: v for k, v in FEATURE_MIN_LAG.items()
           if v is not None and v < horizon}
    if bad:
        raise ValueError(f"Features violate the {horizon}-day horizon: {bad}")


def make_features(df: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
    """Recompute all sales-based features from `sales` with horizon safety.

    lag_7/14/28 and rolling_*_h7 are rebuilt from the sales column (the
    Stage 3 columns of the same names are overwritten with identical
    values). Rows without enough history (first 34 days of each series)
    are dropped. Calendar/price columns are taken as they are.
    """
    d = pp.add_horizon_features(df, horizon)
    g = d.groupby(["item_id", "store_id"], sort=False, observed=True)["sales"]
    for k in (7, 14, 28):
        d[f"lag_{k}"] = g.shift(k)
    d = d.dropna(subset=SALES_FEATURES).reset_index(drop=True)
    return d


def to_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric model matrix (MODEL_COLUMNS) with ordinal id/event codes."""
    x = pd.DataFrame(index=df.index)
    x["item_code"] = df["item_id"].cat.codes.astype("int16")
    x["store_code"] = df["store_id"].cat.codes.astype("int16")
    x["event_type_code"] = df["event_type"].cat.codes.astype("int16")
    for col in MODEL_COLUMNS:
        if col not in x.columns:
            x[col] = df[col].astype("float64")
    return x[MODEL_COLUMNS]


# -------------------------------------------------------------- metrics
def mae(y: np.ndarray, f: np.ndarray) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(y - f)))


def rmse(y: np.ndarray, f: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((y - f) ** 2)))


def wape(y: np.ndarray, f: np.ndarray) -> float:
    """Weighted absolute percentage error = sum|y-f| / sum(y)."""
    return float(np.abs(y - f).sum() / y.sum())


def metric_table(pred: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """MAE/RMSE/WAPE of the RF and seasonal naive, overall or per group."""
    groups = [("all", pred)] if by is None else list(pred.groupby(by))
    rows = []
    for name, g in groups:
        y = g["actual"].to_numpy(float)
        for model, col in [("RF", "forecast_rf"), ("Seasonal naive",
                                                    "forecast_naive")]:
            f = g[col].to_numpy(float)
            rows.append({"group": str(name), "model": model, "n": len(g),
                         "MAE": mae(y, f), "RMSE": rmse(y, f),
                         "WAPE": wape(y, f)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- models
def seasonal_naive(df: pd.DataFrame) -> np.ndarray:
    """Forecast = sales on the same weekday last week (= lag_7)."""
    return df["lag_7"].to_numpy(float)


def make_rf(params: dict[str, Any], cfg: dict[str, Any]
            ) -> RandomForestRegressor:
    """Random Forest with seed and n_jobs from config."""
    return RandomForestRegressor(random_state=cfg["seed"],
                                 n_jobs=cfg["forecast"]["n_jobs"], **params)


def predict_clipped(model: RandomForestRegressor,
                    df: pd.DataFrame) -> np.ndarray:
    """RF prediction clipped at >= 0 (sales cannot be negative)."""
    return np.clip(model.predict(to_matrix(df)), 0.0, None)


def rolling_origin_folds(train: pd.DataFrame, n_folds: int, fold_days: int
                         ) -> list[tuple[pd.Series, pd.Series]]:
    """Expanding-window folds ending at the last train day.

    Fold i validates on the 28 days after its training data; the last fold
    validates on the final `fold_days` days of the train split.
    """
    last = train["date"].max()
    folds = []
    for i in range(n_folds):
        v_start = last - pd.Timedelta(days=(n_folds - i) * fold_days - 1)
        v_end = v_start + pd.Timedelta(days=fold_days - 1)
        tr = train["date"] < v_start
        va = (train["date"] >= v_start) & (train["date"] <= v_end)
        if tr.sum() == 0 or va.sum() == 0:
            raise ValueError("Not enough train data for the CV folds")
        folds.append((tr, va))
    return folds


def tune_rf(train: pd.DataFrame, cfg: dict[str, Any]
            ) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Grid search with rolling-origin CV using TRAIN rows only.

    Returns (best_params, cv_results, audit) where audit records which
    splits and dates were touched (used by the 'test never used' check).
    """
    if set(train["split"].astype(str)) != {"train"}:
        raise ValueError("tune_rf must receive train rows only")
    fc = cfg["forecast"]
    grid = fc["rf_grid"]
    folds = rolling_origin_folds(train, fc["cv_folds"], fc["cv_fold_days"])
    x_all, y_all = to_matrix(train), train["sales"].to_numpy(float)
    rows = []
    for n_est in grid["n_estimators"]:
        for depth in grid["max_depth"]:
            for leaf in grid["min_samples_leaf"]:
                params = {"n_estimators": n_est, "max_depth": depth,
                          "min_samples_leaf": leaf}
                fold_w, fold_m = [], []
                for tr, va in folds:
                    model = make_rf(params, cfg).fit(x_all[tr], y_all[tr])
                    f = np.clip(model.predict(x_all[va]), 0, None)
                    fold_w.append(wape(y_all[va], f))
                    fold_m.append(mae(y_all[va], f))
                rows.append({**params, "cv_wape": float(np.mean(fold_w)),
                             "cv_mae": float(np.mean(fold_m)),
                             **{f"wape_fold{i + 1}": w
                                for i, w in enumerate(fold_w)}})
    cv = pd.DataFrame(rows).sort_values("cv_wape").reset_index(drop=True)
    best = {k: (None if pd.isna(cv.loc[0, k]) else cv.loc[0, k])
            for k in ["n_estimators", "max_depth", "min_samples_leaf"]}
    best = {k: (int(v) if v is not None else None) for k, v in best.items()}
    audit = {"splits": sorted(set(train["split"].astype(str))),
             "max_date": train["date"].max(),
             "n_rows": len(train), "n_configs": len(cv),
             "n_folds": len(folds)}
    return best, cv, audit


def build_predictions(df: pd.DataFrame, rf: np.ndarray) -> pd.DataFrame:
    """Tidy prediction frame: actual, RF and seasonal-naive forecasts."""
    return pd.DataFrame({
        "item_id": df["item_id"].astype(str).to_numpy(),
        "store_id": df["store_id"].astype(str).to_numpy(),
        "date": df["date"].to_numpy(),
        "dow": df["dow"].to_numpy(),
        "demand_type": df["demand_type"].astype(str).to_numpy(),
        "actual": df["sales"].to_numpy(float),
        "forecast_rf": rf,
        "forecast_naive": seasonal_naive(df),
    })


def importance_tables(model: RandomForestRegressor, val: pd.DataFrame,
                      cfg: dict[str, Any]) -> pd.DataFrame:
    """Impurity importance and permutation importance (on VAL) per feature."""
    x, y = to_matrix(val), val["sales"].to_numpy(float)
    perm = permutation_importance(model, x, y, n_repeats=5,
                                  random_state=cfg["seed"],
                                  scoring="neg_mean_absolute_error",
                                  n_jobs=cfg["forecast"]["n_jobs"])
    return pd.DataFrame({
        "feature": MODEL_COLUMNS,
        "impurity_importance": model.feature_importances_,
        "permutation_mae_increase": perm.importances_mean,
    }).sort_values("impurity_importance", ascending=False
                   ).reset_index(drop=True)


# ----------------------------------------------------------------- saves
def save_outputs(val_pred: pd.DataFrame, test_pred: pd.DataFrame,
                 payload: dict[str, Any]) -> dict[str, Path]:
    """Write residuals, test forecasts and the final model to disk."""
    res = val_pred[["item_id", "store_id", "date", "dow", "demand_type"]
                   ].copy()
    res["forecast"] = val_pred["forecast_rf"]
    res["actual"] = val_pred["actual"]
    res["residual"] = res["actual"] - res["forecast"]
    paths = {"val_residuals": PROC_DIR / "val_residuals.parquet",
             "test_forecasts": PROC_DIR / "test_forecasts.parquet",
             "model": MODEL_PATH}
    res.to_parquet(paths["val_residuals"], index=False)
    out = test_pred[["item_id", "store_id", "date", "dow", "demand_type",
                     "actual", "forecast_naive"]].copy()
    out.insert(5, "forecast", test_pred["forecast_rf"])
    out.to_parquet(paths["test_forecasts"], index=False)
    paths["model"].parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, paths["model"])
    return paths


# ------------------------------------------------------------ validation
class Checker:
    """Collects named checks, prints PASS/FAIL, raises at the end."""

    def __init__(self) -> None:
        self.results: list[tuple[str, bool]] = []

    def check(self, name: str, cond: bool, detail: str = "") -> None:
        """Record and print one check."""
        self.results.append((name, bool(cond)))
        print(f"{'PASS' if cond else 'FAIL'}  {name}"
              + (f"  [{detail}]" if detail else ""))

    def summary(self) -> bool:
        """Print the pass count; return True if everything passed."""
        n_ok = sum(ok for _, ok in self.results)
        print(f"\n{n_ok}/{len(self.results)} checks passed")
        return n_ok == len(self.results)


def leakage_test(model: RandomForestRegressor, raw: pd.DataFrame,
                 feat: pd.DataFrame, rows: pd.DataFrame, horizon: int,
                 ck: Checker) -> None:
    """Perturb sales at t-1..t-6 (and t): the forecast for t must not move.

    A control perturbation of sales at t-7 must change the features, proving
    the test is able to detect leakage.
    """
    for n, (_, row) in enumerate(rows.iterrows(), 1):
        t, item, store = row["date"], str(row["item_id"]), str(row["store_id"])
        base_x = to_matrix(feat[(feat["date"] == t)
                                & (feat["item_id"].astype(str) == item)
                                & (feat["store_id"].astype(str) == store)])
        base_pred = float(model.predict(base_x)[0])

        def rerun(days: list[int]) -> tuple[pd.DataFrame, float]:
            d2 = raw.copy()
            m = ((d2["item_id"].astype(str) == item)
                 & (d2["store_id"].astype(str) == store)
                 & d2["date"].isin([t - pd.Timedelta(days=k) for k in days]))
            d2.loc[m, "sales"] = d2.loc[m, "sales"] + 1000
            f2 = make_features(d2, horizon)
            r2 = f2[(f2["date"] == t) & (f2["item_id"].astype(str) == item)
                    & (f2["store_id"].astype(str) == store)]
            x2 = to_matrix(r2)
            return x2, float(model.predict(x2)[0])

        x_new, p_new = rerun(list(range(0, horizon)))   # t, t-1 .. t-6
        same = bool(np.allclose(x_new.to_numpy(), base_x.to_numpy()))
        ck.check(f"leakage row {n} ({item} {store} {t.date()}): changing "
                 f"sales at t..t-{horizon - 1} leaves features and forecast "
                 "unchanged", same and np.isclose(p_new, base_pred),
                 f"forecast {base_pred:.3f} -> {p_new:.3f}")
        x_ctl, _ = rerun([horizon])
        ck.check(f"leakage row {n}: control - changing sales at t-{horizon} "
                 "DOES change the features",
                 not np.allclose(x_ctl.to_numpy(), base_x.to_numpy()))

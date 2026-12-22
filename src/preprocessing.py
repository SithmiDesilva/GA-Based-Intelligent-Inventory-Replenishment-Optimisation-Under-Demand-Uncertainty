"""Reusable helpers for M5 data understanding, EDA and preprocessing.

Used by the notebooks in notebooks/ (data understanding, EDA, preprocessing).
Section 1 holds loaders and EDA helpers; section 2 holds the Stage 3
preprocessing functions.

Memory rule: the full sales table is kept WIDE (30k series x 1,941 days,
int16, about 120 MB). Nothing here melts the full dataset.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "results" / "eda_figures"
EDA_SUMMARY = ROOT / "results" / "eda_summary.csv"
CONFIG_PATH = ROOT / "config.yaml"
CANDIDATES_PATH = PROC_DIR / "eda_candidate_demand_types.csv"

SEED = 42
SALES_ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

# Syntetos-Boylan thresholds for demand classification.
ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49


def _require(path):
    """Raise a clear error if a raw file is missing."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Missing raw file: {path}. Place the M5 CSVs in data/raw/.")
    return Path(path)


def day_columns(sales):
    """Return the d_1..d_N column names of a wide sales table, in order."""
    cols = [c for c in sales.columns if c.startswith("d_")]
    return sorted(cols, key=lambda c: int(c[2:]))


def load_sales(raw_dir=RAW_DIR):
    """Load the wide sales table with memory-efficient dtypes.

    ID columns become category and every day column int16. If the file
    held NaN or non-integer sales, the int16 cast would raise an error.
    """
    path = _require(Path(raw_dir) / "sales_train_evaluation.csv")
    header = pd.read_csv(path, nrows=0).columns
    dtypes = {c: "int16" for c in header if c.startswith("d_")}
    dtypes.update({c: "category" for c in SALES_ID_COLS if c in header})
    return pd.read_csv(path, dtype=dtypes)


def load_calendar(raw_dir=RAW_DIR):
    """Load calendar.csv; `date` is parsed, text columns kept as category."""
    path = _require(Path(raw_dir) / "calendar.csv")
    cal = pd.read_csv(path, parse_dates=["date"])
    for col in ["weekday", "event_name_1", "event_type_1",
                "event_name_2", "event_type_2"]:
        if col in cal.columns:
            cal[col] = cal[col].astype("category")
    return cal


def load_prices(raw_dir=RAW_DIR):
    """Load sell_prices.csv with compact dtypes (float32 price)."""
    path = _require(Path(raw_dir) / "sell_prices.csv")
    return pd.read_csv(path, dtype={
        "store_id": "category", "item_id": "category",
        "wm_yr_wk": "int16", "sell_price": "float32"})


def savefig(fig, name, fig_dir=FIG_DIR):
    """Save a matplotlib figure into results/eda_figures/ and return path."""
    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    path = Path(fig_dir) / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    return path


def classify_demand(values):
    """Classify demand patterns (Syntetos-Boylan) for a 2-D sales array.

    values: array of shape (n_series, n_days).
    Returns a DataFrame (one row per series) with mean, std, cv (all days),
    zero_share, adi (average inter-demand interval), cv2 (squared CV of the
    non-zero demand sizes) and demand_type:
      smooth       ADI < 1.32 and CV2 < 0.49
      erratic      ADI < 1.32 and CV2 >= 0.49
      intermittent ADI >= 1.32 and CV2 < 0.49
      lumpy        ADI >= 1.32 and CV2 >= 0.49
    """
    v = np.asarray(values, dtype=np.float64)
    n_days = v.shape[1]
    nonzero = v > 0
    n_nz = nonzero.sum(axis=1)

    mean = v.mean(axis=1)
    std = v.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(mean > 0, std / mean, np.nan)
        adi = np.where(n_nz > 0, n_days / n_nz, np.inf)
        sizes_mean = np.where(n_nz > 0, (v * nonzero).sum(axis=1) / n_nz,
                              np.nan)
        sq_dev = ((v - sizes_mean[:, None]) ** 2) * nonzero
        sizes_std = np.sqrt(np.where(n_nz > 0, sq_dev.sum(axis=1) / n_nz,
                                     np.nan))
        cv2 = (sizes_std / sizes_mean) ** 2

    demand_type = np.where(
        adi < ADI_CUTOFF,
        np.where(cv2 < CV2_CUTOFF, "smooth", "erratic"),
        np.where(cv2 < CV2_CUTOFF, "intermittent", "lumpy"))
    return pd.DataFrame({
        "mean": mean, "std": std, "cv": cv,
        "zero_share": 1.0 - n_nz / n_days,
        "adi": adi, "cv2": cv2, "demand_type": demand_type})


def acf(x, nlags=60):
    """Sample autocorrelation of a 1-D series for lags 0..nlags."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    denom = float(np.dot(x, x))
    return np.array([np.dot(x[:len(x) - k], x[k:]) / denom
                     for k in range(nlags + 1)])


# ======================================================================
# Section 2 - Stage 3 preprocessing
# Order: config -> select subset -> melt -> calendar -> merge -> prices
#        -> window -> features -> missing values -> split -> encode
#        -> validate -> save
# ======================================================================

SERIES_KEYS = ["item_id", "store_id"]
KEEP_ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
CAL_COLS = ["d", "date", "wm_yr_wk", "weekday", "month", "year",
            "event_name_1", "event_type_1", "event_name_2", "event_type_2",
            "snap_CA", "snap_TX", "snap_WI"]
SPLITS = ["train", "val", "test"]


class PreprocessLog:
    """Collects rows-in / rows-out for every step, with the reason."""

    def __init__(self):
        self.rows = []

    def add(self, step, rows_in, rows_out, reason):
        """Record one step and print a one-line summary."""
        self.rows.append({"step": step, "rows_in": int(rows_in),
                          "rows_out": int(rows_out),
                          "rows_removed": int(rows_in) - int(rows_out),
                          "reason": reason})
        print(f"[{step}] in={int(rows_in):,} out={int(rows_out):,} "
              f"removed={int(rows_in) - int(rows_out):,} | {reason}")

    def to_frame(self):
        """Return the log as a DataFrame."""
        return pd.DataFrame(self.rows)


# ---------- 1. config -------------------------------------------------
def load_config(path=CONFIG_PATH):
    """Read config.yaml and check that the sections Stage 3 needs exist."""
    path = _require(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for section in ["seed", "data", "selection", "split", "features"]:
        if section not in cfg:
            raise KeyError(f"config.yaml is missing the '{section}' section")
    if cfg["features"]["warmup_days"] != max(cfg["features"]["lags"]):
        raise ValueError("features.warmup_days must equal max(features.lags)")
    return cfg


def validate_raw(sales, calendar, prices):
    """Check structure and keys of the raw tables; raise on any problem."""
    for col in KEEP_ID_COLS:
        if col not in sales.columns:
            raise ValueError(f"sales is missing column '{col}'")
    for col in CAL_COLS:
        if col not in calendar.columns:
            raise ValueError(f"calendar is missing column '{col}'")
    for col in ["store_id", "item_id", "wm_yr_wk", "sell_price"]:
        if col not in prices.columns:
            raise ValueError(f"prices is missing column '{col}'")
    days = day_columns(sales)
    if sales.duplicated(["item_id", "store_id"]).any():
        raise ValueError("sales has duplicate (item_id, store_id) rows")
    if prices.duplicated(["store_id", "item_id", "wm_yr_wk"]).any():
        raise ValueError("prices has duplicate (store, item, week) keys")
    if not set(days) <= set(calendar["d"]):
        raise ValueError("some sales day columns are not in calendar.d")
    if (sales[days].to_numpy() < 0).any():
        raise ValueError("sales contains negative values")
    return len(days)


# ---------- 2. subset selection --------------------------------------
def select_series(candidates, sel):
    """Choose the 10 items (x 3 stores = 30 series) from the EDA candidates.

    Rules (all thresholds from config 'selection'):
    * FOODS, the configured stores, item present in every store.
    * Main group: smooth or erratic in EVERY store, min store mean >=
      min_mean_sales, max zero share < max_zero_share.
        1. take the top-volume pool item of each department (coverage);
        2. add top-volume items that are erratic in >=1 store until
           min_erratic_items is met;
        3. fill the remaining main slots by min store mean (volume rank).
    * Intermittent group (n_intermittent items): intermittent in EVERY
      store with min store mean >= intermittent_min_mean; highest
      volume first, preferring departments not yet used.
    Returns (series_table, item_table, criteria_dict).
    """
    stores = sel["stores"]
    c = candidates[candidates["store_id"].isin(stores)
                   & candidates["item_id"].str.startswith(sel["category"])]
    n_present = c.groupby("item_id")["store_id"].nunique()
    c = c[c["item_id"].isin(n_present[n_present == len(stores)].index)]

    def wide(col):
        return c.pivot(index="item_id", columns="store_id",
                       values=col)[stores]

    types, mean, zero = wide("demand_type"), wide("mean"), wide("zero_share")
    dept = c.drop_duplicates("item_id").set_index("item_id")["dept_id"]
    items = pd.DataFrame({
        "dept_id": dept,
        "min_mean": mean.min(axis=1),
        "max_zero": zero.max(axis=1),
        "n_erratic_stores": (types == "erratic").sum(axis=1),
        "all_smooth_erratic": types.isin(["smooth", "erratic"]).all(axis=1),
        "all_intermittent": (types == "intermittent").all(axis=1),
    })

    main_pool = items[items["all_smooth_erratic"]
                      & (items["min_mean"] >= sel["min_mean_sales"])
                      & (items["max_zero"] < sel["max_zero_share"])]
    main_pool = main_pool.sort_values("min_mean", ascending=False)
    inter_pool = items[items["all_intermittent"]
                       & (items["min_mean"] >= sel["intermittent_min_mean"])]
    inter_pool = inter_pool.sort_values("min_mean", ascending=False)

    n_inter = sel["n_intermittent"]
    n_main = sel["n_items"] - n_inter
    if len(main_pool) < n_main or len(inter_pool) < n_inter:
        raise ValueError(f"Pools too small: main={len(main_pool)} "
                         f"(need {n_main}), intermittent={len(inter_pool)} "
                         f"(need {n_inter}). Relax the thresholds.")

    chosen, reason = [], {}
    for _, grp in main_pool.groupby("dept_id", sort=True):   # step 1
        if len(chosen) < n_main:
            item = grp.index[0]
            chosen.append(item)
            reason[item] = "department coverage (top volume in dept)"
    while (main_pool.loc[chosen, "n_erratic_stores"] > 0).sum() \
            < sel["min_erratic_items"] and len(chosen) < n_main:   # step 2
        rest = main_pool[~main_pool.index.isin(chosen)
                         & (main_pool["n_erratic_stores"] > 0)]
        if rest.empty:
            break
        chosen.append(rest.index[0])
        reason[rest.index[0]] = "erratic coverage (top volume)"
    for item in main_pool.index:                                  # step 3
        if len(chosen) >= n_main:
            break
        if item not in chosen:
            chosen.append(item)
            reason[item] = "volume rank"

    used_depts = set()
    inter_chosen = []
    for item, row in inter_pool.iterrows():          # distinct depts first
        if len(inter_chosen) < n_inter and row["dept_id"] not in used_depts:
            inter_chosen.append(item)
            used_depts.add(row["dept_id"])
    for item in inter_pool.index:
        if len(inter_chosen) < n_inter and item not in inter_chosen:
            inter_chosen.append(item)
    for item in inter_chosen:
        reason[item] = "intermittent slot (top volume, distinct dept)"

    order = chosen + inter_chosen
    series = c[c["item_id"].isin(order)].copy()
    series["role"] = np.where(series["item_id"].isin(inter_chosen),
                              "intermittent", "main")
    series["selection_reason"] = series["item_id"].map(reason)
    series["item_order"] = series["item_id"].map({k: i for i, k in
                                                  enumerate(order)})
    series = (series.sort_values(["item_order", "store_id"])
              .drop(columns="item_order").reset_index(drop=True))
    criteria = {
        "rules": "FOODS; stores=%s; item present in all stores; main group "
                 "smooth/erratic in every store, min mean >= %s, zero share "
                 "< %s; %d intermittent items with min mean >= %s"
                 % (stores, sel["min_mean_sales"], sel["max_zero_share"],
                    n_inter, sel["intermittent_min_mean"]),
        "candidate_items_in_all_stores": int(len(items)),
        "main_pool_size": int(len(main_pool)),
        "intermittent_pool_size": int(len(inter_pool)),
    }
    return series, items.loc[order], criteria


def subset_sales(sales, series):
    """Keep only the selected item-store rows of the WIDE sales table.

    Returns a wide DataFrame (ID columns converted to str) with exactly
    len(series) rows. Done BEFORE melting so memory stays small.
    """
    pairs = set(zip(series["item_id"], series["store_id"]))
    mask = [(i, s) in pairs for i, s in zip(sales["item_id"].astype(str),
                                           sales["store_id"].astype(str))]
    wide = sales[mask].copy()
    for col in KEEP_ID_COLS:
        wide[col] = wide[col].astype(str)
    if len(wide) != len(series):
        raise ValueError(f"Expected {len(series)} series in sales, "
                         f"found {len(wide)}")
    return wide.reset_index(drop=True)


# ---------- 3. melt ----------------------------------------------------
def melt_subset(wide):
    """Wide -> long: one row per item, store and day (subset only)."""
    days = day_columns(wide)
    long = wide.melt(id_vars=KEEP_ID_COLS, value_vars=days,
                     var_name="d", value_name="sales")
    long["sales"] = long["sales"].astype("int16")
    return long


# ---------- 4. calendar ------------------------------------------------
def prepare_calendar(calendar, n_sales_days):
    """Validate the calendar and keep the needed columns.

    Checks: d and date unique, dates strictly daily, d_k matches row order.
    Returns (calendar_subset, number_of_days_without_sales).
    """
    cal = calendar[CAL_COLS].copy()
    if cal["d"].duplicated().any() or cal["date"].duplicated().any():
        raise ValueError("calendar has duplicate d or date keys")
    if not (cal["date"].diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("calendar dates are not strictly daily")
    expected = ["d_" + str(i + 1) for i in range(len(cal))]
    if cal["d"].tolist() != expected:
        raise ValueError("calendar.d does not follow d_1, d_2, ... order")
    for col in ["weekday", "event_name_1", "event_type_1",
                "event_name_2", "event_type_2"]:
        cal[col] = cal[col].astype(object)
    return cal, len(cal) - n_sales_days


# ---------- 5. merge calendar -----------------------------------------
def merge_calendar(long, cal):
    """Left-join calendar on d (many_to_one). Returns (df, n_unmatched)."""
    df = long.merge(cal, on="d", how="left", validate="many_to_one")
    return df, int(df["date"].isna().sum())


# ---------- 6. merge prices -------------------------------------------
def merge_prices(df, prices):
    """Left-join weekly prices on store, item, week (many_to_one).

    Prices are first filtered to the selected series. Returns
    (df, n_unmatched) where unmatched = rows with no price record.
    """
    pairs = pd.MultiIndex.from_frame(df[["store_id", "item_id"]]
                                     .drop_duplicates())
    pr = prices.assign(store_id=prices["store_id"].astype(str),
                       item_id=prices["item_id"].astype(str))
    keep = pd.MultiIndex.from_frame(pr[["store_id", "item_id"]]).isin(pairs)
    pr = pr[keep].astype({"wm_yr_wk": "int64"})
    out = df.merge(pr, on=["store_id", "item_id", "wm_yr_wk"], how="left",
                   validate="many_to_one")
    return out, int(out["sell_price"].isna().sum())


def handle_prices(df):
    """Confirm missing prices are pre-launch, drop them, ffill later gaps.

    * pre-launch = row dated before the series' first price record.
      Proof required: units sold on those rows must all be zero.
    * post-launch gaps (NaN after the first price) are forward-filled
      within the series only. Never 0, never a global mean, no back-fill.
    Returns (df, stats).
    """
    df = df.sort_values(SERIES_KEYS + ["date"]).reset_index(drop=True)
    first = (df[df["sell_price"].notna()].groupby(SERIES_KEYS)["date"]
             .min().rename("first_price_date"))
    df = df.merge(first, on=SERIES_KEYS, how="left")
    if df["first_price_date"].isna().any():
        raise ValueError("a selected series has no price at all")
    pre = df["date"] < df["first_price_date"]
    stats = {"prelaunch_rows": int(pre.sum()),
             "prelaunch_units_sold": int(df.loc[pre, "sales"].sum()),
             "prelaunch_all_price_missing": bool(
                 df.loc[pre, "sell_price"].isna().all())}
    if stats["prelaunch_units_sold"] != 0:
        raise ValueError("units were sold before the first price: the "
                         "'missing price = not yet on sale' rule is invalid")
    df = df[~pre].drop(columns="first_price_date")
    stats["postlaunch_gap_rows"] = int(df["sell_price"].isna().sum())
    df["sell_price"] = df.groupby(SERIES_KEYS)["sell_price"].ffill()
    if df["sell_price"].isna().any():
        raise ValueError("price gaps remain after forward fill")
    return df.reset_index(drop=True), stats


def restrict_window(df, history_days):
    """Keep the last `history_days` calendar days of every series."""
    last = df["date"].max()
    start = last - pd.Timedelta(days=history_days - 1)
    return df[df["date"] >= start].reset_index(drop=True)


# ---------- 7. features -------------------------------------------------
def add_features(df, lags=(1, 7, 14, 28)):
    """Build calendar, price and demand features, per series.

    Demand features use sales.shift(1) so day t never sees sales of day t.
    Returns the frame sorted by series and date (warm-up rows still
    present, with NaN lag/rolling values).
    """
    df = df.sort_values(SERIES_KEYS + ["date"]).reset_index(drop=True)
    g = df.groupby(SERIES_KEYS, sort=False)

    # calendar (known in advance)
    df["dow"] = df["date"].dt.day_of_week.astype("int8")
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype("int16")
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")
    df["has_event"] = (df["event_name_1"].notna()
                       | df["event_name_2"].notna()).astype("int8")
    df["event_type"] = df["event_type_1"].fillna("none")
    df["snap"] = np.select(
        [df["state_id"] == "CA", df["state_id"] == "TX",
         df["state_id"] == "WI"],
        [df["snap_CA"], df["snap_TX"], df["snap_WI"]], default=0
    ).astype("int8")

    # price (set in advance by the retailer)
    df["price_change"] = g["sell_price"].pct_change()

    # demand history, no current-day leakage
    for k in lags:
        df[f"lag_{k}"] = g["sales"].shift(k)
    past = g["sales"].shift(1)
    past_g = past.groupby([df["item_id"], df["store_id"]], sort=False)
    df["rolling_mean_7"] = past_g.transform(lambda s: s.rolling(7).mean())
    df["rolling_mean_28"] = past_g.transform(lambda s: s.rolling(28).mean())
    df["rolling_std_7"] = past_g.transform(lambda s: s.rolling(7).std())
    return df


FEATURE_COLS = [
    "dow", "month", "year", "week_of_year", "is_weekend", "has_event",
    "event_type", "snap", "sell_price", "price_change",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28", "rolling_std_7",
    "item_id", "store_id"]


# ---------- 8. missing values -------------------------------------------
def missing_report(df, lags=(1, 7, 14, 28)):
    """Count NaNs by source (call BEFORE dropping warm-up rows)."""
    lag_cols = [f"lag_{k}" for k in lags]
    roll_cols = ["rolling_mean_7", "rolling_mean_28", "rolling_std_7"]
    rows = [("original: sales", int(df["sales"].isna().sum())),
            ("original: date/d/wm_yr_wk", int(df[["date", "d", "wm_yr_wk"]]
                                               .isna().sum().sum())),
            ("price gaps: sell_price", int(df["sell_price"].isna().sum()))]
    rows += [(f"lag NaN: {c}", int(df[c].isna().sum())) for c in lag_cols]
    rows += [(f"rolling NaN: {c}", int(df[c].isna().sum()))
             for c in roll_cols]
    rows.append(("price_change NaN (first row of each series)",
                 int(df["price_change"].isna().sum())))
    return pd.DataFrame(rows, columns=["source", "n_missing"])


def confirm_warmup_only(df, warmup):
    """Check that NaN rows are exactly the first `warmup` rows per series.

    Returns (n_nan_rows, n_warmup_rows, confirmed).
    """
    pos = df.groupby(SERIES_KEYS, sort=False).cumcount()
    num_cols = [c for c in FEATURE_COLS
                if c not in ("item_id", "store_id", "event_type")]
    has_nan = df[num_cols].isna().any(axis=1)
    is_warm = pos < warmup
    return int(has_nan.sum()), int(is_warm.sum()), bool((has_nan == is_warm)
                                                        .all())


def drop_warmup(df, warmup):
    """Drop the first `warmup` rows of every series."""
    pos = df.groupby(SERIES_KEYS, sort=False).cumcount()
    return df[pos >= warmup].reset_index(drop=True)


# ---------- 9. split + encoding -----------------------------------------
def time_split(df, val_days, test_days):
    """Chronological split: test = last test_days, val = val_days before."""
    last = df["date"].max()
    test_start = last - pd.Timedelta(days=test_days - 1)
    val_start = test_start - pd.Timedelta(days=val_days)
    df = df.copy()
    df["split"] = np.where(df["date"] >= test_start, "test",
                           np.where(df["date"] >= val_start, "val", "train"))
    return df


def encode_train_only(df, event_types):
    """Category dtypes; item/store categories are learned from TRAIN only.

    Raises if validation/test contain an item or store unseen in train.
    event_type uses the fixed calendar vocabulary (known in advance, not
    derived from sales).
    """
    train = df[df["split"] == "train"]
    for col in ["item_id", "store_id"]:
        cats = sorted(train[col].unique())
        unseen = set(df[col].unique()) - set(cats)
        if unseen:
            raise ValueError(f"{col} values unseen in train: {unseen}")
        df[col] = pd.Categorical(df[col], categories=cats)
    df["event_type"] = pd.Categorical(df["event_type"],
                                      categories=sorted(event_types))
    df["split"] = pd.Categorical(df["split"], categories=SPLITS,
                                 ordered=True)
    return df


def split_summary(df):
    """Rows, series count and date range per split."""
    out = (df.groupby("split", observed=True)
           .agg(rows=("sales", "size"),
                n_series=("series_id", "nunique"),
                start_date=("date", "min"), end_date=("date", "max"))
           .reset_index())
    out["n_days"] = (out["end_date"] - out["start_date"]).dt.days + 1
    return out


# ---------- 10. validation ----------------------------------------------
class Checker:
    """Runs named checks, prints PASS/FAIL, raises at the end if any fail."""

    def __init__(self):
        self.results = []

    def check(self, name, condition, detail=""):
        """Record and print one check."""
        ok = bool(condition)
        self.results.append((name, ok))
        print(f"{'PASS' if ok else 'FAIL'}  {name}"
              + (f"  [{detail}]" if detail else ""))
        return ok

    def finish(self):
        """Raise AssertionError listing failed checks, if any."""
        failed = [n for n, ok in self.results if not ok]
        print(f"\n{len(self.results) - len(failed)}/{len(self.results)} "
              "checks passed")
        assert not failed, f"Validation failed: {failed}"


def run_validation(df, base, cfg, n_series):
    """Assert-based validation of the final dataset (prints PASS/FAIL).

    df   : final features table (sorted, with 'split').
    base : the pre-feature long table (window only, warm-up rows included),
           used to recompute lags/rolling by hand.
    """
    ck = Checker()
    feat = [c for c in FEATURE_COLS]
    ck.check("no NaNs in feature columns / sales / date",
             not df[feat + ["sales", "date", "split"]].isna().any().any())
    ck.check("no duplicate (item_id, store_id, date)",
             not df.duplicated(["item_id", "store_id", "date"]).any())
    ck.check("sales are non-negative integers",
             df["sales"].dtype.kind in "iu" and df["sales"].min() >= 0,
             f"dtype={df['sales'].dtype}, min={df['sales'].min()}")

    grp = df.groupby(["item_id", "store_id"], observed=True)
    steps = grp["date"].diff().dropna()
    ck.check("dates sorted and continuous (1 day steps) per series",
             bool((steps == pd.Timedelta(days=1)).all()))
    ck.check(f"exactly {n_series} series in every split",
             all(df[df["split"] == s].groupby(["item_id", "store_id"],
                                              observed=True).ngroups
                 == n_series for s in SPLITS))
    ranges = {s: (df.loc[df["split"] == s, "date"].min(),
                  df.loc[df["split"] == s, "date"].max()) for s in SPLITS}
    ck.check("splits do not overlap and are in order train<val<test",
             ranges["train"][1] < ranges["val"][0]
             and ranges["val"][1] < ranges["test"][0])
    ck.check("val and test are exactly the configured length",
             (ranges["val"][1] - ranges["val"][0]).days + 1
             == cfg["split"]["val_days"]
             and (ranges["test"][1] - ranges["test"][0]).days + 1
             == cfg["split"]["test_days"])

    # ---- leakage: recompute by hand on 3 random rows -------------------
    rng = np.random.default_rng(cfg["seed"])
    picks = rng.choice(len(df), size=3, replace=False)
    base_s = base.sort_values(SERIES_KEYS + ["date"])
    for n, pos in enumerate(picks, 1):
        row = df.iloc[pos]
        s = (base_s[(base_s["item_id"] == str(row["item_id"]))
                    & (base_s["store_id"] == str(row["store_id"]))]
             .set_index("date")["sales"])
        t = row["date"]
        day = pd.Timedelta(days=1)
        lag7 = s.loc[t - 7 * day]
        win7 = s.loc[t - 7 * day: t - day]
        win28 = s.loc[t - 28 * day: t - day]
        ck.check(f"leakage row {n}: lag_7 recomputed by hand",
                 np.isclose(row["lag_7"], lag7),
                 f"{row['item_id']} {row['store_id']} {t.date()}")
        ck.check(f"leakage row {n}: rolling_mean_7 = mean of t-7..t-1",
                 len(win7) == 7 and np.isclose(row["rolling_mean_7"],
                                               win7.mean()))
        ck.check(f"leakage row {n}: rolling_mean_28 = mean of t-28..t-1",
                 len(win28) == 28 and np.isclose(row["rolling_mean_28"],
                                                 win28.mean()))
        # perturb today's sales: features of today must not change
        pert = base.copy()
        m = ((pert["item_id"] == str(row["item_id"]))
             & (pert["store_id"] == str(row["store_id"]))
             & (pert["date"] == t))
        pert.loc[m, "sales"] = pert.loc[m, "sales"] + 1000
        f2 = add_features(pert, cfg["features"]["lags"])
        r2 = f2[(f2["item_id"] == str(row["item_id"]))
                & (f2["store_id"] == str(row["store_id"]))
                & (f2["date"] == t)].iloc[0]
        same = all(np.isclose(r2[c], row[c]) for c in
                   ["rolling_mean_7", "rolling_mean_28", "rolling_std_7",
                    "lag_1", "lag_7", "lag_14", "lag_28"])
        ck.check(f"leakage row {n}: changing today's sales (+1000) leaves "
                 "all its features unchanged", same and r2["sales"]
                 == row["sales"] + 1000)
    ck.finish()


# ---------- 11. outputs --------------------------------------------------
def write_selection_to_config(items, path=CONFIG_PATH):
    """Write the final item list between the BEGIN/END markers in config.yaml.

    Only that block changes, so every comment in the file is preserved.
    """
    text = Path(path).read_text(encoding="utf-8")
    block = "  # BEGIN selected_items\n  items: [" + ", ".join(items) + \
            "]\n  # END selected_items"
    new, n = re.subn(r"  # BEGIN selected_items.*?# END selected_items",
                     lambda m: block, text, flags=re.S)
    if n != 1:
        raise ValueError("selected_items markers not found in config.yaml")
    Path(path).write_text(new, encoding="utf-8")


def write_report(path, facts):
    """Write results/preprocessing_report.md from computed facts only.

    `facts` holds numbers/tables computed in the notebook; the
    limitations section is fixed text with no statistics.
    """
    lines = ["# Preprocessing report (Stage 3)", "",
             "All numbers below were produced by "
             "`notebooks/03_data_preprocessing.ipynb`.", ""]
    for title, body in facts["sections"]:
        lines += [f"## {title}", "", body.strip(), ""]
    lines += ["## Limitations and assumptions", "",
              "- M5 contains **no** on-hand stock, capacity, ordering/holding/"
              "shortage costs or lead times. Any such values used later are "
              "simulation assumptions, not Walmart data. The cost and GA "
              "numbers currently in `config.yaml` are unvalidated "
              "placeholders.",
              "- Sales are observed sales, i.e. demand censored by stock-outs "
              "that M5 does not record. True demand may be higher.",
              "- Only 30 item-store series (10 FOODS items x CA_1, TX_1, "
              "WI_1) are used; results do not automatically generalise to "
              "other stores or categories.",
              "- The history window is the last 730 days; demand types were "
              "classified on that same window, so a series' type may differ "
              "in other periods.",
              "- Item selection used the candidate statistics from the full "
              "730-day window, which includes the validation and test weeks. "
              "This influences WHICH items are chosen, not the model "
              "inputs; it is a mild selection leak.",
              "- Item/store categories are fitted on train only; "
              "`event_type` uses the fixed calendar vocabulary.",
              "- The validation period (28 days) is reserved for forecast "
              "residuals; tuning on it and also using it for residual-based "
              "scenarios must be handled carefully in the next stage.", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


# ---------- 12. horizon-safe features (Stage 4) -------------------------
def add_horizon_features(df, horizon=7):
    """Add rolling features that end `horizon` days before the target day.

    The Stage 3 rolling features (rolling_mean_7 etc.) are computed on
    sales.shift(1): their window ends the day BEFORE the target day. That is
    right for a next-day forecast but wrong for orders placed `horizon`
    days ahead, because at order time the last `horizon - 1` days of sales
    are not yet known. These columns use sales.shift(horizon) instead, so
    the window for day t covers t-horizon-w+1 .. t-horizon only:

        rolling_mean_7_h7   mean of sales over days t-13 .. t-7
        rolling_mean_28_h7  mean of sales over days t-34 .. t-7
        rolling_std_7_h7    std  of sales over days t-13 .. t-7

    The existing Stage 3 columns are left untouched. The frame must hold
    complete, contiguous daily series (validated in Stage 3). Returns the
    frame sorted by series and date with the 3 new columns (NaN while the
    history is too short).
    """
    keys = [df["item_id"].astype(str), df["store_id"].astype(str)]
    df = df.assign(_i=keys[0], _s=keys[1]).sort_values(["_i", "_s", "date"])
    df = df.reset_index(drop=True)
    past = df.groupby(["_i", "_s"], sort=False)["sales"].shift(horizon)
    past_g = past.groupby([df["_i"], df["_s"]], sort=False)
    suffix = f"h{horizon}"
    df[f"rolling_mean_7_{suffix}"] = past_g.transform(
        lambda s: s.rolling(7).mean())
    df[f"rolling_mean_28_{suffix}"] = past_g.transform(
        lambda s: s.rolling(28).mean())
    df[f"rolling_std_7_{suffix}"] = past_g.transform(
        lambda s: s.rolling(7).std())
    return df.drop(columns=["_i", "_s"])


# ---------- 13. unavailable periods = censored demand (Stage 5 follow-up) --
def _consecutive_runs(dates: pd.Series) -> list[tuple[pd.Timestamp,
                                                      pd.Timestamp, int]]:
    """(start, end, n_days) of each run of consecutive daily dates."""
    d = pd.Series(pd.to_datetime(dates)).sort_values().reset_index(drop=True)
    if d.empty:
        return []
    run_id = (d.diff() != pd.Timedelta(days=1)).cumsum()
    return [(g.iloc[0], g.iloc[-1], len(g)) for _, g in d.groupby(run_id)]


def flag_unavailable_periods(df, min_run=28):
    """Add a boolean `available` column marking item-unavailable periods.

    For each ITEM the daily sales of all its stores are summed. A run of
    at least `min_run` consecutive days with a pooled total of 0 is an
    unavailable period (item not sold anywhere); every store row of the
    item on those days gets available = False.

    Zeros inside such a run are CENSORED demand (stock-out or delisting):
    the true demand is unobserved, it is not "demand = 0". Rows are
    flagged, never dropped, and no existing column or split is changed.
    """
    out = df.copy()
    item = out["item_id"].astype(str)
    pooled = (pd.DataFrame({"item_id": item, "date": out["date"],
                            "sales": out["sales"]})
              .groupby(["item_id", "date"])["sales"].sum().reset_index())
    bad = set()
    for item_id, g in pooled.groupby("item_id"):
        g = g.sort_values("date")
        zero_days = g.loc[g["sales"] == 0, "date"]
        for start, end, n in _consecutive_runs(zero_days):
            if n >= min_run:
                span = pd.date_range(start, end, freq="D")
                bad.update((item_id, d) for d in span)
    keys = list(zip(item, out["date"]))
    out["available"] = [k not in bad for k in keys]
    return out


def availability_log(df):
    """Table of unavailable runs: item_id, start_date, end_date, n_days.

    Built from the `available` column of flag_unavailable_periods().
    """
    rows = []
    flagged = df[~df["available"]].copy()
    flagged["item_id"] = flagged["item_id"].astype(str)
    for item_id, g in flagged.groupby("item_id"):
        for start, end, n in _consecutive_runs(g["date"].drop_duplicates()):
            rows.append({"item_id": item_id, "start_date": start.date(),
                         "end_date": end.date(), "n_days": n})
    cols = ["item_id", "start_date", "end_date", "n_days"]
    return pd.DataFrame(rows, columns=cols).sort_values(
        ["item_id", "start_date"]).reset_index(drop=True)


def adjusted_demand_types(df):
    """Re-classify every series on AVAILABLE days only.

    Same Syntetos-Boylan rule as classify_demand(), but days flagged
    unavailable are excluded, so a month of stock-out is not counted as
    zero demand. Returns one row per (item_id, store_id) with
    demand_type_adjusted and the available-day statistics.
    """
    rows = []
    tmp = df.assign(item_id=df["item_id"].astype(str),
                    store_id=df["store_id"].astype(str))
    for (item_id, store_id), g in tmp.groupby(SERIES_KEYS, sort=True):
        sales = g.loc[g["available"], "sales"].to_numpy(float)
        res = classify_demand(sales[None, :]).iloc[0]
        rows.append({"item_id": item_id, "store_id": store_id,
                     "n_available_days": int(len(sales)),
                     "n_unavailable_days": int((~g["available"]).sum()),
                     "mean_adj": float(res["mean"]),
                     "zero_share_adj": float(res["zero_share"]),
                     "adi_adj": float(res["adi"]),
                     "cv2_adj": float(res["cv2"]),
                     "demand_type_adjusted": res["demand_type"]})
    return pd.DataFrame(rows)

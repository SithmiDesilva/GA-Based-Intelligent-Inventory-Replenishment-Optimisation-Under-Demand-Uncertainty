"""Inventory simulation module: cost layer + 7-day vectorised simulator.

M5 has no costs, capacities or lead times. Every number here is a documented
ASSUMPTION in config.yaml (section `costs`), derived from each item's
sell_price. The GA and the baseline policy must obtain costs ONLY through
`get_costs` / `build_cost_table`, so both are evaluated on identical costs.

Store limits (capacity, daily budget) are computed from the TRAIN split only.

Simulator model (one 7-day window, S scenarios, N=30 series, daily orders):
  lead time 0; each day: (1) the order arrives as a fresh batch (age 0),
  (2) demand is served FIFO (oldest first), unmet demand is lost (no
  backorders), (3) every batch ages 1 day and units reaching shelf_life
  expire (spoilage), (4) holding cost on units left at end of day.
  Budget / capacity violations are REPORTED, never repaired here.

Run `python src/inventory_sim.py` to build data/processed/cost_table.csv and
store_limits.csv and print the PASS/FAIL checks (cost layer + simulator).
"""

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.yaml"
FEATURES_PATH = ROOT / "data" / "processed" / "features.parquet"
COST_TABLE_PATH = ROOT / "data" / "processed" / "cost_table.csv"
STORE_LIMITS_PATH = ROOT / "data" / "processed" / "store_limits.csv"
SCENARIO_ROOT = ROOT / "data" / "processed" / "scenarios"


def scenario_dir(split: str | None = None) -> Path:
    """Folder of window_k.npz for a residual split (config scenarios.
    residual_split: 'shared' = old, 'disjoint' = independent eval set)."""
    if split is None:
        with open(ROOT / "config.yaml", encoding="utf-8") as f:
            split = yaml.safe_load(f)["scenarios"].get("residual_split",
                                                       "shared")
    return SCENARIO_ROOT / split

POSITIVE_NUMERIC_KEYS = [
    "unit_cost_ratio", "goodwill_ratio", "holding_rate_per_day", "order_fixed_cost",
    "case_pack", "storage_capacity_days", "daily_budget_ratio",
]
ALLOWED_MODES = {"stockout_cost": "margin", "spoilage_cost": "unit_cost"}
PRICE_BASES = ("window", "last_known")
FIXED_MODES = ("per_line", "per_store_delivery")


@dataclass(frozen=True)
class CostParams:
    """Cost parameters of one item-store series on one date.

    price             selling price p per unit
    unit_cost         purchase cost c per unit (= unit_cost_ratio * p)
    holding_per_day   holding cost per unit per day (= rate * c)
    stockout_per_unit per unit short: lost margin + goodwill loss
                      (= (p - c) + goodwill_ratio * p; goodwill is an ASSUMPTION)
    spoilage_per_unit loss per expired unit (= c)
    shelf_life        days before stock expires
    order_fixed_cost  fixed cost of an order (qty > 0)
    case_pack         orders are multiples of this many units
    """

    price: float
    unit_cost: float
    holding_per_day: float
    stockout_per_unit: float
    spoilage_per_unit: float
    shelf_life: int
    order_fixed_cost: float
    case_pack: int


def load_cost_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load the `costs` section of config.yaml and validate it.

    A relative path is resolved against the project root. Raises KeyError
    for a missing key and ValueError for a non-positive or unsupported
    value. Returns the costs dictionary.
    """
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as f:
        full = yaml.safe_load(f)
    if "costs" not in full:
        raise KeyError("config.yaml has no 'costs' section")
    cfg = full["costs"]

    required = POSITIVE_NUMERIC_KEYS + list(ALLOWED_MODES) + ["shelf_life_days"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise KeyError(f"costs section is missing keys: {missing}")

    for key in POSITIVE_NUMERIC_KEYS:
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or value <= 0:
            raise ValueError(f"costs.{key} must be a positive number, "
                             f"got {value!r}")
    if cfg["unit_cost_ratio"] >= 1:
        raise ValueError("costs.unit_cost_ratio must be < 1, otherwise the "
                         "margin (p - c) is not positive")
    if int(cfg["case_pack"]) != cfg["case_pack"]:
        raise ValueError("costs.case_pack must be a whole number")
    for key, allowed in ALLOWED_MODES.items():
        if cfg[key] != allowed:
            raise ValueError(f"costs.{key} must be '{allowed}' "
                             f"(only supported option), got {cfg[key]!r}")
    cfg.setdefault("fixed_cost_mode", "per_line")
    cfg.setdefault("store_delivery_cost", 6.0)
    if cfg["fixed_cost_mode"] not in FIXED_MODES:
        raise ValueError(f"costs.fixed_cost_mode must be one of {FIXED_MODES}"
                         f", got {cfg['fixed_cost_mode']!r}")
    if cfg["store_delivery_cost"] <= 0:
        raise ValueError("costs.store_delivery_cost must be positive")
    cfg.setdefault("price_basis", "last_known")
    if cfg["price_basis"] not in PRICE_BASES:
        raise ValueError(f"costs.price_basis must be one of {PRICE_BASES}, "
                         f"got {cfg['price_basis']!r}")
    shelf = cfg["shelf_life_days"]
    if not isinstance(shelf, dict) or not shelf:
        raise ValueError("costs.shelf_life_days must be a non-empty mapping")
    for dept, days in shelf.items():
        if isinstance(days, bool) or not isinstance(days, int) or days <= 0:
            raise ValueError(f"shelf_life_days[{dept}] must be a positive "
                             f"integer, got {days!r}")
    return cfg


def load_sim_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """`sim` section of config.yaml (chain_windows, terminal_value,
    lead_time_days) with the old behaviour as default."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        sc = (yaml.safe_load(f) or {}).get("sim") or {}
    out = {"chain_windows": bool(sc.get("chain_windows", False)),
           "terminal_value": bool(sc.get("terminal_value", False)),
           "lead_time_days": int(sc.get("lead_time_days", 0))}
    if out["lead_time_days"] < 0:
        raise ValueError("sim.lead_time_days must be >= 0")
    return out


def _department(item_id: str) -> str:
    """Department prefix of an item id, e.g. 'FOODS_3_586' -> 'FOODS_3'."""
    return item_id.rsplit("_", 1)[0]


def _series(features_df: pd.DataFrame, item_id: str,
            store_id: str) -> pd.DataFrame:
    """Rows of one item-store series, or a clear error if not selected."""
    items = set(features_df["item_id"].astype(str).unique())
    stores = set(features_df["store_id"].astype(str).unique())
    if item_id not in items:
        raise ValueError(f"Item '{item_id}' is not one of the selected "
                         f"series' items: {sorted(items)}")
    if store_id not in stores:
        raise ValueError(f"Store '{store_id}' is not one of the selected "
                         f"stores: {sorted(stores)}")
    mask = ((features_df["item_id"].astype(str) == item_id)
            & (features_df["store_id"].astype(str) == store_id))
    sub = features_df[mask]
    if sub.empty:
        raise ValueError(f"({item_id}, {store_id}) is not one of the "
                         "selected item-store series")
    return sub.sort_values("date")


def get_costs(item_id: str, store_id: str, date: str | pd.Timestamp,
              features_df: pd.DataFrame, cfg: dict[str, Any]) -> CostParams:
    """Cost parameters for one item-store series on one date.

    price = sell_price on that date. For a date after the last date in the
    data (the future planning horizon) the last known price of the series
    is used. A date before the series starts raises ValueError.
    Costs are derived from the price using the ratios in `cfg` (the
    validated output of load_cost_config).
    """
    sub = _series(features_df, item_id, store_id)
    day = pd.Timestamp(date)
    first, last = sub["date"].min(), sub["date"].max()
    if day < first:
        raise ValueError(f"Date {day.date()} is before the series starts "
                         f"({first.date()})")
    if day > last:
        price = float(sub.loc[sub["date"] == last, "sell_price"].iloc[0])
    else:
        row = sub.loc[sub["date"] == day, "sell_price"]
        if row.empty:
            raise ValueError(f"No row for {item_id}/{store_id} on "
                             f"{day.date()}")
        price = float(row.iloc[0])

    dept = _department(item_id)
    if dept not in cfg["shelf_life_days"]:
        raise ValueError(f"No shelf life configured for department '{dept}'")
    unit_cost = cfg["unit_cost_ratio"] * price
    return CostParams(
        price=price,
        unit_cost=unit_cost,
        holding_per_day=cfg["holding_rate_per_day"] * unit_cost,
        stockout_per_unit=(price - unit_cost)      # lost margin
        + cfg["goodwill_ratio"] * price,           # + goodwill (assumption)
        spoilage_per_unit=unit_cost,               # expired stock is written off
        shelf_life=int(cfg["shelf_life_days"][dept]),
        order_fixed_cost=float(cfg["order_fixed_cost"]),
        case_pack=int(cfg["case_pack"]),
    )


def build_cost_table(features_df: pd.DataFrame, cfg: dict[str, Any],
                     date: str | pd.Timestamp) -> pd.DataFrame:
    """One row per (item, store) with all cost fields on `date`.

    Uses get_costs for every selected series, so the table can never
    disagree with what the GA and baseline receive.
    """
    pairs = (features_df[["item_id", "store_id"]].astype(str)
             .drop_duplicates().sort_values(["item_id", "store_id"]))
    rows = []
    for item_id, store_id in pairs.itertuples(index=False):
        params = get_costs(item_id, store_id, date, features_df, cfg)
        rows.append({"item_id": item_id, "store_id": store_id,
                     "dept_id": _department(item_id),
                     "date": pd.Timestamp(date).date().isoformat(),
                     **asdict(params)})
    return pd.DataFrame(rows)


def save_cost_table(table: pd.DataFrame,
                    path: str | Path = COST_TABLE_PATH) -> Path:
    """Write the cost table to CSV and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return path


@dataclass(frozen=True)
class StoreLimits:
    """Daily limits of one store (computed from the train split only).

    Orders are placed daily over the 7-day horizon (one decision per
    item-store-day).

    mean_daily_demand        mean units sold per day by the store, all items
    mean_daily_purchase_cost mean daily sum(sales * unit_cost) of the store
    capacity_units           max units ON HAND in the store after each day's
                             delivery (limits inventory held)
    daily_budget             max PURCHASE cost of one day's orders in the
                             store (limits daily spend)
    """

    store_id: str
    mean_daily_demand: float
    mean_daily_purchase_cost: float
    capacity_units: int
    daily_budget: float


def compute_store_limits(features_df: pd.DataFrame,
                         cfg: dict[str, Any]) -> pd.DataFrame:
    """Storage capacity and daily budget per store, from TRAIN rows only.

    mean_daily_demand        mean over days of the store's total sales
                             across all its items
    mean_daily_purchase_cost mean over days of sum(sales * unit_cost), with
                             unit_cost = unit_cost_ratio * sell_price (row)
    capacity_units           round(storage_capacity_days * mean_daily_demand);
                             the maximum units ON HAND after each day's
                             delivery (limits inventory held)
    daily_budget             round(daily_budget_ratio * mean_daily_purchase_cost, 2);
                             the maximum PURCHASE cost per day (limits spend)
    Validation and test rows are ignored, so the limits cannot leak the
    future.
    """
    train = features_df[features_df["split"].astype(str) == "train"]
    if train.empty:
        raise ValueError("No rows with split == 'train' in features_df")
    sales = train["sales"].astype(float)
    unit_cost = cfg["unit_cost_ratio"] * train["sell_price"].astype(float)
    rows = pd.DataFrame({"store_id": train["store_id"].astype(str),
                         "date": train["date"], "sales": sales,
                         "purchase_cost": sales * unit_cost})
    daily = rows.groupby(["store_id", "date"])[["sales", "purchase_cost"]].sum()
    per_store = daily.groupby("store_id").mean()
    out = pd.DataFrame({
        "store_id": per_store.index,
        "mean_daily_demand": per_store["sales"].to_numpy(),
        "mean_daily_purchase_cost": per_store["purchase_cost"].to_numpy(),
    })
    out["capacity_units"] = np.round(
        cfg["storage_capacity_days"] * out["mean_daily_demand"]).astype(int)
    out["daily_budget"] = np.round(
        cfg["daily_budget_ratio"] * out["mean_daily_purchase_cost"], 2)
    return out.reset_index(drop=True)


def get_store_limits(store_id: str, limits_df: pd.DataFrame) -> StoreLimits:
    """Limits of one store; raises ValueError for an unknown store."""
    row = limits_df[limits_df["store_id"].astype(str) == store_id]
    if row.empty:
        raise ValueError(f"Unknown store '{store_id}'. Stores with limits: "
                         f"{sorted(limits_df['store_id'].astype(str))}")
    r = row.iloc[0]
    return StoreLimits(store_id=store_id,
                       mean_daily_demand=float(r["mean_daily_demand"]),
                       mean_daily_purchase_cost=float(
                           r["mean_daily_purchase_cost"]),
                       capacity_units=int(r["capacity_units"]),
                       daily_budget=float(r["daily_budget"]))


def save_store_limits(limits: pd.DataFrame,
                      path: str | Path = STORE_LIMITS_PATH) -> Path:
    """Write the store limits to CSV and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    limits.to_csv(path, index=False)
    return path


def run_limit_checks(features_df: pd.DataFrame, cfg: dict[str, Any],
                     limits_path: str | Path = STORE_LIMITS_PATH,
                     cost_path: str | Path = COST_TABLE_PATH) -> bool:
    """Print PASS/FAIL for store limits, fixed cost and binding constraints."""
    results = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        results.append(bool(cond))
        print(f"{'PASS' if cond else 'FAIL'}  {name}"
              + (f"  [{detail}]" if detail else ""))

    limits = pd.read_csv(limits_path)
    cost = pd.read_csv(cost_path)
    num = ["mean_daily_demand", "mean_daily_purchase_cost",
           "capacity_units", "daily_budget"]
    check("store_limits.csv has 3 rows", len(limits) == 3,
          f"rows={len(limits)}")
    check("store_limits.csv: no NaNs", not limits.isna().any().any())
    check("store_limits.csv: all values > 0",
          bool((limits[num] > 0).all().all()))

    # Train-only: wreck val/test sales AND prices, limits must not move.
    base = compute_store_limits(features_df, cfg)
    pert = features_df.copy()
    later = pert["split"].astype(str) != "train"
    pert.loc[later, "sales"] = pert.loc[later, "sales"] * 10 + 7
    pert.loc[later, "sell_price"] = pert.loc[later, "sell_price"] * 5
    again = compute_store_limits(pert, cfg)
    check("limits use train only (val/test sales x10+7 and price x5 change "
          "nothing)", base.equals(again),
          f"{int(later.sum())} val/test rows altered")
    check("limits.csv matches a fresh computation",
          np.allclose(limits[num].to_numpy(float),
                      base[num].to_numpy(float), atol=1e-3))

    check("order_fixed_cost == 1.0 in cost_table.csv (spec value)",
          bool((cost["order_fixed_cost"] == 1.0).all())
          and cfg["order_fixed_cost"] == 1.0)

    # ---- binding / realism checks (parameters come from the task spec) ----
    hold_days, over_days, demand_drop = 3, 4, 0.40
    train = features_df[features_df["split"].astype(str) == "train"]
    train = train.assign(item_id=train["item_id"].astype(str),
                         store_id=train["store_id"].astype(str))
    item_mean = (train.groupby(["item_id", "store_id"])["sales"].mean()
                 .rename("mean_demand").reset_index())
    plan = cost.merge(item_mean, on=["item_id", "store_id"])

    # (1) naive daily order of 2 x mean demand per item (whole cases)
    plan["qty"] = (np.ceil(2 * plan["mean_demand"] / plan["case_pack"])
                   * plan["case_pack"]).astype(int)
    plan["spend"] = plan["qty"] * plan["unit_cost"]
    spend = plan.groupby("store_id")["spend"].sum()
    print("\nNaive daily plan: 2 x mean daily demand per item "
          "(rounded up to case packs) vs daily budget")
    violated = False
    for store_id, value in spend.items():
        lim = get_store_limits(store_id, limits)
        over = value > lim.daily_budget
        violated |= bool(over)
        print(f"  {store_id}: cost {value:.2f} vs budget "
              f"{lim.daily_budget:.2f} -> {'VIOLATES' if over else 'ok'}")
    check("naive 2x-mean-demand daily order violates the budget in >= 1 "
          "store", violated)

    # (2) holding N days of stock vs capacity (whole units)
    print(f"\nHolding {hold_days} vs {over_days} days of mean demand "
          "(whole units) vs capacity")
    fits3 = fits4 = True
    for store_id in limits["store_id"]:
        lim = get_store_limits(store_id, limits)
        u_hold = int(round(hold_days * lim.mean_daily_demand))
        u_over = int(round(over_days * lim.mean_daily_demand))
        fits3 &= u_hold <= lim.capacity_units
        fits4 &= u_over > lim.capacity_units
        print(f"  {store_id}: {hold_days} days = {u_hold} units "
              f"({'fits' if u_hold <= lim.capacity_units else 'EXCEEDS'}), "
              f"{over_days} days = {u_over} units "
              f"({'exceeds' if u_over > lim.capacity_units else 'FITS'}) "
              f"capacity {lim.capacity_units}")
    check(f"{hold_days} days of stock fits capacity in every store", fits3)
    check(f"{over_days} days of stock exceeds capacity in every store",
          fits4)

    # (3) spoilage is possible for FOODS_3 (shelf life 5) when demand drops
    f3 = plan[plan["dept_id"] == "FOODS_3"].copy()
    f3["stock"] = (np.ceil(hold_days * f3["mean_demand"] / f3["case_pack"])
                   * f3["case_pack"])
    f3["sold_in_life"] = f3["shelf_life"] * (1 - demand_drop) \
        * f3["mean_demand"]
    f3["expire_whole_cases"] = (f3["stock"] - f3["sold_in_life"]).clip(lower=0)
    f3["expire_exact"] = (hold_days * f3["mean_demand"]
                          - f3["sold_in_life"]).clip(lower=0)
    breakeven = 1 - hold_days / f3["shelf_life"]
    print(f"\nSpoilage calc, FOODS_3 ({len(f3)} series): stock = "
          f"{hold_days} days of mean demand, demand {demand_drop:.0%} below "
          "mean, units unsold after shelf_life days = stock - "
          "shelf_life x (1-drop) x mean")
    print(f"  break-even demand drop = 1 - {hold_days}/shelf_life = "
          f"{breakeven.iloc[0]:.0%}: exactly {demand_drop:.0%} gives "
          f"{f3['expire_exact'].max():.1f} expiring units without case "
          "rounding")
    print(f"  with whole cases: expiring units per series "
          f"min {f3['expire_whole_cases'].min():.2f}, "
          f"median {f3['expire_whole_cases'].median():.2f}, "
          f"max {f3['expire_whole_cases'].max():.2f}; "
          f"{int((f3['expire_whole_cases'] > 0).sum())} of {len(f3)} > 0")
    check("spoilage is possible for every FOODS_3 series at a 40% demand "
          "drop (whole-case stock)",
          bool((f3["expire_whole_cases"] > 0).all()),
          f"{int((f3['expire_whole_cases'] > 0).sum())}/{len(f3)}; exact "
          "break-even drop is 40%")

    # (4) how often does TEST-period demand exceed the limits?
    test = features_df[features_df["split"].astype(str) == "test"]
    test = test.assign(store_id=test["store_id"].astype(str))
    test_cost = test["sales"].astype(float) * cfg["unit_cost_ratio"] \
        * test["sell_price"].astype(float)
    daily = (test.assign(cost=test_cost)
             .groupby(["store_id", "date"])[["sales", "cost"]].sum())
    print("\nTest-period days where store demand exceeds the limits:")
    worst = 0.0
    for store_id, grp in daily.groupby("store_id"):
        lim = get_store_limits(store_id, limits)
        share_cap = float((grp["sales"] > lim.capacity_units).mean())
        share_bud = float((grp["cost"] > lim.daily_budget).mean())
        worst = max(worst, share_cap)
        print(f"  {store_id}: units > capacity on {share_cap:.1%} of "
              f"{len(grp)} days (max {int(grp['sales'].max())} vs "
              f"{lim.capacity_units}); demand cost > budget on "
              f"{share_bud:.1%} (max {grp['cost'].max():.2f} vs "
              f"{lim.daily_budget:.2f})")
    check("test-day demand rarely exceeds capacity (~0%, tolerance 2%)",
          worst <= 0.02, f"worst store {worst:.1%}")

    one_case = 6 * cost["stockout_per_unit"]
    n_cover = int((cost["case_pack"] * cost["stockout_per_unit"]
                   >= cost["order_fixed_cost"]).sum())
    print(f"\nOne case: case_pack x margin ranges {one_case.min():.2f} to "
          f"{one_case.max():.2f} vs fixed cost "
          f"{cost['order_fixed_cost'].iloc[0]:.2f}")
    print(f"INFO  series with case_pack x stockout_per_unit >= "
          f"order_fixed_cost: {n_cover} of {len(cost)}")
    check("every series: one case's margin covers the fixed order cost",
          n_cover == len(cost), f"{n_cover}/{len(cost)}")

    print(f"\n{sum(results)}/{len(results)} limit checks passed")
    return all(results)


def run_cost_checks(features_df: pd.DataFrame, cfg: dict[str, Any],
                    path: str | Path = COST_TABLE_PATH) -> bool:
    """Print PASS/FAIL for the cost-layer checks; return True if all pass."""
    results = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        results.append(bool(cond))
        print(f"{'PASS' if cond else 'FAIL'}  {name}"
              + (f"  [{detail}]" if detail else ""))

    table = pd.read_csv(path)
    cost_cols = ["price", "unit_cost", "holding_per_day", "stockout_per_unit",
                 "spoilage_per_unit", "shelf_life", "order_fixed_cost",
                 "case_pack"]
    check("cost_table.csv has 30 rows", len(table) == 30, f"rows={len(table)}")
    check("no NaNs in cost_table.csv", not table.isna().any().any())
    check("all cost fields > 0", bool((table[cost_cols] > 0).all().all()))
    check("stockout_per_unit == (price - unit_cost) + goodwill_ratio * price",
          np.allclose(table["stockout_per_unit"],
                      table["price"] - table["unit_cost"]
                      + cfg["goodwill_ratio"] * table["price"]))
    check("spoilage_per_unit == unit_cost",
          np.allclose(table["spoilage_per_unit"], table["unit_cost"]))
    check("unit_cost == unit_cost_ratio * price",
          np.allclose(table["unit_cost"],
                      cfg["unit_cost_ratio"] * table["price"]))
    check("holding_per_day == rate * unit_cost",
          np.allclose(table["holding_per_day"],
                      cfg["holding_rate_per_day"] * table["unit_cost"]))

    # Future date -> last known price, for every series.
    future = features_df["date"].max() + pd.Timedelta(days=30)
    ok = True
    for item_id, store_id in table[["item_id", "store_id"]].itertuples(
            index=False):
        sub = _series(features_df, item_id, store_id)
        last_price = float(sub.sort_values("date")["sell_price"].iloc[-1])
        got = get_costs(item_id, store_id, future, features_df, cfg).price
        ok &= bool(np.isclose(got, last_price))
    check("future date returns the last known price (all 30 series)", ok,
          f"date={future.date()}")

    try:
        get_costs("FOODS_9_999", "CA_1", future, features_df, cfg)
        raised = False
    except ValueError as err:
        raised = True
        msg = str(err)[:60]
    check("unknown item raises an error", raised,
          msg if raised else "no error raised")
    try:
        get_costs("FOODS_3_586", "CA_9", future, features_df, cfg)
        raised = False
    except ValueError:
        raised = True
    check("unknown store raises an error", raised)

    print(f"\n{sum(results)}/{len(results)} checks passed")
    return all(results)


# =============================================================================
# Stage 6 - vectorised inventory simulator
# =============================================================================

COST_KEYS = ("fixed", "holding", "stockout", "spoilage")   # the OBJECTIVE


@dataclass(frozen=True)
class SimCosts:
    """Per-series cost arrays [N] (+ store index), built from cost_table.csv.

    Values come straight from the cost layer (`build_cost_table`); nothing is
    recomputed here. `store_idx[i]` indexes into SimLimits arrays.
    """

    unit_cost: np.ndarray
    holding: np.ndarray
    stockout: np.ndarray
    spoilage: np.ndarray
    fixed: np.ndarray
    case_pack: np.ndarray
    shelf_life: np.ndarray
    store_idx: np.ndarray
    # optional modelling flags (defaults = old behaviour), see config `sim`
    # and `costs.fixed_cost_mode`
    lead_time: int = 0
    terminal_value: bool = False
    mean_demand: np.ndarray | None = None       # [N] mean TRAIN daily demand
    fixed_mode: str = "per_line"
    store_fixed: np.ndarray | None = None       # [M] cost per store delivery


@dataclass(frozen=True)
class SimLimits:
    """Per-store limits [M]: capacity_units (on hand after delivery) and
    daily_budget (purchase cost per day), from store_limits.csv."""

    capacity_units: np.ndarray
    daily_budget: np.ndarray
    store_ids: tuple


def build_sim_inputs(series: list[tuple[str, str]], cost_table: pd.DataFrame,
                     limits_df: pd.DataFrame, cfg: dict[str, Any] | None = None,
                     sim_cfg: dict[str, Any] | None = None,
                     features: pd.DataFrame | None = None
                     ) -> tuple[SimCosts, SimLimits]:
    """Arrange cost table / store limits into arrays in `series` order.

    series: list of (item_id, store_id), e.g. scenarios.series_order(...).
    """
    ct = cost_table.set_index(["item_id", "store_id"])
    missing = [k for k in series if k not in ct.index]
    if missing:
        raise ValueError(f"Series missing from cost table: {missing[:3]}")
    rows = ct.loc[series]
    stores = tuple(sorted(limits_df["store_id"].astype(str)))
    lim = limits_df.set_index(limits_df["store_id"].astype(str)).loc[
        list(stores)]
    f = lambda c: rows[c].to_numpy(float)  # noqa: E731
    costs = SimCosts(
        unit_cost=f("unit_cost"), holding=f("holding_per_day"),
        stockout=f("stockout_per_unit"), spoilage=f("spoilage_per_unit"),
        fixed=f("order_fixed_cost"), case_pack=f("case_pack"),
        shelf_life=rows["shelf_life"].to_numpy(int),
        store_idx=np.array([stores.index(s) for _, s in series]))
    cfg, sim_cfg = cfg or {}, sim_cfg or {}
    mode = cfg.get("fixed_cost_mode", "per_line")
    md = None
    if sim_cfg.get("terminal_value") and features is not None:
        tr = features[features["split"].astype(str) == "train"]
        m = tr.groupby([tr["item_id"].astype(str),
                        tr["store_id"].astype(str)])["sales"].mean()
        md = m.loc[series].to_numpy(float)
    costs = replace(
        costs, lead_time=int(sim_cfg.get("lead_time_days", 0)),
        terminal_value=bool(sim_cfg.get("terminal_value", False)),
        mean_demand=md, fixed_mode=mode,
        store_fixed=(np.full(len(stores), float(cfg["store_delivery_cost"]))
                     if mode == "per_store_delivery" else None))
    limits = SimLimits(lim["capacity_units"].to_numpy(float),
                       lim["daily_budget"].to_numpy(float), stores)
    return costs, limits


def initial_stock(features_df: pd.DataFrame, series: list[tuple[str, str]],
                  days: float = 1.0) -> np.ndarray:
    """Opening stock [N] units = round(days x mean TRAIN daily demand).

    ASSUMPTION (documented): every window starts with `days` days of average
    demand on hand, all fresh (age 0). Train rows only, so no leakage.
    """
    tr = features_df[features_df["split"].astype(str) == "train"]
    m = tr.groupby([tr["item_id"].astype(str), tr["store_id"].astype(str)]
                   )["sales"].mean()
    return np.round(days * m.loc[series].to_numpy(float))


def day_step(stock: np.ndarray, units: np.ndarray, demand_t: np.ndarray,
             expire_mask: np.ndarray):
    """One day of the model, shared by `simulate` and the baseline policy.

    stock [S,N,L] units by age (index = age), units [N] or [S,N] arriving
    today, demand_t [S,N], expire_mask [N,L] (age index that expires today).
    Order of events: receive, FIFO sale, expiry + ageing, holding.
    Returns (new_stock, onhand_after_delivery, sold, spoiled, end_stock)
    where the last four are [S,N]. The input array is modified in place.
    """
    S, N, L = stock.shape
    stock[:, :, 0] += units                                     # 1 receive
    onhand = stock.sum(2)
    rev = stock[:, :, ::-1]                                     # oldest first
    before = np.cumsum(rev, 2) - rev
    take = np.clip(demand_t[:, :, None] - before, 0.0, rev)     # 2 FIFO
    stock = (rev - take)[:, :, ::-1]
    spoiled = (stock * expire_mask).sum(2)                      # 3 expire
    stock = np.where(expire_mask, 0.0, stock)
    stock = np.concatenate([np.zeros((S, N, 1)), stock[:, :, :-1]], 2)
    return stock, onhand, take.sum(2), spoiled, stock.sum(2)    # 4 hold base


def init_buckets(init_stock: np.ndarray, S: int, N: int, L: int
                 ) -> np.ndarray:
    """Opening stock [S, N, L] by age: `init_stock` is [N] (all fresh, the
    default) or already age-bucketed [N, L] / [S, N, L] (chained windows)."""
    init = np.asarray(init_stock, dtype=float)
    stock = np.zeros((S, N, L))
    if init.ndim == 1:
        stock[:, :, 0] = init
    elif init.ndim == 2:
        stock[:, :, :init.shape[1]] = init[None]
    else:
        stock[:, :, :init.shape[2]] = init
    return stock


def fixed_cost_per_series(plan: np.ndarray, costs: SimCosts) -> np.ndarray:
    """Fixed ordering cost attributed to each series, [S, N] (plan [S,N,T]
    or [N,T] in cases). per_line: order_fixed_cost per item-day with an
    order. per_store_delivery: store_fixed once per store-day with any
    order, split equally over the items ordered that store-day."""
    plan = np.asarray(plan)
    if plan.ndim == 2:
        plan = plan[None]
    ordered = plan > 0                                          # [S, N, T]
    if costs.fixed_mode == "per_line":
        return (ordered * costs.fixed[None, :, None]).sum(2)
    M = len(costs.store_fixed)
    onehot = np.zeros((plan.shape[1], M))
    onehot[np.arange(plan.shape[1]), costs.store_idx] = 1.0
    n_in_store = np.einsum("snt,nm->smt", ordered.astype(float), onehot)
    share = costs.store_fixed[None, :, None] / np.maximum(n_in_store, 1.0)
    per_item = np.einsum("smt,nm->snt", share, onehot)
    return (ordered * per_item).sum(2)


def terminal_charge(stock: np.ndarray, on_order: np.ndarray | None,
                    costs: SimCosts) -> np.ndarray:
    """Expected spoilage cost [S, N] of the stock left after the window.

    stock [S, N, L] (index = age after the last day) plus `on_order` [S, N]
    units still in the pipeline (they arrive fresh). FIFO sell-through at
    the series' mean daily demand d: a unit of age a can be sold on the next
    r_a = shelf_life - a days, so the units of age >= a beyond d * r_a are
    expected to expire. Charge = spoilage cost x expected expiring units.
    """
    S, N, L = stock.shape
    st = stock.copy()
    if on_order is not None:
        st[:, :, 0] += on_order
    age = np.arange(L)[None, :]
    r = np.clip(costs.shelf_life[:, None] - age, 0, None)        # [N, L]
    cum_old = np.cumsum(st[:, :, ::-1], axis=2)[:, :, ::-1]      # age >= a
    d = costs.mean_demand[None, :, None]
    exp_spoil = np.clip(cum_old - d * r[None], 0, st)
    return (exp_spoil * costs.spoilage[None, :, None]).sum(2)


def simulate(plan: np.ndarray, demand: np.ndarray, init_stock: np.ndarray,
             costs: SimCosts, limits: SimLimits,
             return_detail: bool = False) -> dict[str, Any]:
    """Simulate one 7-day window for S demand scenarios at once.

    plan        int [N, T]  cases ordered per series per day (units = x case_pack)
    demand      [S, N, T]   demand scenarios
    init_stock  [N]         opening units, all age 0
    Returns dict: mean_total_cost, cost_breakdown {fixed, holding,
    stockout, spoilage} (means over scenarios; the objective), purchase_spend
    (reported metric, NOT in the cost; it enters only the budget constraint),
    per_scenario_cost [S],
    fill_rate (total sold / total demand), lost_units, spoiled_units (means
    per scenario), budget_violation (total $ over budget, summed over
    stores/days; plan-only so identical in all scenarios),
    capacity_violation (mean over scenarios of total units over capacity,
    summed over stores/days), plus per-scenario capacity_violation_s [S].
    With return_detail=True also: sold/lost/spoiled/received [S,N,T],
    end_stock [S,N].
    """
    plan = np.asarray(plan)
    demand = np.asarray(demand, dtype=float)
    S, N, T = demand.shape
    if plan.shape != (N, T):
        raise ValueError(f"plan shape {plan.shape} != {(N, T)}")
    units = plan * costs.case_pack[:, None]                     # [N, T]
    lead = int(costs.lead_time)
    L = int(costs.shelf_life.max())
    age = np.arange(L)
    expire_mask = age[None, :] >= (costs.shelf_life[:, None] - 1)   # [N, L]
    M = len(limits.capacity_units)
    onehot = np.zeros((N, M))
    onehot[np.arange(N), costs.store_idx] = 1.0

    stock = init_buckets(init_stock, S, N, L)
    sold = np.zeros((S, N, T)); spoiled = np.zeros((S, N, T))
    hold = np.zeros((S, N, T)); onhand = np.zeros((S, N, T))
    # orders placed on day t arrive on day t + lead (nothing arrives before
    # day `lead`; orders placed in the last `lead` days arrive after the window)
    arrive = np.zeros((N, T))
    arrive[:, lead:] = units[:, :T - lead] if lead else units
    for t in range(T):
        stock, onhand[:, :, t], sold[:, :, t], spoiled[:, :, t], \
            hold[:, :, t] = day_step(stock, arrive[:, t], demand[:, :, t],
                                     expire_mask)
    lost = demand - sold
    on_order = (np.broadcast_to(units[:, T - lead:].sum(1), (S, N)).copy()
                if lead else None)

    purchase_spend = float((units * costs.unit_cost[:, None]).sum())
    fixed = fixed_cost_per_series(plan, costs).sum()
    br = {
        "fixed": np.full(S, fixed),
        "holding": (hold * costs.holding[None, :, None]).sum((1, 2)),
        "stockout": (lost * costs.stockout[None, :, None]).sum((1, 2)),
        "spoilage": (spoiled * costs.spoilage[None, :, None]).sum((1, 2)),
    }
    term = None
    if costs.terminal_value:
        term = terminal_charge(stock, on_order, costs)          # [S, N]
        br["spoilage"] = br["spoilage"] + term.sum(1)
    per_scn = sum(br.values())

    spend = onehot.T @ (units * costs.unit_cost[:, None])       # [M, T]
    budget_viol = np.clip(spend - limits.daily_budget[:, None], 0, None)
    stock_store = np.einsum("snt,nm->smt", onhand, onehot)      # [S, M, T]
    cap_viol_s = np.clip(stock_store - limits.capacity_units[None, :, None],
                         0, None).sum((1, 2))
    out = {
        "mean_total_cost": float(per_scn.mean()),
        "cost_breakdown": {k: float(v.mean()) for k, v in br.items()},
        "per_scenario_cost": per_scn,
        "purchase_spend": purchase_spend,   # reported only, not in the cost
        "fill_rate": float(sold.sum() / max(demand.sum(), 1e-12)),
        "lost_units": float(lost.sum((1, 2)).mean()),
        "spoiled_units": float(spoiled.sum((1, 2)).mean()),
        "budget_violation": float(budget_viol.sum()),
        "capacity_violation": float(cap_viol_s.mean()),
        "capacity_violation_s": cap_viol_s,
    }
    if return_detail:
        out.update(sold=sold, lost=lost, spoiled=spoiled,
                   received=np.broadcast_to(arrive, (S, N, T)),
                   end_stock=stock.sum(2), onhand=onhand, end_buckets=stock,
                   on_order=on_order)
    return out


def simulate_loop(plan: np.ndarray, demand: np.ndarray,
                  init_stock: np.ndarray, costs: SimCosts,
                  limits: SimLimits) -> dict[str, Any]:
    """Slow reference implementation (python lists of batches) used only to
    verify `simulate`. Returns per_scenario_cost, lost_units, spoiled_units."""
    S, N, T = demand.shape
    per, lost_t, spoil_t, cap = [], [], [], []
    for s in range(S):
        tot = lost_s = spoil_s = cap_s = 0.0
        for i in range(N):
            batches = [[init_stock[i], 0]] if init_stock[i] > 0 else []
            for t in range(T):
                q = plan[i, t] * costs.case_pack[i]
                if q > 0:
                    batches.append([float(q), 0])
                    tot += costs.fixed[i]
                d = demand[s, i, t]
                for b in sorted(batches, key=lambda b: -b[1]):    # oldest 1st
                    take = min(b[0], d); b[0] -= take; d -= take
                lost_s += d
                tot += d * costs.stockout[i]
                nb = []
                for b in batches:
                    b[1] += 1
                    if b[1] >= costs.shelf_life[i]:
                        spoil_s += b[0]; tot += b[0] * costs.spoilage[i]
                    elif b[0] > 0:
                        nb.append(b)
                batches = nb
                tot += sum(b[0] for b in batches) * costs.holding[i]
        per.append(tot); lost_t.append(lost_s); spoil_t.append(spoil_s)
    return {"per_scenario_cost": np.array(per),
            "lost_units": float(np.mean(lost_t)),
            "spoiled_units": float(np.mean(spoil_t))}


def forecast_plan(forecast: np.ndarray, costs: SimCosts) -> np.ndarray:
    """Reference plan: order the forecast each day, rounded UP to case packs."""
    return np.ceil(forecast / costs.case_pack[:, None]).astype(int)


def window_cost_table(features: pd.DataFrame, cfg: dict[str, Any],
                      window_dates) -> pd.DataFrame:
    """Cost table for a planning window under `cfg['price_basis']`:
    'window' = prices valid on the window's first day (its own sell-price
    week), 'last_known' = prices of the last data day (the old behaviour)."""
    if cfg.get("price_basis", "last_known") == "window":
        day = pd.Timestamp(str(window_dates[0]))
    else:
        day = features["date"].max()
    return build_cost_table(features, cfg, day)


def load_sim_setup(window: int = 1, features: pd.DataFrame | None = None,
                   cost_over: dict | None = None,
                   sim_over: dict | None = None):
    """Load everything the simulator needs for one planning window.

    Returns (costs, limits, init_stock, win) where win is the npz dict with
    scenarios_opt/_eval, forecast, actual and series. `cost_over` overrides
    keys of the config costs block (limits are then recomputed from the
    train split), `sim_over` keys of the config sim block.
    """
    z = np.load(scenario_dir() / f"window_{window}.npz", allow_pickle=True)
    win = {k: z[k] for k in z.files}
    series = [tuple(x.split("|")) for x in win["series"]]
    if features is None:
        features = pd.read_parquet(FEATURES_PATH)
    cfg = load_cost_config()
    cfg.update(cost_over or {})
    sim_cfg = {**load_sim_config(), **(sim_over or {})}
    cost_table = window_cost_table(features, cfg, win["dates"])
    limits_df = (compute_store_limits(features, cfg) if cost_over
                 else pd.read_csv(STORE_LIMITS_PATH))
    costs, limits = build_sim_inputs(series, cost_table, limits_df, cfg,
                                     sim_cfg, features)
    return costs, limits, initial_stock(features, series), win


def run_sim_checks() -> bool:
    """Print PASS/FAIL for the simulator checks; return True if all pass."""
    import time
    results = []

    def check(name, cond, detail=""):
        results.append(bool(cond))
        print(f"{'PASS' if cond else 'FAIL'}  {name}"
              + (f"  [{detail}]" if detail else ""))

    costs, limits, init, win = load_sim_setup(1)
    N, T = win["forecast"].shape
    series = [tuple(x.split("|")) for x in win["series"]]
    f3 = np.array([i.startswith("FOODS_3") for i, _ in series])
    ev = win["scenarios_eval"].astype(float)
    opt = win["scenarios_opt"].astype(float)
    zero = np.zeros((N, T), int)

    # 1 zero orders + zero init
    r = simulate(zero, opt, np.zeros(N), costs, limits, True)
    so_only = np.isclose(r["mean_total_cost"], r["cost_breakdown"]["stockout"])
    check("1 zero orders + zero stock: all demand lost, only stockout cost",
          so_only and np.isclose(r["lost_units"], opt.sum((1, 2)).mean())
          and r["fill_rate"] == 0, f"cost {r['mean_total_cost']:.2f}")

    # 2 huge order day 1 -> FOODS_3 expires on day 5
    plan = zero.copy(); plan[:, 0] = 1000
    r = simulate(plan, opt, np.zeros(N), costs, limits, True)
    sp = r["spoiled"][:, f3, :].mean((0, 1))
    check("2 huge day-1 order: FOODS_3 spoilage only on day 5 (shelf life 5)",
          bool(np.all(sp[:4] == 0) and sp[4] > 0),
          "spoiled/day " + str(np.round(sp, 1)))

    # 3 order = demand
    cases = np.ceil(np.maximum(init, 1) / costs.case_pack)  # >= init stock
    dem = np.broadcast_to((cases * costs.case_pack)[None, :, None],
                          (3, N, T)).copy()
    r = simulate(np.repeat(cases[:, None], T, 1).astype(int), dem, init,
                 costs, limits, True)
    check("3 order == demand (deterministic): no lost sales, no spoilage",
          r["lost_units"] == 0 and r["spoiled_units"] == 0
          and r["fill_rate"] == 1.0)

    # 4 conservation
    r = simulate(forecast_plan(win["forecast"], costs), ev[:200], init, costs,
                 limits, True)
    lhs = init[None, :] + r["received"].sum(2)
    rhs = r["sold"].sum(2) + r["spoiled"].sum(2) + r["end_stock"]
    check("4 units conserved (init + received = sold + spoiled + end), "
          "every series & scenario", np.allclose(lhs, rhs),
          f"max err {np.abs(lhs - rhs).max():.2e}")

    # tiny single-series set-up for 5 and 6
    one = SimCosts(*(np.array([v]) for v in (2.0, 0.1, 1.0, 2.0, 1.0)),
                   case_pack=np.array([6.0]), shelf_life=np.array([2]),
                   store_idx=np.array([0]))
    big = SimLimits(np.array([1e9]), np.array([1e9]), ("X",))
    d3 = np.array([[[4.0, 3.0, 2.0]]])
    p3 = np.array([[1, 1, 1]])
    r2 = simulate(p3[:, :2], d3[:, :, :2], np.array([5.0]), one, big, True)
    # FIFO: day 2 sells the 3 OLD units first -> 4 old expire (LIFO would be 7)
    check("5 FIFO: oldest sold first (4 old units expire on day 2; "
          "LIFO would give 7)", r2["spoiled"][0, 0, 1] == 4)

    # 6 hand calculation (c=2, h=0.1, margin 1, shelf 2, pack 6, init 5,
    # orders 6/6/6, demand 4/3/2):
    #  d1: 11 -> sell 4 -> 7 (age1), hold 0.7
    #  d2: +6; sell 3 oldest -> 4 old + 6 new; 4 old expire (8), hold 0.6
    #  d3: +6; sell 2 oldest -> 4 old + 6 new; 4 old expire (8); end stock
    #      6 -> hold 0.6 (leftover stock carries over: no cost, no credit)
    #  objective: fixed 3, holding 1.9, stockout 0, spoilage 16 = 20.9;
    #  purchase_spend 36 is reported only
    r = simulate(p3, d3, np.array([5.0]), one, big)
    exp = {"fixed": 3.0, "holding": 1.9, "stockout": 0.0, "spoilage": 16.0}
    check("6 costs match hand calculation (1 series, 3 days)",
          all(np.isclose(r["cost_breakdown"][k], v) for k, v in exp.items())
          and np.isclose(r["purchase_spend"], 36.0)
          and np.isclose(r["mean_total_cost"], 20.9),
          f"sim total {r['mean_total_cost']:.2f} vs 20.90")

    # 7 violations
    big_plan = np.full((N, T), 50)
    r = simulate(big_plan, opt[:20], init, costs, limits)
    r0 = simulate(zero, opt[:20], init, costs, limits)
    check("7 violations flagged for an oversized plan, zero for empty plan",
          r["budget_violation"] > 0 and r["capacity_violation"] > 0
          and r0["budget_violation"] == 0 and r0["capacity_violation"] == 0,
          f"budget +{r['budget_violation']:.0f}, cap +"
          f"{r['capacity_violation']:.0f} units")

    # 8 loop equality
    fp = forecast_plan(win["forecast"], costs)
    rv = simulate(fp, ev[:5], init, costs, limits)
    rl = simulate_loop(fp, ev[:5], init, costs, limits)
    check("8 vectorised == loop version (5 scenarios)",
          np.allclose(rv["per_scenario_cost"], rl["per_scenario_cost"])
          and np.isclose(rv["lost_units"], rl["lost_units"])
          and np.isclose(rv["spoiled_units"], rl["spoiled_units"]),
          f"max diff {np.abs(rv['per_scenario_cost'] - rl['per_scenario_cost']).max():.2e}")

    # 9 timing
    simulate(fp, opt, init, costs, limits)
    t0 = time.perf_counter()
    for _ in range(20):
        simulate(fp, opt, init, costs, limits)
    ms = (time.perf_counter() - t0) / 20 * 1000
    check("9 200 scenarios in < 50 ms", ms < 50, f"{ms:.1f} ms")

    # 10-13 optional modelling flags (Tasks 7 and 8), tiny hand-checkable set-up
    one2 = SimCosts(*(np.array([v]) for v in (2.0, 0.1, 1.0, 2.0, 1.0)),
                    case_pack=np.array([6.0]), shelf_life=np.array([2]),
                    store_idx=np.array([0]))
    big2 = SimLimits(np.array([1e9]), np.array([1e9]), ("X",))
    dem = np.array([[[4.0, 3.0, 2.0]]])
    pl = np.array([[1, 1, 1]])
    lag = replace(one2, lead_time=1)
    rl = simulate(pl, dem, np.array([5.0]), lag, big2, True)
    check("10 lead time 1: order of day t arrives on day t+1, nothing on day "
          "0, units conserved (last order stays on order)",
          np.allclose(rl["received"][0, 0], [0, 6, 6])
          and np.isclose(5 + rl["received"].sum() + 0,
                         rl["sold"].sum() + rl["spoiled"].sum()
                         + rl["end_stock"].sum())
          and np.isclose(rl["on_order"].sum(), 6))
    two = SimCosts(unit_cost=np.array([2.0, 2.0]), holding=np.array([.1, .1]),
                   stockout=np.array([1.0, 1.0]),
                   spoilage=np.array([2.0, 2.0]), fixed=np.array([1.0, 1.0]),
                   case_pack=np.array([6.0, 6.0]),
                   shelf_life=np.array([5, 5]), store_idx=np.array([0, 0]))
    pln = np.array([[1, 0, 0], [1, 1, 0]])        # 2 items, one store
    dm = np.zeros((1, 2, 3))
    f_line = simulate(pln, dm, np.zeros(2), two, big2)["cost_breakdown"]["fixed"]
    f_store = simulate(pln, dm, np.zeros(2), replace(
        two, fixed_mode="per_store_delivery", store_fixed=np.array([5.0])),
        big2)["cost_breakdown"]["fixed"]
    check("11 fixed cost modes: per_line charges 3 order lines (3.0); "
          "per_store_delivery charges 2 store-days with an order (10.0)",
          np.isclose(f_line, 3.0) and np.isclose(f_store, 10.0),
          f"{f_line} / {f_store}")
    ts = replace(one2, terminal_value=True, mean_demand=np.array([1.0]))
    rt = simulate(np.array([[0, 1]]), np.zeros((1, 1, 2)), np.array([0.0]),
                  ts, big2)
    # day 2 receives 6 fresh units, no demand; shelf life 2: after the last
    # day they are age 1 (1 sellable day left); mean demand 1/day -> 5 expire
    base = simulate(np.array([[0, 1]]), np.zeros((1, 1, 2)), np.array([0.0]),
                    one2, big2)
    check("12 terminal value: expected spoilage of end stock is charged "
          "(6 units, 1 sellable day left at 1/day -> 5 x spoilage 2 = 10)",
          np.isclose(rt["mean_total_cost"] - base["mean_total_cost"], 10.0)
          and np.isclose(base["mean_total_cost"],
                         base["cost_breakdown"]["fixed"]
                         + base["cost_breakdown"]["holding"]
                         + base["cost_breakdown"]["spoilage"]),
          f"extra {rt['mean_total_cost'] - base['mean_total_cost']:.2f}")
    bk = np.zeros((1, 2)); bk[0, 0] = 3.0; bk[0, 1] = 2.0
    ra = simulate(pl[:, :2], dem[:, :, :2], bk, one2, big2, True)
    rb = simulate(pl[:, :2], dem[:, :, :2], np.array([5.0]), one2, big2, True)
    check("13 age-bucketed opening stock (chained windows): 3 fresh + 2 aged "
          "units == 5 fresh units except that the aged units expire first",
          ra["spoiled"][0, 0].sum() >= rb["spoiled"][0, 0].sum()
          and np.isclose(ra["sold"].sum() + ra["spoiled"].sum()
                         + ra["end_stock"].sum(), 5 + 12))

    r = simulate(fp, ev, init, costs, limits)
    print("\nForecast plan (forecast rounded up to cases), window 1, "
          "1000 eval scenarios:")
    for k, v in r["cost_breakdown"].items():
        print(f"  {k:9s} {v:9.2f}")
    print(f"  {'TOTAL':9s} {r['mean_total_cost']:9.2f}   fill rate "
          f"{r['fill_rate']:.3f}, lost {r['lost_units']:.1f} u, spoiled "
          f"{r['spoiled_units']:.1f} u, budget viol {r['budget_violation']:.2f}"
          f", capacity viol {r['capacity_violation']:.1f} u")
    print(f"\n{sum(results)}/{len(results)} simulator checks passed")
    return all(results)


def main() -> None:
    """Build and save the cost table for the last date in the data, then check."""
    cfg = load_cost_config()
    features = pd.read_parquet(FEATURES_PATH)
    date = features["date"].max()
    table = build_cost_table(features, cfg, date)
    out = save_cost_table(table)
    limits = compute_store_limits(features, cfg)
    limits_out = save_store_limits(limits)
    print(f"Saved {out} ({len(table)} rows, prices as of {date.date()})")
    print(f"Saved {limits_out} ({len(limits)} rows)\n")
    ok_cost = run_cost_checks(features, cfg, out)
    print()
    ok_limits = run_limit_checks(features, cfg, limits_out, out)
    print("\n--- simulator checks ---")
    ok_sim = run_sim_checks()
    if not (ok_cost and ok_limits and ok_sim):
        raise SystemExit("Checks failed")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\nStore limits:")
    print(limits.round(2).to_string(index=False))
    print("\nFirst 10 rows of cost table:")
    print(table.head(10).round(5).to_string(index=False))


if __name__ == "__main__":
    main()

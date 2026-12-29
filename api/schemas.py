"""Pydantic request / response models for the inventory API.

Value checks that need data (known window starts, stores, dates) live in
`api/main.py`, which returns a 422 listing the valid values. Everything
structural (types, ranges, mutually exclusive fields) is validated here.
"""
from __future__ import annotations

import re
from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

Method = Literal["policy_ga", "baseline", "tuned_shared", "hill_climber"]
METHOD_HELP = (
    "policy_ga: the GA policy (saved best parameters unless a re-run is "
    "requested). baseline: the basic rule (rule_z_fixed: one z tuned on "
    "week 1, cover 2 days, for every series). tuned_shared: the tuned rule "
    "(one z and cover per week, saved in results/tuned_shared_params.csv; "
    "budget_ratio 1.2 uses that setting's row, n_generations is ignored). "
    "hill_climber: the saved hill-climber run.")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _check_date(v: str) -> str:
    if not _DATE.match(v):
        raise ValueError("date must be an ISO string YYYY-MM-DD, e.g. 2016-04-25")
    return v


class _Req(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- requests
class ForecastRequest(_Req):
    window_start: str = Field(..., examples=["2016-04-25"],
                              description="First day of the 7-day planning window.")

    @model_validator(mode="after")
    def _d(self):
        _check_date(self.window_start)
        return self


class OptimiseRequest(_Req):
    window_start: str = Field(..., examples=["2016-04-25"])
    method: Method = Field("policy_ga", description=METHOD_HELP)
    seed: int = Field(1, ge=0, le=10_000)
    gene_sharing: Optional[Literal["series", "item", "dept", "store"]] = Field(
        None, description="policy_ga: chromosome structure (60 / 20 / 6 / 6 "
                          "genes). Omit for the final selected variant "
                          "(saved parameters).")
    n_generations: Optional[int] = Field(
        None, ge=1, le=100,
        description="policy_ga: re-run the GA for this many generations "
                    "(~2 s each). hill_climber: sets the evaluation budget "
                    "(58 evaluations per 'generation'). Omit to use the saved "
                    "best parameters (fast path).")
    budget_ratio: Optional[float] = Field(
        None, ge=0.3, le=5.0,
        description="Override the daily purchase budget ratio (config: 1.5). "
                    "Saved parameters are not valid for a changed setting, so "
                    "this forces a re-run.")
    on_hand: Optional[dict[str, float]] = Field(
        None, description="Current stock per series, key 'item_id|store_id'. "
                          "Default: the window's opening stock.")

    @model_validator(mode="after")
    def _d(self):
        _check_date(self.window_start)
        for k, v in (self.on_hand or {}).items():
            if v < 0:
                raise ValueError(f"on_hand['{k}'] must be >= 0")
        return self


class PolicyParams(_Req):
    """Per-series (s,S) parameters. Each is a list of 30 (series order of
    GET /series) or a dict keyed 'item_id|store_id'."""
    z: Union[list[float], dict[str, float]]
    cover: Union[list[float], dict[str, float]]

    @model_validator(mode="after")
    def _r(self):
        for name, lo, hi in (("z", 0.0, 3.0), ("cover", 1.0, 3.0)):
            vals = getattr(self, name)
            vals = list(vals.values()) if isinstance(vals, dict) else vals
            if any(not (lo <= v <= hi) for v in vals):
                raise ValueError(f"every {name} must be within [{lo}, {hi}]")
        return self


class SimulateRequest(_Req):
    window_start: str = Field(..., examples=["2016-04-25"])
    method: Optional[Method] = Field(None, description=METHOD_HELP)
    params: Optional[PolicyParams] = None
    seed: int = Field(1, ge=0, le=10_000)

    @model_validator(mode="after")
    def _d(self):
        _check_date(self.window_start)
        if (self.method is None) == (self.params is None):
            raise ValueError("give exactly one of 'method' or 'params'")
        return self


class OrderRequest(_Req):
    store_id: str = Field(..., examples=["CA_1"])
    date: str = Field(..., examples=["2016-04-27"],
                      description="Today's date (one of the 28 test days).")
    on_hand: dict[str, float] = Field(
        ..., description="Units on hand per item_id of this store "
                         "(all 10 items required).",
        examples=[{"FOODS_1_218": 12}])
    method: Literal["policy_ga", "baseline"] = "policy_ga"

    @model_validator(mode="after")
    def _d(self):
        _check_date(self.date)
        for k, v in self.on_hand.items():
            if v < 0:
                raise ValueError(f"on_hand['{k}'] must be >= 0")
        return self


# --------------------------------------------------------------- responses
class Health(BaseModel):
    status: str
    version: str
    model: dict
    config_sha256: str
    windows: list[str]
    packages: dict[str, str]


class SeriesInfo(BaseModel):
    item_id: str
    store_id: str
    dept_id: str
    shelf_life_days: int
    case_pack: int


class ForecastItem(BaseModel):
    item_id: str
    store_id: str
    forecast: list[float]
    actual: list[float]


class ForecastResponse(BaseModel):
    window_start: str
    dates: list[str]
    model: str
    series: list[ForecastItem]


class CostSummary(BaseModel):
    mean: float
    p5: float
    p95: float


class SeriesDecision(BaseModel):
    item_id: str
    store_id: str
    z: float
    cover_days: float
    on_hand: float
    day1_order_cases: int
    day1_order_units: int


class OptimiseResponse(BaseModel):
    window_start: str
    method: str
    source: str
    seed: int
    n_eval_scenarios: int
    expected_cost: CostSummary
    cost_breakdown: dict[str, float]
    fill_rate: float
    purchase_spend: float
    baseline_expected_cost: float
    improvement_vs_baseline_pct: float
    runtime_seconds: float
    series: list[SeriesDecision]


class SimulateResponse(BaseModel):
    window_start: str
    policy: str
    eval_scenarios: dict
    actual_demand: dict


class OrderLine(BaseModel):
    item_id: str
    on_hand: float
    order_cases: int
    order_units: int


class OrderResponse(BaseModel):
    store_id: str
    date: str
    window_start: str
    day_index: int
    method: str
    orders: list[OrderLine]
    total_cases: int
    spend: float
    daily_budget: float
    capacity_units: float
    capacity_room_units: float

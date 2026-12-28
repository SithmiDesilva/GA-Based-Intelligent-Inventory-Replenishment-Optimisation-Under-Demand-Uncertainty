"""Simulator options: lead time, terminal value, chaining, fixed-cost mode
(Tasks 7 and 8). Defaults must reproduce the old behaviour."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import baseline as bl          # noqa: E402
from src import experiments as exp      # noqa: E402
from src import ga                      # noqa: E402
from src import inventory_sim as sim    # noqa: E402


@pytest.fixture(scope="module")
def base():
    return ga.GAContext(1)


def _cost(ctx, demand=None):
    d = ctx.opt[:50] if demand is None else demand
    return ga.policy_run(ctx, ga.baseline_genes(ctx), d)


def test_defaults_are_old_behaviour(base):
    c = base.costs
    assert c.lead_time == 0 and not c.terminal_value
    assert c.fixed_mode == "per_line" and c.store_fixed is None
    r = _cost(base)
    assert r["cost_breakdown"]["fixed"] == pytest.approx(
        ((r["plan"] > 0) * c.fixed[None, :, None]).sum((1, 2)).mean())


def test_lead_time_zero_equals_default_and_lead_two_conserves_units():
    c0 = ga.GAContext(1, sim_over={"lead_time_days": 0})
    c2 = ga.GAContext(1, sim_over={"lead_time_days": 2})
    r0, r2 = _cost(c0), _cost(c2)
    assert r0["mean_total_cost"] == pytest.approx(_cost(ga.GAContext(1))[
        "mean_total_cost"])
    pack = c2.costs.case_pack[None, :, None]
    ordered = (r2["plan"] * pack).sum((1, 2))
    got = r2["received"].sum((1, 2)) + r2["on_order"].sum(1)
    assert np.allclose(ordered, got)
    # nothing arrives before day `lead`; day-t arrivals are day-(t-2) orders
    assert np.allclose(r2["received"][:, :, :2], 0)
    assert np.allclose(r2["received"][:, :, 2:], (r2["plan"] * pack)[:, :, :-2])
    assert r2["capacity_violation"] == 0 and r2["budget_violation"] == 0


def test_terminal_value_never_lowers_cost_and_is_off_by_default(base):
    on = ga.GAContext(1, sim_over={"terminal_value": True})
    r_off, r_on = _cost(base), _cost(on)
    assert r_on["mean_total_cost"] >= r_off["mean_total_cost"] - 1e-9
    assert r_on["cost_breakdown"]["spoilage"] > r_off["cost_breakdown"][
        "spoilage"]
    # per-series costs still add up to the total
    sc = bl.series_costs(r_on, on.costs)
    assert np.allclose(sc.sum(1), r_on["per_scenario_cost"])


def test_per_store_delivery_charges_less_fixed_and_attributes_per_series():
    st = ga.GAContext(1, cost_over={"fixed_cost_mode": "per_store_delivery"})
    assert st.costs.fixed_mode == "per_store_delivery"
    r = _cost(st)
    plan = r["plan"]
    onehot = np.zeros((st.N, 3)); onehot[np.arange(st.N), st.costs.store_idx] = 1
    events = (np.einsum("snt,nm->smt", (plan > 0).astype(float), onehot)
              > 0).sum((1, 2))
    assert np.allclose(r["fixed_series"].sum(1),
                       events * st.costs.store_fixed[0])
    assert np.allclose(bl.series_costs(r, st.costs).sum(1),
                       r["per_scenario_cost"])


def test_store_delivery_cost_is_calibrated_to_the_baseline_fixed_spend():
    cal = exp.calibrate_store_delivery_cost(1)
    cfg = sim.load_cost_config()
    assert cfg["store_delivery_cost"] == pytest.approx(
        cal["store_delivery_cost"], abs=0.01)


def test_chain_windows_carries_end_stock_with_ages():
    ctxs = [ga.GAContext(w) for w in (1, 2)]
    xs = [ga.baseline_genes(c) for c in ctxs]
    ch = exp.chain_actual(ctxs, xs)
    solo2 = ga.policy_run(ctxs[1], xs[1], ctxs[1].actual[None].astype(float))
    end1 = ch[0]["end_buckets"][0]
    assert end1.shape[0] == 30 and end1.sum() > 0
    # window 2 started from window 1's end stock, not from the default opening
    assert ch[1]["mean_total_cost"] != pytest.approx(solo2["mean_total_cost"])
    again = ga.policy_run(ctxs[1], xs[1], ctxs[1].actual[None].astype(float),
                          init=end1)
    assert again["mean_total_cost"] == pytest.approx(ch[1]["mean_total_cost"])

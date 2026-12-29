"""Each planning window uses its own week's sell price (Task 6)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import inventory_sim as sim    # noqa: E402

ITEM, STORE = "FOODS_1_218", "CA_1"
W2_START = pd.Timestamp("2016-05-02")


@pytest.fixture(scope="module")
def feats():
    f = pd.read_parquet(sim.FEATURES_PATH)
    f = f.copy()
    m = ((f["item_id"].astype(str) == ITEM) & (f["store_id"].astype(str)
                                                == STORE))
    # synthetic price path: 1.00 in window 1, 2.00 from window 2 on
    f.loc[m & (f["date"] >= "2016-04-25"), "sell_price"] = 1.00
    f.loc[m & (f["date"] >= W2_START), "sell_price"] = 2.00
    return f


def _unit_cost(costs, series, item=ITEM, store=STORE):
    return costs.unit_cost[series.index((item, store))]


def test_window1_uses_its_own_price_not_the_last_known(feats):
    cfg = sim.load_cost_config()
    assert cfg["price_basis"] == "window"
    r = cfg["unit_cost_ratio"]
    c1, _, _, w1 = sim.load_sim_setup(1, features=feats)
    c2, _, _, w2 = sim.load_sim_setup(2, features=feats)
    series = [tuple(s.split("|")) for s in w1["series"]]
    assert _unit_cost(c1, series) == pytest.approx(r * 1.00)
    assert _unit_cost(c2, series) == pytest.approx(r * 2.00)
    # derived costs follow the window's price
    i = series.index((ITEM, STORE))
    assert c1.holding[i] == pytest.approx(cfg["holding_rate_per_day"] * r)
    assert c1.stockout[i] == pytest.approx(
        (1 - r) * 1.0 + cfg["goodwill_ratio"] * 1.0)
    assert c2.stockout[i] == pytest.approx(
        (1 - r) * 2.0 + cfg["goodwill_ratio"] * 2.0)


def test_last_known_basis_reproduces_old_behaviour(feats):
    cfg = {**sim.load_cost_config(), "price_basis": "last_known"}
    t = sim.window_cost_table(feats, cfg, ["2016-04-25"])
    row = t[(t.item_id == ITEM) & (t.store_id == STORE)].iloc[0]
    assert row["price"] == pytest.approx(2.00)       # price on 2016-05-22


def test_real_data_window_tables_match_sell_price_on_start_day():
    f = pd.read_parquet(sim.FEATURES_PATH)
    cfg = sim.load_cost_config()
    for k, start in enumerate(["2016-04-25", "2016-05-02", "2016-05-09",
                               "2016-05-16"], 1):
        t = sim.window_cost_table(f, cfg, [start]).set_index(
            ["item_id", "store_id"])
        day = f[f["date"] == start].set_index(["item_id", "store_id"])[
            "sell_price"]
        assert np.allclose(t["price"].reindex(day.index), day)

"""API tests (FastAPI TestClient). Run from the project root: pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.main import app  # noqa: E402

client = TestClient(app)
W1 = "2016-04-25"


@pytest.fixture(scope="module")
def series():
    return client.get("/series").json()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok" and len(j["config_sha256"]) == 64
    assert W1 in j["windows"] and j["model"]["size_mb"] > 1


def test_series(series):
    assert len(series) == 30
    assert {s["store_id"] for s in series} == {"CA_1", "TX_1", "WI_1"}
    assert {s["shelf_life_days"] for s in series} == {5, 7, 14}


def test_forecast():
    r = client.post("/forecast", json={"window_start": W1})
    assert r.status_code == 200
    j = r.json()
    assert len(j["dates"]) == 7 and len(j["series"]) == 30
    assert all(len(s["forecast"]) == 7 and min(s["forecast"]) >= 0
               for s in j["series"])


def test_optimise_saved_policy_ga():
    r = client.post("/optimise", json={"window_start": W1})
    assert r.status_code == 200
    j = r.json()
    assert j["source"] == "saved" and j["n_eval_scenarios"] == 1000
    e = j["expected_cost"]
    assert e["p5"] <= e["mean"] <= e["p95"]
    # sign not asserted: on the independent eval scenarios the GA may lose
    assert np.isfinite(j["improvement_vs_baseline_pct"])
    assert 0.9 < j["fill_rate"] <= 1
    assert len(j["series"]) == 30
    assert all(s["day1_order_units"] == 6 * s["day1_order_cases"]
               for s in j["series"])


def test_optimise_baseline_and_cached_hill_climber():
    b = client.post("/optimise", json={"window_start": W1, "method": "baseline"})
    h = client.post("/optimise", json={"window_start": W1,
                                       "method": "hill_climber", "seed": 1})
    assert b.status_code == 200 and h.status_code == 200
    assert b.json()["source"].startswith("basic rule (rule_z_fixed")
    assert h.json()["source"] == "saved"
    assert h.json()["expected_cost"]["mean"] > 0


def test_optimise_tuned_shared_uses_saved_params():
    import pandas as pd
    saved = pd.read_csv(Path(__file__).resolve().parents[1]
                        / "results" / "tuned_shared_params.csv")
    row = saved[(saved.setting == "main") & (saved.window == 1)].iloc[0]
    r = client.post("/optimise", json={"window_start": W1,
                                       "method": "tuned_shared"})
    assert r.status_code == 200
    j = r.json()
    assert "tuned_shared" in j["source"] and j["method"] == "tuned_shared"
    assert {s["z"] for s in j["series"]} == {row.z}
    assert {s["cover_days"] for s in j["series"]} == {row.cover}
    assert j["expected_cost"]["mean"] > 0 and len(j["series"]) == 30
    # budget1.2 has its own saved row; other ratios have none
    b = client.post("/optimise", json={"window_start": W1, "method":
                                       "tuned_shared", "budget_ratio": 1.2})
    row12 = saved[(saved.setting == "budget1.2") & (saved.window == 1)].iloc[0]
    assert b.status_code == 200 and "budget1.2" in b.json()["source"]
    assert {s["z"] for s in b.json()["series"]} == {row12.z}
    bad = client.post("/optimise", json={"window_start": W1, "method":
                                         "tuned_shared", "budget_ratio": 2.0})
    assert bad.status_code == 422


def test_tuned_shared_matches_saved_results():
    """Saved params = re-tuning on week 1's opt scenarios, and their cost on
    real demand = results/actual_cost_by_window.csv."""
    import pandas as pd
    import src.ga as ga
    root = Path(__file__).resolve().parents[1]
    x = ga.tuned_shared_genes(ga.GAContext(1))
    r = client.post("/optimise", json={"window_start": W1,
                                       "method": "tuned_shared"}).json()
    assert np.allclose(x, [s["z"] for s in r["series"]]
                       + [s["cover_days"] for s in r["series"]])
    sim = client.post("/simulate", json={"window_start": W1,
                                         "method": "tuned_shared"})
    assert sim.status_code == 200 and sim.json()["policy"] == "tuned_shared"
    acw = pd.read_csv(root / "results" / "actual_cost_by_window.csv")
    want = acw.loc[acw.method == "tuned_shared", "w1"].iloc[0]
    assert sim.json()["actual_demand"]["cost_mean"] == pytest.approx(want)


@pytest.mark.parametrize("mode,groups", [("dept", 3), ("item", 10)])
def test_optimise_gene_sharing_saved(mode, groups):
    r = client.post("/optimise", json={"window_start": W1,
                                       "gene_sharing": mode})
    assert r.status_code == 200 and r.json()["source"] == "saved"
    ser = r.json()["series"]
    key = (lambda s: s["item_id"].rsplit("_", 1)[0]
           ) if mode == "dept" else (lambda s: s["item_id"])
    assert len({key(s) for s in ser}) == groups
    for k in {key(s) for s in ser}:
        assert len({(s["z"], s["cover_days"]) for s in ser
                    if key(s) == k}) == 1


def test_optimise_bad_gene_sharing():
    r = client.post("/optimise", json={"window_start": W1,
                                       "gene_sharing": "everything"})
    assert r.status_code == 422


def test_optimise_rerun_and_budget_ratio():
    r = client.post("/optimise", json={"window_start": W1, "n_generations": 1,
                                       "seed": 2})
    assert r.status_code == 200 and r.json()["source"] == "rerun"
    r = client.post("/optimise", json={"window_start": W1, "method": "baseline",
                                       "budget_ratio": 1.2})
    assert r.status_code == 200


def test_simulate_method_and_params(series):
    r = client.post("/simulate", json={"window_start": W1, "method": "policy_ga"})
    assert r.status_code == 200
    j = r.json()
    assert j["eval_scenarios"]["n"] == 1000
    assert "cost_p95" in j["eval_scenarios"] and "cost_mean" in j["actual_demand"]
    p = {"z": [1.28] * 30, "cover": [2.0] * 30}
    r2 = client.post("/simulate", json={"window_start": W1, "params": p})
    assert r2.status_code == 200 and r2.json()["policy"] == "custom params"


def test_order(series):
    items = [s["item_id"] for s in series if s["store_id"] == "CA_1"]
    body = {"store_id": "CA_1", "date": "2016-04-27",
            "on_hand": {i: 0 for i in items}}
    r = client.post("/order", json=body)
    assert r.status_code == 200
    j = r.json()
    assert j["day_index"] == 2 and len(j["orders"]) == 10
    assert j["total_cases"] > 0 and j["spend"] <= j["daily_budget"] + 1e-6
    # more stock on hand -> never more orders
    body["on_hand"] = {i: 500 for i in items}
    r2 = client.post("/order", json=body).json()
    assert r2["total_cases"] <= j["total_cases"]


def test_error_unknown_store(series):
    r = client.post("/order", json={"store_id": "XX_9", "date": "2016-04-27",
                                    "on_hand": {}})
    assert r.status_code == 404 and "CA_1" in r.json()["detail"]


def test_error_bad_window_and_ranges():
    r = client.post("/forecast", json={"window_start": "2016-04-26"})
    assert r.status_code == 422 and "2016-04-25" in r.json()["detail"]
    r = client.post("/forecast", json={"window_start": "tomorrow"})
    assert r.status_code == 422
    r = client.post("/optimise", json={"window_start": W1, "n_generations": 5000})
    assert r.status_code == 422
    r = client.post("/simulate", json={"window_start": W1})   # neither field
    assert r.status_code == 422
    r = client.post("/simulate", json={"window_start": W1, "params":
                    {"z": [9.0] * 30, "cover": [2.0] * 30}})
    assert r.status_code == 422


def test_error_order_bad_items_and_date():
    r = client.post("/order", json={"store_id": "CA_1", "date": "2016-04-27",
                                    "on_hand": {"FOODS_1_218": 3}})
    assert r.status_code == 422 and "missing" in r.json()["detail"]
    r = client.post("/order", json={"store_id": "CA_1", "date": "2020-01-01",
                                    "on_hand": {}})
    assert r.status_code == 422


def test_dashboard_page():
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "Today's order" in r.text and "/static/app.js" in r.text
    assert client.get("/static/app.js").status_code == 200


def test_results_summary_keys():
    r = client.get("/results/summary")
    assert r.status_code == 200
    j = r.json()
    for k in ("final_variant", "weeks", "actual_cost_by_window", "genes_vs_cost",
              "joint_replenishment", "headline_stats", "tuned_rule_params"):
        assert k in j, k
    assert len(j["weeks"]) == 4
    methods = {row["method"] for row in j["actual_cost_by_window"]}
    assert {"rule_z_fixed", "tuned_shared", f"ga:{j['final_variant']}"} <= methods
    assert {"main", "store_delivery", "budget1.2"} <= {
        row["setting"] for row in j["joint_replenishment"]}
    assert all(row["test"].startswith("actual_demand") for row in j["headline_stats"])

"""Tests of the opt / eval scenario independence (Task 2)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import baseline as bl          # noqa: E402
from src import experiments as exp      # noqa: E402
from src import scenarios as scn        # noqa: E402


@pytest.fixture(scope="module")
def setup():
    cfg = scn.load_config()
    pool = pd.read_parquet(scn.POOL_PATH)
    fc = pd.read_parquet(scn.PROC_DIR / "test_forecasts.parquet")
    win = scn.planning_windows(fc, 4, 7)[0]
    return cfg, pool, win


def test_default_split_is_disjoint():
    assert scn.residual_split() == "disjoint"


def test_disjoint_overlap_is_zero(setup):
    cfg, pool, win = setup
    _, _, io, ie, _ = scn.scenarios_for_window(win, pool, 1, cfg, "disjoint")
    ov = scn.block_overlap(io, ie, 1)
    assert (ov["identical_block_pct"] == 0).all()
    assert (ov["shared_day_pct"] == 0).all()
    assert io["n_valid_blocks"] >= 20 and ie["n_valid_blocks"] >= 20


def test_shared_overlap_reproduces_the_flaw(setup):
    cfg, pool, win = setup
    _, _, io, ie, _ = scn.scenarios_for_window(win, pool, 1, cfg, "shared")
    ov = scn.block_overlap(io, ie, 1)
    assert ov["identical_block_pct"].min() > 70     # 82-96% in the review


def test_saved_windows_match_config_split():
    for k in range(1, 5):
        z = np.load(scn.scenario_dir() / f"window_{k}.npz")
        assert z["scenarios_opt"].shape == (200, 30, 7)
        assert z["scenarios_eval"].shape == (1000, 30, 7)
    saved = pd.read_csv(scn.OVERLAP_PATH)
    assert (saved["identical_block_pct"] == 0).all()


def test_few_blocks_warns(setup):
    cfg, pool, win = setup
    with pytest.warns(UserWarning, match="valid 7-day blocks"):
        scn.generate_scenarios(win, pool, 5, 1, sources=["val"],
                               min_blocks=100)


def test_sigma_uses_opt_sources_only():
    series = [tuple(s.split("|")) for s in
              np.load(scn.scenario_dir() / "window_1.npz")["series"]]
    s_cfg = bl.residual_sigma(series)
    s_cv = bl.residual_sigma(series, sources=["cv_fold_1", "cv_fold_2",
                                              "cv_fold_3"])
    s_all = bl.residual_sigma(series, sources=None)
    assert np.allclose(s_cfg, s_cv) and not np.allclose(s_cfg, s_all)


def test_paired_series_tests_resample_series():
    rng = np.random.default_rng(1)
    b = rng.uniform(5, 15, (4, 30))
    a = b * 0.9
    t = exp.paired_series_tests({"a": a, "b": b}, [("a", "b")], n_boot=2000)
    r = t.iloc[0]
    assert r["n_pairs"] == 120 and abs(r["improvement_pct"] - 10) < 1e-6
    assert r["wilcoxon_p"] < 1e-10
    assert r["ci95_low_pct"] <= 10 <= r["ci95_high_pct"]
    assert r["test"].startswith("actual_demand_per_series")

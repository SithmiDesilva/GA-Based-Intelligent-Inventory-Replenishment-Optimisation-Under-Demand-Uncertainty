"""Tests of the actual-demand paired statistics (Task 2, review step 5)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import experiments as ex          # noqa: E402


def test_paired_series_tests_levels():
    rng = np.random.default_rng(0)
    b = rng.uniform(1, 10, (4, 30))
    a = b - 0.5                                 # a cheaper everywhere
    stores = np.repeat(["CA_1", "TX_1", "WI_1"], 10)
    t = ex.paired_series_tests({"a": a, "b": b}, [("a", "b")], n_boot=500,
                               stores=stores).iloc[0]
    assert t.n_pairs == 120 and t.a_cheaper_series_pct == 100
    assert t.store_window_pairs == 12 and t.store_windows_a_cheaper == 12
    assert t.window_totals_a_cheaper == "4/4"
    assert t.wilcoxon_p_window_totals == pytest.approx(0.125)
    assert t.wilcoxon_p < 1e-10 and t.ci95_low_pct > 0
    assert t.diff_b_minus_a_window1 == pytest.approx(15.0)


def test_baseline_eval_counts():
    be = ex.baseline_evals()
    assert be["tuned_shared"] == 13 * 9


def test_selection_never_reads_actual_cost():
    import pandas as pd
    rows = []
    for v, ev in (("series", 200.0), ("dept", 200.3), ("item", 205.0)):
        for w in ex.WINDOWS:
            rows.append({"setting": "main", "method": f"ga:{v}", "window": w,
                         "seed": 1, "opt_cost": 150.0,
                         "heldout_eval_scenario_cost": ev,
                         "actual_cost": {"series": 1, "dept": 999,
                                         "item": 0}[v]})
    runs = pd.DataFrame(rows)
    final, _ = ex.select_final_variant(runs)
    assert final == "dept"           # within 0.25% of the best, fewer genes
    runs["actual_cost"] = runs["actual_cost"][::-1].to_numpy()
    assert ex.select_final_variant(runs)[0] == "dept"

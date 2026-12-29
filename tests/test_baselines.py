"""Tests of the two baselines (Task 3)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import baseline as bl          # noqa: E402
from src import ga                      # noqa: E402


@pytest.fixture(scope="module")
def ctx():
    return ga.GAContext(2)


def test_tuned_shared_is_grid_argmin_on_opt_only(ctx):
    z, cov, tab = bl.tune_shared(ctx.forecast, ctx.opt, ctx.init, ctx.costs,
                                 ctx.limits, ctx.sigma)
    assert len(tab) == 13 * 9
    assert tab["z"].between(0, 3).all() and tab["cover"].between(1, 3).all()
    assert tab["mean_total_cost"].min() == pytest.approx(
        tab.query("z == @z and cover == @cov")["mean_total_cost"].iloc[0])
    x = ga.tuned_shared_genes(ctx)
    assert np.allclose(x[:ctx.N], z) and np.allclose(x[ctx.N:], cov)


def test_tuned_shared_not_worse_than_rule_on_opt_grid_point(ctx):
    z, cov, tab = bl.tune_shared(ctx.forecast, ctx.opt, ctx.init, ctx.costs,
                                 ctx.limits, ctx.sigma)
    rule = bl.simulate_policy(ctx.forecast, ctx.opt, ctx.init, ctx.costs,
                              ctx.limits, 1.25, ctx.sigma,
                              cover=2.0)["mean_total_cost"]
    assert tab["mean_total_cost"].min() <= rule + 1e-9


def test_rule_z_fixed_is_unchanged_definition(ctx):
    x = ga.baseline_genes(ctx)
    assert np.allclose(x[ctx.N:], 2.0) and np.allclose(x[:ctx.N], ctx.baseline_z)

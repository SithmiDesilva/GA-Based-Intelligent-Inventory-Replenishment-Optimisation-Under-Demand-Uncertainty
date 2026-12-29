"""Tests of gene sharing, shrinkage and GA defaults (Tasks 4 and 5)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ga                      # noqa: E402


@pytest.fixture(scope="module")
def ctx():
    return ga.GAContext(1)


@pytest.mark.parametrize("mode,groups", [("series", 30), ("item", 10),
                                         ("dept", 3), ("store", 3)])
def test_gene_groups_and_expansion(ctx, mode, groups):
    idx, labels = ga.gene_groups(ctx, mode)
    assert len(labels) == groups and idx.shape == (30,)
    genes = np.concatenate([np.linspace(0.1, 2.9, groups),
                            np.linspace(1.0, 3.0, groups)])
    x = ga.expand_genes(genes, idx)
    assert x.shape == (60,)
    assert np.allclose(x[:30], genes[:groups][idx])
    assert np.allclose(x[30:], genes[groups:][idx])


def test_unknown_mode_rejected(ctx):
    with pytest.raises(ValueError, match="gene_sharing"):
        ga.gene_groups(ctx, "everything")


def test_item_sharing_is_shared_across_stores(ctx):
    idx, labels = ga.gene_groups(ctx, "item")
    series = [tuple(s.split("|")) for s in ctx.win["series"]]
    for k, lab in enumerate(labels):
        assert {s[0] for s, i in zip(series, idx) if i == k} == {lab}


def test_shrinkage_penalty():
    assert ga.shrinkage_penalty(np.r_[np.full(30, 1.0), np.full(30, 2.0)],
                                30) == 0
    x = np.r_[np.arange(30.0), np.zeros(30)]
    assert ga.shrinkage_penalty(x, 30) == pytest.approx(np.var(np.arange(30.0)))


def test_small_run_all_variants_and_budget(ctx):
    for mode in ga.GENE_SHARING:
        r = ga.run_policy_ga(1, 1, {"gene_sharing": mode, "max_evals": 80},
                             ctx=ctx)
        assert r["n_evals"] <= 80
        assert r["n_genes"] == {"series": 60, "item": 20, "dept": 6,
                                "store": 6}[mode]
        assert r["best_cost"] <= ga.policy_run(
            ctx, ga.baseline_genes(ctx), ctx.opt)["mean_total_cost"] + 1e-9


def test_shrinkage_enters_fitness(ctx):
    r = ga.run_policy_ga(1, 1, {"max_evals": 80, "shrinkage_lambda": 2.0},
                         ctx=ctx)
    assert r["best_fitness"] == pytest.approx(
        r["best_cost"] + 2.0 * ga.shrinkage_penalty(r["best_x"], 30))


def test_tuned_defaults_in_config():
    cfg = ga.load_policy_config()
    assert cfg["population_size"] == 40 and cfg["sbx_eta"] == 5
    assert cfg["poly_indpb_k"] == 5 and cfg["max_evals"] == 5860
    assert cfg["gene_sharing"] == "series" and cfg["shrinkage_lambda"] == 0


def test_shrinkage_towards_fixed_target():
    x = np.r_[np.full(30, 1.0), np.full(30, 2.0)]
    assert ga.shrinkage_penalty(x, 30, (1.0, 2.0)) == 0
    assert ga.shrinkage_penalty(x, 30, (0.0, 2.0)) == pytest.approx(1.0)


def test_seed_from_tuned_shared(ctx):
    """seed_from / shrink_target = tuned_shared: the seeded individual is the
    window's shared (z, cover), so the GA can never end worse than it."""
    shared = ga.tuned_shared_genes(ctx)
    f_shared = ga.policy_run(ctx, shared, ctx.opt)["mean_total_cost"]
    r = ga.run_policy_ga(1, 1, {"gene_sharing": "dept", "max_evals": 80,
                                "shrinkage_lambda": 2.0,
                                "seed_from": "tuned_shared",
                                "shrink_target": "tuned_shared"}, ctx=ctx)
    assert r["baseline_fitness"] == pytest.approx(f_shared)
    assert r["best_fitness"] <= f_shared + 1e-9

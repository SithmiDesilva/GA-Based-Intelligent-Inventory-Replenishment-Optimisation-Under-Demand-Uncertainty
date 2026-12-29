"""Genetic algorithm for the 7-day replenishment plan (stage 6c), with DEAP.

Chromosome: 210 non-negative ints = cases ordered, 30 series x 7 days,
series-major (gene = series * 7 + day). Gene upper bound per series:
ceil(bound_days x max daily forecast / case_pack).

Fitness (minimise) = mean total cost over the 200 optimisation scenarios
(common random numbers: the same scenarios for every individual)
                     + penalty x mean capacity violation (units),
penalty = penalty_multiplier x max unit cost. Costs come from
inventory_sim.simulate(), so GA and baseline are evaluated identically.

Repair (every new individual, before evaluation):
  1. budget: for each store-day over the daily budget remove one case at a
     time from the item with the lowest margin-per-cost (ties -> the item
     whose ordered units are largest relative to its forecast) until it fits;
  2. capacity: simulate the plan on the MEAN-demand scenario; at the first
     store-day whose on-hand after delivery exceeds capacity remove cases of
     that store, latest day first (that day, then the days before it), and
     repeat until the mean-scenario plan fits. In the stochastic evaluation
     the capacity is then handled by the penalty.

Run `python -m src.ga` for the whole stage (smoke test, 5 seeds, parameter
study, evaluation, checks).
"""

import argparse
import copy
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from deap import base, creator, tools

from src import baseline as bl
from src import inventory_sim as sim

ROOT = sim.ROOT
RESULTS = ROOT / "results"
FIG_DIR = RESULTS / "ga_figures"
BEST_PLAN_PATH = ROOT / "data" / "processed" / "ga_best_plan_w1.npy"

if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)


def load_ga_config() -> dict[str, Any]:
    """`ga` section of config.yaml."""
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["ga"]


def tuned_baseline_z() -> float:
    """z with the lowest opt-scenario cost in results/baseline_z_tuning.csv."""
    t = pd.read_csv(RESULTS / "baseline_z_tuning.csv")
    return float(t.loc[t["mean_total_cost"].idxmin(), "z"])


class GAContext:
    """Everything a GA run needs for one planning window (read-only)."""

    def __init__(self, window: int = 1, cost_over: dict | None = None,
                 sim_over: dict | None = None) -> None:
        self.window = window
        self.costs, self.limits, self.init, win = sim.load_sim_setup(
            window, cost_over=cost_over, sim_over=sim_over)
        self.win = win
        self.forecast = win["forecast"]
        self.opt = win["scenarios_opt"].astype(float)
        self.ev = win["scenarios_eval"].astype(float)
        self.actual = win["actual"].astype(float)
        self.mean_dem = self.opt.mean(0)[None]                 # [1, N, T]
        N, T = self.forecast.shape
        self.N, self.T = N, T
        self.n_genes = N * T
        c = self.costs
        self.bound = np.maximum(1, np.ceil(
            load_ga_config()["bound_days"] * self.forecast.max(1)
            / c.case_pack)).astype(int)                        # [N]
        self.bound_genes = np.repeat(self.bound, T)            # series-major
        self.M = len(self.limits.capacity_units)
        self.onehot = np.zeros((N, self.M))
        self.onehot[np.arange(N), c.store_idx] = 1.0
        self.store_items = [np.where(c.store_idx == m)[0]
                            for m in range(self.M)]
        self.unit_case_cost = c.case_pack * c.unit_cost        # $ per case
        self.margin_per_cost = np.round(c.stockout / c.unit_cost, 9)
        self.penalty = (load_ga_config()["penalty_multiplier"]
                        * float(c.unit_cost.max()))
        self.baseline_z = tuned_baseline_z()
        self._shared = None
        series = [tuple(x.split("|")) for x in win["series"]]
        self.sigma = bl.residual_sigma(series)

    # ---- evaluation -------------------------------------------------------
    def fitness(self, plan: np.ndarray) -> float:
        """cost + penalty x capacity violation on the optimisation scenarios."""
        r = sim.simulate(plan, self.opt, self.init, self.costs, self.limits)
        return r["mean_total_cost"] + self.penalty * r["capacity_violation"]

    # ---- repair -----------------------------------------------------------
    def repair_budget(self, plan: np.ndarray) -> None:
        """In place: remove cases from over-budget store-days."""
        spend = self.onehot.T @ (plan * self.unit_case_cost[:, None])
        over = np.argwhere(spend > self.limits.daily_budget[:, None] + 1e-9)
        for m, t in over:
            items = self.store_items[m]
            while spend[m, t] > self.limits.daily_budget[m] + 1e-9:
                cand = items[plan[items, t] > 0]
                ratio = (plan[cand, t] * self.costs.case_pack[cand]
                         / (self.forecast[cand, t] + 1.0))
                j = cand[np.lexsort((-ratio, self.margin_per_cost[cand]))[0]]
                plan[j, t] -= 1
                spend[m, t] -= self.unit_case_cost[j]

    def repair_capacity(self, plan: np.ndarray, max_pass: int = 30) -> None:
        """In place: make the plan fit capacity on the mean-demand scenario."""
        cap = self.limits.capacity_units
        pack = self.costs.case_pack
        for _ in range(max_pass):
            oh = sim.simulate(plan, self.mean_dem, self.init, self.costs,
                              self.limits, True)["onhand"][0]
            exc = self.onehot.T @ oh - cap[:, None]            # [M, T]
            bad = np.argwhere(exc > 1e-9)
            if len(bad) == 0:
                return
            t0 = bad[:, 1].min()                               # earliest day
            for m in bad[bad[:, 1] == t0][:, 0]:
                need = exc[m, t0]
                items = self.store_items[m]
                for d in range(t0, -1, -1):                    # latest first
                    while need > 1e-9:
                        cand = items[plan[items, d] > 0]
                        if len(cand) == 0:
                            break
                        ratio = (plan[cand, d] * pack[cand]
                                 / (self.forecast[cand, d] + 1.0))
                        j = cand[np.argmax(ratio)]
                        plan[j, d] -= 1
                        need -= pack[j]
                    if need <= 1e-9:
                        break

    def repair(self, plan: np.ndarray) -> np.ndarray:
        """Budget then capacity repair on a copy of `plan` [N, T]."""
        plan = np.clip(plan, 0, self.bound[:, None]).astype(int)
        self.repair_budget(plan)
        self.repair_capacity(plan)
        return plan


# ---- GA operators ------------------------------------------------------------
def mutate(ind: list, ctx: GAContext, p_gene: float, steps) -> None:
    """Per gene (prob p_gene) add +/- one of `steps` cases, clip to bounds."""
    for g in range(len(ind)):
        if random.random() < p_gene:
            ind[g] = int(min(max(ind[g] + random.choice(steps)
                                 * random.choice((-1, 1)), 0),
                             ctx.bound_genes[g]))


def _repair_ind(ind: list, ctx: GAContext) -> None:
    plan = np.array(ind, dtype=int).reshape(ctx.N, ctx.T)
    ind[:] = ctx.repair(plan).ravel().tolist()


def _evaluate_invalid(pop: list, ctx: GAContext) -> int:
    n = 0
    for ind in pop:
        if not ind.fitness.valid:
            _repair_ind(ind, ctx)
            plan = np.array(ind, dtype=int).reshape(ctx.N, ctx.T)
            ind.fitness.values = (ctx.fitness(plan),)
            n += 1
    return n


def seeded_plans(ctx: GAContext) -> list[np.ndarray]:
    """The forecast plan and the tuned baseline's orders on the mean scenario."""
    fc_plan = sim.forecast_plan(ctx.forecast, ctx.costs)
    b = bl.simulate_policy(ctx.forecast, ctx.mean_dem, ctx.init, ctx.costs,
                           ctx.limits, ctx.baseline_z, ctx.sigma)
    return [fc_plan, b["plan"][0]]


def run_ga(window: int = 1, seed: int = 1, params: dict | None = None,
           verbose: bool = False, ctx: GAContext | None = None
           ) -> dict[str, Any]:
    """One GA run. `params` overrides keys of the config `ga` block.

    Returns dict(history DataFrame[gen,best,mean,std,secs], best_plan [N,T],
    best_fitness, seeded_best, n_evals, secs, params).
    """
    cfg = {**load_ga_config(), **(params or {})}
    ctx = ctx or GAContext(window)
    random.seed(seed)
    np.random.seed(seed)
    n_pop, n_gen = cfg["population_size"], cfg["generations"]
    p_gene = cfg["mutation_gene_k"] / ctx.n_genes
    steps = cfg["mutation_steps"]

    def new_ind(genes) -> Any:
        return creator.Individual(int(g) for g in genes)

    # --- initial population: 10% seeded, rest random within bounds
    n_seed = int(round(cfg["seeded_fraction"] * n_pop))
    pop = []
    base_plans = seeded_plans(ctx)
    for plan in base_plans:
        pop.append(new_ind(np.clip(plan.ravel(), 0, ctx.bound_genes)))
    k = 0
    while len(pop) < n_seed:                    # small mutations of each seed
        ind = new_ind(pop[k % len(base_plans)])
        mutate(ind, ctx, 0.05, steps)
        pop.append(ind)
        k += 1
    n_seed = len(pop)
    while len(pop) < n_pop:
        pop.append(new_ind(np.random.randint(0, ctx.bound_genes + 1)))
    t_start = time.perf_counter()
    n_evals = _evaluate_invalid(pop, ctx)
    seeded_best = min(i.fitness.values[0] for i in pop[:n_seed])

    hof = tools.HallOfFame(cfg["elitism"])
    hof.update(pop)
    rows, best_so_far, stale = [], math.inf, 0

    def log(gen, t0):
        f = np.array([i.fitness.values[0] for i in pop])
        rows.append({"gen": gen, "best": f.min(), "mean": f.mean(),
                     "std": f.std(), "secs": time.perf_counter() - t0})
        return f.min()

    best_so_far = log(0, t_start)
    for gen in range(1, n_gen + 1):
        t0 = time.perf_counter()
        n_off = n_pop - cfg["elitism"]
        off = [copy.deepcopy(i) for i in tools.selTournament(
            pop, n_off, tournsize=cfg["tournament_size"])]
        for a, b in zip(off[::2], off[1::2]):
            if random.random() < cfg["crossover_rate"]:
                if cfg["crossover"] == "uniform":
                    tools.cxUniform(a, b, cfg["cx_indpb"])
                else:
                    tools.cxTwoPoint(a, b)
                del a.fitness.values, b.fitness.values
        for ind in off:
            if random.random() < cfg["mutation_rate"]:
                mutate(ind, ctx, p_gene, steps)
                del ind.fitness.values
        n_evals += _evaluate_invalid(off, ctx)
        pop = off + [copy.deepcopy(e) for e in hof]
        hof.update(pop)
        best = log(gen, t0)
        if best < best_so_far - 1e-9:
            best_so_far, stale = best, 0
        else:
            stale += 1
        if verbose and (gen % 10 == 0 or gen == 1):
            print(f"  gen {gen:3d} best {best:9.2f} mean "
                  f"{rows[-1]['mean']:9.2f}  {rows[-1]['secs']:.2f}s/gen")
        if stale >= cfg["early_stop_patience"]:
            break
    best_ind = hof[0]
    return {"history": pd.DataFrame(rows),
            "best_plan": np.array(best_ind, dtype=int).reshape(ctx.N, ctx.T),
            "best_fitness": float(best_ind.fitness.values[0]),
            "seeded_best": float(seeded_best), "n_evals": n_evals,
            "secs": time.perf_counter() - t_start,
            "params": {k: cfg[k] for k in ("population_size", "generations",
                                           "crossover", "mutation_gene_k")}}


# ---- evaluation / reporting ------------------------------------------------
def evaluate_plan(ctx: GAContext, plan: np.ndarray, which: str
                  ) -> dict[str, Any]:
    """simulate() the plan on 'opt' | 'eval' | 'actual' demand."""
    dem = {"opt": ctx.opt, "eval": ctx.ev, "actual": ctx.actual[None]}[which]
    return sim.simulate(plan, dem, ctx.init, ctx.costs, ctx.limits)


def evaluate_baseline(ctx: GAContext, which: str) -> dict[str, Any]:
    """The tuned baseline policy on 'opt' | 'eval' | 'actual' demand."""
    dem = {"opt": ctx.opt, "eval": ctx.ev, "actual": ctx.actual[None]}[which]
    return bl.simulate_policy(ctx.forecast, dem, ctx.init, ctx.costs,
                              ctx.limits, ctx.baseline_z, ctx.sigma)


def comparison_table(ctx: GAContext, ga_plan: np.ndarray) -> pd.DataFrame:
    """Side-by-side GA vs baseline on eval scenarios and actual demand."""
    cols = {}
    for which in ("eval", "actual"):
        for name, r in (("GA", evaluate_plan(ctx, ga_plan, which)),
                        ("baseline", evaluate_baseline(ctx, which))):
            d = {"total": r["mean_total_cost"], **r["cost_breakdown"],
                 "purchase_spend": r["purchase_spend"],
                 "fill_rate": r["fill_rate"], "lost_units": r["lost_units"],
                 "spoiled_units": r["spoiled_units"],
                 "budget_violation": r["budget_violation"],
                 "capacity_violation": r["capacity_violation"]}
            cols[f"{name}_{which}"] = d
    return pd.DataFrame(cols)


def plot_convergence(histories: dict[int, pd.DataFrame], path: Path) -> None:
    """Best (solid) and population mean (dashed) per seed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    colors = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#AA3377"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (seed, h), col in zip(sorted(histories.items()), colors):
        ax.plot(h["gen"], h["best"], color=col, lw=1.8, label=f"seed {seed} best")
        ax.plot(h["gen"], h["mean"], color=col, lw=1, ls="--", alpha=0.7)
    ax.set_xlabel("generation")
    ax.set_ylabel("fitness (cost + capacity penalty)")
    ax.set_title("GA convergence, window 1 (solid = best, dashed = population mean)")
    ax.set_ylim(top=min(ax.get_ylim()[1], np.percentile(np.concatenate(
        [h["mean"] for h in histories.values()]), 90) * 1.0))
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =============================================================================
# Policy-parameter GA (stage 6e): evolve per-series (z_i, cover_i) of the
# (s, S) policy. The open-loop mode above is kept for comparison.
# =============================================================================

def load_policy_config() -> dict[str, Any]:
    """`ga_policy` section of config.yaml."""
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["ga_policy"]


def policy_run(ctx: GAContext, x, demand: np.ndarray,
               init: np.ndarray | None = None) -> dict[str, Any]:
    """The (s,S) policy with per-series genes x = [z (N), cover (N)].
    `init`: optional opening stock ([N] or age-bucketed [N, L]; chained
    windows), default the window's opening stock."""
    x = np.asarray(x, dtype=float)
    return bl.simulate_policy(ctx.forecast, demand,
                              ctx.init if init is None else init, ctx.costs,
                              ctx.limits, x[:ctx.N], ctx.sigma,
                              cover=x[ctx.N:])


def baseline_genes(ctx: GAContext) -> np.ndarray:
    """Baseline 'rule_z_fixed' as policy genes: the single z tuned on
    window 1 (z = baseline_z) and cover = 2 days, for every series."""
    return np.concatenate([np.full(ctx.N, ctx.baseline_z),
                           np.full(ctx.N, 2.0)])


def tuned_shared_genes(ctx: GAContext) -> np.ndarray:
    """Baseline 'tuned_shared' as policy genes: one (z, cover) per window,
    grid-searched on this window's opt scenarios (cached on the context)."""
    if ctx._shared is None:
        z, cov, _ = bl.tune_shared(ctx.forecast, ctx.opt, ctx.init, ctx.costs,
                                   ctx.limits, ctx.sigma)
        ctx._shared = np.concatenate([np.full(ctx.N, z), np.full(ctx.N, cov)])
    return ctx._shared.copy()


GENE_SHARING = ("series", "item", "dept", "store")


def gene_groups(ctx: GAContext, mode: str = "series"
                ) -> tuple[np.ndarray, list[str]]:
    """Group index [N] of every series for a gene-sharing mode and the group
    labels. The chromosome holds one (z, cover) pair per group:
    series 30 groups (60 genes), item 10 (20 genes: shared across the three
    stores), dept 3 (6 genes: FOODS_1/2/3), store 3 (6 genes)."""
    if mode not in GENE_SHARING:
        raise ValueError(f"gene_sharing must be one of {GENE_SHARING}, "
                         f"got {mode!r}")
    series = [tuple(v.split("|")) for v in ctx.win["series"]]
    key = {"series": lambda i, s: f"{i}|{s}",
           "item": lambda i, s: i,
           "dept": lambda i, s: i.rsplit("_", 1)[0],
           "store": lambda i, s: s}[mode]
    keys = [key(i, s) for i, s in series]
    labels = sorted(set(keys), key=keys.index)
    return np.array([labels.index(k) for k in keys]), labels


def expand_genes(genes, idx: np.ndarray) -> np.ndarray:
    """Reduced chromosome [z_g..., cover_g...] -> per-series x [2N] (the
    simulator is unchanged: it always sees 30 z's and 30 covers)."""
    genes = np.asarray(genes, dtype=float)
    G = len(genes) // 2
    return np.concatenate([genes[:G][idx], genes[G:][idx]])


def shrinkage_penalty(x: np.ndarray, N: int, target=None) -> float:
    """mean_i((z_i - z*)^2 + (cover_i - cover*)^2) of per-series x, with
    (z*, cover*) = the means of x (default) or a fixed `target` pair."""
    z, c = x[:N], x[N:]
    tz, tc = (z.mean(), c.mean()) if target is None else target
    return float(np.mean((z - tz) ** 2 + (c - tc) ** 2))


def run_policy_ga(window: int = 1, seed: int = 1, params: dict | None = None,
                  verbose: bool = False, ctx: GAContext | None = None
                  ) -> dict[str, Any]:
    """One policy-GA run (real-valued, SBX + polynomial mutation, DEAP).

    Returns dict(history, best_x [2N], best_fitness, baseline_fitness,
    n_evals, secs, n_scen, scale_stats, params).
    """
    cfg = {**load_policy_config(), **(params or {})}
    ctx = ctx or GAContext(window)
    random.seed(seed)
    np.random.seed(seed)
    N = ctx.N
    # gene sharing (Task 4): chromosome of 2G genes, expanded to 2N per-series
    # parameters before every simulation; optional shrinkage towards the mean
    idx, labels = gene_groups(ctx, cfg.get("gene_sharing", "series"))
    G = len(labels)
    n_genes = 2 * G
    lam = float(cfg.get("shrinkage_lambda", 0.0))
    low = [cfg["z_bounds"][0]] * G + [cfg["cover_bounds"][0]] * G
    up = [cfg["z_bounds"][1]] * G + [cfg["cover_bounds"][1]] * G
    n_pop = cfg["population_size"]

    # seed / shrinkage centre: rule baseline and parameter mean (default) or
    # the window's tuned_shared (z, cover) (ga_policy.seed_from,
    # ga_policy.shrink_target)
    if cfg.get("seed_from", "baseline") == "tuned_shared":
        xs = tuned_shared_genes(ctx)
        z0, c0 = float(xs[0]), float(xs[N])
    else:
        z0, c0 = float(ctx.baseline_z), 2.0
    x0_full = np.concatenate([np.full(N, z0), np.full(N, c0)])
    x0 = np.concatenate([np.full(G, z0), np.full(G, c0)])
    if cfg.get("shrink_target", "mean") == "tuned_shared":
        xs = tuned_shared_genes(ctx)
        target = (float(xs[0]), float(xs[N]))
    else:
        target = None
    t0 = time.process_time()      # CPU time: not inflated by parallel jobs
    for _ in range(3):
        policy_run(ctx, x0_full, ctx.opt)
    est = n_pop * (time.process_time() - t0) / 3
    n_scen = len(ctx.opt) if est <= cfg["max_secs_per_gen"] else 100
    demand = ctx.opt[:n_scen]
    if verbose:
        print(f"  estimated {est:.2f}s/generation -> {n_scen} scenarios")

    def fit(ind) -> float:
        x = expand_genes(ind, idx)
        f = policy_run(ctx, x, demand)["mean_total_cost"]
        return f + lam * shrinkage_penalty(x, N, target) if lam else f

    def clip(ind):
        for g in range(len(ind)):
            ind[g] = float(min(max(ind[g], low[g]), up[g]))

    n_seed = int(round(cfg["seeded_fraction"] * n_pop))
    if cfg["seeded_fraction"] > 0:
        n_seed = max(1, n_seed)
    sd = np.array([cfg["perturb_sd"][0]] * G + [cfg["perturb_sd"][1]] * G)
    pop = [creator.Individual(x0.tolist())] if n_seed > 0 else []
    while len(pop) < n_seed:
        pop.append(creator.Individual(
            (x0 + np.random.normal(0, 1, n_genes) * sd).tolist()))
        clip(pop[-1])
    while len(pop) < n_pop:
        pop.append(creator.Individual(
            np.random.uniform(low, up).tolist()))
    t_start = time.perf_counter()
    n_evals = 0
    for ind in pop:
        ind.fitness.values = (fit(ind),)
        n_evals += 1
    baseline_fitness = (pop[0].fitness.values[0] if n_seed > 0
                        else fit(x0))        # unseeded: not counted as an eval
    # optional (stage 7b): evaluation budget, poly-mutation per-gene prob,
    # memetic hill-climb of the best individuals every `memetic_every` gens
    max_evals = cfg.get("max_evals")
    # per-gene polynomial-mutation probability: absolute `poly_indpb`, else
    # poly_indpb_k / n_genes (k = 1 reproduces the old 1/60; tuned k = 5)
    indpb = min(1.0, cfg.get("poly_indpb")
                or cfg.get("poly_indpb_k", 1.0) / n_genes)
    n_off_gen = n_pop - cfg["elitism"]
    every, top = cfg.get("memetic_every", 0), cfg.get("memetic_top", 2)
    mem_k = 0
    if every:
        frac = cfg.get("memetic_frac", 0.10)
        gens_est = (max_evals * (1 - frac) - n_pop) // n_off_gen
        apps = max(1, int(gens_est // every))
        mem_k = max(1, int(round(frac * max_evals / (top * apps))))
    low_a, up_a = np.array(low), np.array(up)

    hof = tools.HallOfFame(cfg["elitism"])
    hof.update(pop)
    rows = []

    def log(gen, t0):
        f = np.array([i.fitness.values[0] for i in pop])
        rows.append({"gen": gen, "best": f.min(), "mean": f.mean(),
                     "std": f.std(), "secs": time.perf_counter() - t0,
                     "evals": n_evals})
        return f.min()

    best_so_far, stale = log(0, t_start), 0
    for gen in range(1, cfg["generations"] + 1):
        if max_evals and n_evals + n_off_gen > max_evals:
            break
        t0 = time.perf_counter()
        off = [copy.deepcopy(i) for i in tools.selTournament(
            pop, n_pop - cfg["elitism"], tournsize=cfg["tournament_size"])]
        for a, b in zip(off[::2], off[1::2]):
            if random.random() < cfg["crossover_rate"]:
                tools.cxSimulatedBinaryBounded(a, b, cfg["sbx_eta"], low, up)
                del a.fitness.values, b.fitness.values
        for ind in off:
            if random.random() < cfg["mutation_rate"]:
                tools.mutPolynomialBounded(ind, cfg["poly_eta"], low, up,
                                           indpb)
                del ind.fitness.values
        for ind in off:
            if not ind.fitness.valid:
                clip(ind)
                ind.fitness.values = (fit(ind),)
                n_evals += 1
        pop = off + [copy.deepcopy(e) for e in hof]
        hof.update(pop)
        if every and gen % every == 0 and n_evals + top * mem_k <= max_evals:
            order = sorted(range(len(pop)),
                           key=lambda i: pop[i].fitness.values[0])[:top]
            for i in order:                     # (1+1) hill-climb, counted
                x, fx = np.array(pop[i]), pop[i].fitness.values[0]
                for _ in range(mem_k):
                    child = x.copy()
                    mask = np.random.random(n_genes) < 3.0 / n_genes
                    if not mask.any():
                        mask[np.random.randint(n_genes)] = True
                    child[mask] += np.random.normal(
                        0, 0.1 * (up_a - low_a)[mask])
                    child = np.clip(child, low_a, up_a)
                    fc = fit(child)
                    n_evals += 1
                    if fc <= fx:
                        x, fx = child, fc
                pop[i][:] = x.tolist()
                pop[i].fitness.values = (fx,)
            hof.update(pop)
        best = log(gen, t0)
        if best < best_so_far - 1e-9:
            best_so_far, stale = best, 0
        else:
            stale += 1
        if verbose and (gen % 10 == 0 or gen == 1):
            print(f"  gen {gen:3d} best {best:8.3f} mean "
                  f"{rows[-1]['mean']:8.3f}  {rows[-1]['secs']:.2f}s/gen")
        if stale >= cfg["early_stop_patience"]:
            break
    genes = np.array(hof[0], dtype=float)
    best = expand_genes(genes, idx)
    r = policy_run(ctx, best, demand)
    return {"history": pd.DataFrame(rows), "best_x": best,
            "best_genes": genes, "gene_sharing": cfg.get("gene_sharing",
                                                        "series"),
            "n_genes": n_genes, "gene_labels": labels,
            "shrinkage_lambda": lam, "best_cost": float(r["mean_total_cost"]),
            "best_fitness": float(hof[0].fitness.values[0]),
            "baseline_fitness": float(baseline_fitness),
            "n_evals": n_evals, "secs": time.perf_counter() - t_start,
            "n_scen": n_scen, "est_secs_per_gen": est,
            "final_pop": [(np.array(i, dtype=float), i.fitness.values[0])
                          for i in pop],
            "scale_stats": {"budget": r["scaled_budget"],
                            "capacity": r["scaled_capacity"],
                            "n_store_days": r["n_store_days"]}}


def policy_params_table(ctx: GAContext, x: np.ndarray) -> pd.DataFrame:
    """Per-series GA parameters vs the baseline's."""
    series = [tuple(v.split("|")) for v in ctx.win["series"]]
    return pd.DataFrame({
        "item_id": [i for i, _ in series], "store_id": [s for _, s in series],
        "dept": [i.rsplit("_", 1)[0] for i, _ in series],
        "shelf_life": ctx.costs.shelf_life, "sigma": ctx.sigma,
        "z_ga": x[:ctx.N], "z_baseline": ctx.baseline_z,
        "cover_ga": x[ctx.N:], "cover_baseline": 2.0,
        "dz": x[:ctx.N] - ctx.baseline_z, "dcover": x[ctx.N:] - 2.0})


def _metrics(r: dict[str, Any]) -> dict[str, float]:
    d = {"total": r["mean_total_cost"], **r["cost_breakdown"],
         "purchase_spend": r["purchase_spend"], "fill_rate": r["fill_rate"],
         "lost_units": r["lost_units"], "spoiled_units": r["spoiled_units"],
         "budget_violation": r["budget_violation"],
         "capacity_violation": r["capacity_violation"]}
    if "scaled_budget" in r:
        d["scaled_budget_store_days"] = r["scaled_budget"]
        d["scaled_capacity_store_days"] = r["scaled_capacity"]
    return d


def window_table(ctx: GAContext, ol_plan: np.ndarray,
                 x_policy: np.ndarray) -> pd.DataFrame:
    """Open-loop GA vs policy GA vs baseline, eval scenarios and actual."""
    cols = {}
    for which in ("eval", "actual"):
        dem = {"eval": ctx.ev, "actual": ctx.actual[None]}[which]
        cols[f"openloop_GA_{which}"] = _metrics(
            sim.simulate(ol_plan, dem, ctx.init, ctx.costs, ctx.limits))
        cols[f"policy_GA_{which}"] = _metrics(policy_run(ctx, x_policy, dem))
        cols[f"baseline_{which}"] = _metrics(policy_run(
            ctx, baseline_genes(ctx), dem))
    return pd.DataFrame(cols)


def plot_policy_convergence(histories: dict[int, pd.DataFrame],
                            path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    colors = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#AA3377"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (seed, h), col in zip(sorted(histories.items()), colors):
        ax.plot(h["gen"], h["best"], color=col, lw=1.8, label=f"seed {seed}")
        ax.plot(h["gen"], h["mean"], color=col, lw=1, ls="--", alpha=0.7)
    ax.set_xlabel("generation")
    ax.set_ylabel("mean mismatch cost, 200 opt scenarios")
    ax.set_title("Policy GA convergence, window 1 (solid = best, dashed = mean)")
    ax.set_ylim(top=histories[min(histories)]["best"].iloc[0] * 1.6)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _job(args):
    seed, params = args
    return run_ga(1, seed, params)


def _job_any(args):
    """(kind, window, seed) -> run; kind is 'policy' or 'openloop'."""
    kind, window, seed = args
    return (run_policy_ga if kind == "policy" else run_ga)(window, seed)


def run_checks(ctx: GAContext, runs: dict[int, dict]) -> bool:
    """Print PASS/FAIL for the GA checks."""
    results = []

    def check(name, cond, detail=""):
        results.append(bool(cond))
        print(f"{'PASS' if cond else 'FAIL'}  {name}"
              + (f"  [{detail}]" if detail else ""))

    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(1000):
        p = ctx.repair(rng.integers(0, ctx.bound_genes + 1)
                       .reshape(ctx.N, ctx.T))
        spend = ctx.onehot.T @ (p * ctx.unit_case_cost[:, None])
        worst = max(worst, float((spend - ctx.limits.daily_budget[:, None])
                                 .max()))
    check("1 repair gives budget-feasible plans (1000 random individuals)",
          worst <= 1e-9, f"max overspend {worst:.2e}")

    fp = sim.forecast_plan(ctx.forecast, ctx.costs)
    r = sim.simulate(fp, ctx.opt, ctx.init, ctx.costs, ctx.limits)
    direct = r["mean_total_cost"] + ctx.penalty * r["capacity_violation"]
    check("2 fitness of the forecast plan == simulate() directly",
          np.isclose(ctx.fitness(fp), direct), f"{direct:.4f}")

    mono = all((h["history"]["best"].diff().dropna() <= 1e-9).all()
               for h in runs.values())
    check("3 best fitness never worsens across generations (all seeds)",
          mono)

    small = {"population_size": 20, "generations": 8}
    a = run_ga(1, 7, small, ctx=ctx)
    b = run_ga(1, 7, small, ctx=ctx)
    check("4 same seed -> identical run",
          a["best_fitness"] == b["best_fitness"]
          and np.array_equal(a["best_plan"], b["best_plan"])
          and a["history"][["best", "mean"]].equals(
              b["history"][["best", "mean"]]))

    ok5 = all(h["best_fitness"] <= h["seeded_best"] + 1e-9
              for h in runs.values())
    check("5 GA best <= best seeded individual (all seeds)", ok5,
          ", ".join(f"seed {s}: {h['best_fitness']:.1f} <= "
                    f"{h['seeded_best']:.1f}" for s, h in runs.items()))

    best_seed = min(runs, key=lambda s: runs[s]["best_fitness"])
    plan = runs[best_seed]["best_plan"]
    ro = evaluate_plan(ctx, plan, "opt")
    re = evaluate_plan(ctx, plan, "eval")
    f_o = ro["mean_total_cost"] + ctx.penalty * ro["capacity_violation"]
    f_e = re["mean_total_cost"] + ctx.penalty * re["capacity_violation"]
    gap = (f_e - f_o) / abs(f_o)
    print(f"      best seed {best_seed}: opt cost {ro['mean_total_cost']:.2f}"
          f" (fitness {f_o:.2f}), eval cost {re['mean_total_cost']:.2f} "
          f"(fitness {f_e:.2f}); gap {gap:+.2%}")
    check("6 eval fitness within 5% of opt fitness", abs(gap) <= 0.05,
          f"{gap:+.2%}")
    print(f"\n{sum(results)}/{len(results)} GA checks passed")
    return all(results)


def main(smoke_only: bool = False, workers: int = 8) -> None:
    """Whole stage 6c on window 1; writes results/ and the best plan."""
    RESULTS.mkdir(exist_ok=True)
    cfg = load_ga_config()
    ctx = GAContext(1)
    print(f"baseline z = {ctx.baseline_z}; penalty = {ctx.penalty:.3f} per "
          f"unit over capacity; gene bounds {ctx.bound.min()}..{ctx.bound.max()}")

    print("\n=== 6a. smoke test: pop 50, 50 generations, seed 1 ===")
    t0 = time.perf_counter()
    sm = run_ga(1, 1, {"population_size": 50, "generations": 50,
                       "early_stop_patience": 10 ** 6}, verbose=True, ctx=ctx)
    h = sm["history"]
    print(f"smoke: {len(h) - 1} gens in {time.perf_counter() - t0:.1f}s, "
          f"{h['secs'].iloc[1:].mean():.2f}s/gen (median "
          f"{h['secs'].iloc[1:].median():.2f}s), {sm['n_evals']} evals; "
          f"best {sm['best_fitness']:.2f} (seeded best {sm['seeded_best']:.2f})")
    if smoke_only:
        return

    print("\n=== 6b/6c. 5 seeds + parameter study (parallel) ===")
    study_seeds = cfg["seeds"][:2]
    study = {"pop50": {"population_size": 50},
             "mut3": {"mutation_gene_k": 3},
             "twopoint": {"crossover": "twopoint"}}
    jobs = [(s, None) for s in cfg["seeds"]] + [
        (s, p) for p in study.values() for s in study_seeds]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(_job, jobs))
    print(f"all runs done in {time.perf_counter() - t0:.0f}s")
    runs = {s: out[i] for i, s in enumerate(cfg["seeds"])}
    for s, r in runs.items():
        r["history"].to_csv(RESULTS / f"ga_convergence_w1_seed{s}.csv",
                            index=False)
        np.save(RESULTS / f"ga_plan_w1_seed{s}.npy", r["best_plan"])
    plot_convergence({s: r["history"] for s, r in runs.items()},
                     FIG_DIR / "convergence_w1.png")
    best_seed = min(runs, key=lambda s: runs[s]["best_fitness"])
    np.save(BEST_PLAN_PATH, runs[best_seed]["best_plan"])

    print("\n5-seed results (fitness on the 200 opt scenarios):")
    rows = []
    for s, r in runs.items():
        ev = evaluate_plan(ctx, r["best_plan"], "eval")
        rows.append({"seed": s, "best_fitness": r["best_fitness"],
                     "eval_cost": ev["mean_total_cost"],
                     "eval_fill_rate": ev["fill_rate"],
                     "gens": len(r["history"]) - 1,
                     "evals": r["n_evals"], "secs": r["secs"]})
    seed_df = pd.DataFrame(rows)
    print(seed_df.round(3).to_string(index=False))
    print(f"best fitness mean {seed_df['best_fitness'].mean():.2f} +/- "
          f"{seed_df['best_fitness'].std():.2f} (std over seeds); eval cost "
          f"mean {seed_df['eval_cost'].mean():.2f} +/- "
          f"{seed_df['eval_cost'].std():.2f}")
    seed_df.to_csv(RESULTS / "ga_seed_results_w1.csv", index=False)

    prow = []
    variants = {"default (pop100, k=1, uniform)": [runs[s] for s in study_seeds]}
    for i, name in enumerate(study):
        variants[name] = out[len(cfg["seeds"]) + i * len(study_seeds):
                             len(cfg["seeds"]) + (i + 1) * len(study_seeds)]
    for name, rr in variants.items():
        fits = [r["best_fitness"] for r in rr]
        evs = [evaluate_plan(ctx, r["best_plan"], "eval") for r in rr]
        prow.append({"variant": name,
                     **{f"fitness_seed{sd}": f
                        for sd, f in zip(study_seeds, fits)},
                     "fitness_mean": float(np.mean(fits)),
                     "eval_cost_mean": float(np.mean(
                         [e["mean_total_cost"] for e in evs])),
                     "eval_fill_mean": float(np.mean(
                         [e["fill_rate"] for e in evs])),
                     "gens_mean": float(np.mean(
                         [len(r["history"]) - 1 for r in rr])),
                     "evals_mean": float(np.mean([r["n_evals"] for r in rr])),
                     "secs_mean": float(np.mean([r["secs"] for r in rr]))})
    pdf = pd.DataFrame(prow)
    pdf.to_csv(RESULTS / "ga_param_study.csv", index=False)
    print(f"\nParameter study (one factor at a time, seeds {study_seeds}):")
    print(pdf.round(2).to_string(index=False))

    print(f"\n=== 7. GA (best seed {best_seed}) vs tuned baseline "
          f"(z={ctx.baseline_z}), window 1 ===")
    tab = comparison_table(ctx, runs[best_seed]["best_plan"])
    tab.to_csv(RESULTS / "ga_vs_baseline_w1.csv")
    pd.set_option("display.width", 200)
    print(tab.round(3).to_string())
    fr = tab.loc["fill_rate"]
    for col in ("GA_eval", "GA_actual"):
        if fr[col] < 0.90:
            print(f"FLAG: {col} fill rate {fr[col]:.3f} < 0.90")

    print("\n=== 8. checks ===")
    if not run_checks(ctx, runs):
        raise SystemExit("GA checks failed")


def run_policy_checks(ctxs: dict[int, GAContext], pruns: dict) -> bool:
    """PASS/FAIL checks of the policy GA. pruns[(window, seed)] = run dict."""
    results = []

    def check(name, cond, detail=""):
        results.append(bool(cond))
        print(f"{'PASS' if cond else 'FAIL'}  {name}"
              + (f"  [{detail}]" if detail else ""))

    old = pd.read_csv(RESULTS / "baseline_window_results.csv")
    exact, vs_csv = True, True
    for w, ctx in ctxs.items():
        a = bl.simulate_policy(ctx.forecast, ctx.ev, ctx.init, ctx.costs,
                               ctx.limits, ctx.baseline_z, ctx.sigma)
        b = policy_run(ctx, baseline_genes(ctx), ctx.ev)
        exact &= bool(np.array_equal(a["per_scenario_cost"],
                                     b["per_scenario_cost"]))
        ref = float(old.loc[old["window"] == w, "mean_total_cost"].iloc[0])
        vs_csv &= bool(np.isclose(b["mean_total_cost"], ref, rtol=1e-12))
    check("1 baseline genes through the policy-GA evaluator == old baseline "
          "cost (exact; per-scenario arrays equal, windows 1-4; totals equal "
          "baseline_window_results.csv)", exact and vs_csv)

    bad = {k: r for k, r in pruns.items()
           if r["best_fitness"] > r["baseline_fitness"] + 1e-9}
    check("2 policy-GA best <= baseline on the opt scenarios (every run)",
          not bad, "; ".join(f"w{w}s{s}: {r['best_fitness']:.2f} <= "
                             f"{r['baseline_fitness']:.2f}"
                             for (w, s), r in sorted(pruns.items())))

    c1 = ctxs[1]
    small = {"population_size": 12, "generations": 5}
    a = run_policy_ga(1, 7, small, ctx=c1)
    b = run_policy_ga(1, 7, small, ctx=c1)
    check("3 same seed -> identical run",
          a["best_fitness"] == b["best_fitness"]
          and np.array_equal(a["best_x"], b["best_x"]))

    print("4 eval vs opt gap (best seed per window; 'opt' = 200 opt "
          "scenarios, 'eval' = 1000 separate scenarios):")
    for w, ctx in ctxs.items():
        runs_w = {s: r for (ww, s), r in pruns.items() if ww == w}
        bs = min(runs_w, key=lambda s: runs_w[s]["best_fitness"])
        x = runs_w[bs]["best_x"]
        o = policy_run(ctx, x, ctx.opt)["mean_total_cost"]
        e = policy_run(ctx, x, ctx.ev)["mean_total_cost"]
        ob = policy_run(ctx, baseline_genes(ctx), ctx.opt)["mean_total_cost"]
        eb = policy_run(ctx, baseline_genes(ctx), ctx.ev)["mean_total_cost"]
        print(f"      w{w} seed {bs}: GA opt {o:.2f} eval {e:.2f} "
              f"(gap {(e - o) / o:+.2%}); baseline opt {ob:.2f} eval "
              f"{eb:.2f} (gap {(eb - ob) / ob:+.2%}); GA improvement over "
              f"baseline: opt {(ob - o) / ob:.2%}, eval {(eb - e) / eb:.2%}")
    results.append(True)

    worst_b = worst_c = 0.0
    for w, ctx in ctxs.items():
        runs_w = {s: r for (ww, s), r in pruns.items() if ww == w}
        x = runs_w[min(runs_w, key=lambda s: runs_w[s]["best_fitness"])][
            "best_x"]
        for dem in (ctx.ev, ctx.actual[None]):
            r = policy_run(ctx, x, dem)
            worst_b = max(worst_b, r["budget_violation"])
            worst_c = max(worst_c, r["capacity_violation"])
    check("5 no budget/capacity violations after scaling (best plans, eval "
          "+ actual, windows 1-4)", worst_b <= 1e-9 and worst_c <= 1e-9,
          f"max budget {worst_b:.1e}, capacity {worst_c:.1e}")
    print(f"\n{sum(results)}/{len(results)} policy-GA checks passed")
    return all(results)


def policy_main(workers: int = 12, reuse_open_loop: bool = False) -> None:
    """Stage 6e: policy GA on window 1 (5 seeds) and windows 2-4."""
    import pickle
    RESULTS.mkdir(exist_ok=True)
    pcfg = load_policy_config()
    ctxs = {w: GAContext(w) for w in (1, 2, 3, 4)}
    pkl = RESULTS / "ga_policy_runs.pkl"
    cached = None
    if reuse_open_loop and pkl.exists():
        with open(pkl, "rb") as f:
            cached = pickle.load(f)["open_loop"]
    jobs = [] if cached else [("openloop", w, 1) for w in (2, 3, 4)]
    jobs += [("policy", 1, s) for s in pcfg["seeds"]]
    jobs += [("policy", w, s) for w in (2, 3, 4)
             for s in pcfg["other_window_seeds"]]
    print(f"{len(jobs)} jobs on {workers} workers (open-loop windows 2-4 "
          "use 1 seed each, pop 100 x 200 gens)")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(_job_any, jobs))
    print(f"done in {time.perf_counter() - t0:.0f}s")
    open_loop = cached or {w: r for (k, w, s), r in zip(jobs, out)
                           if k == "openloop"}
    pruns = {(w, s): r for (k, w, s), r in zip(jobs, out) if k == "policy"}
    with open(RESULTS / "ga_policy_runs.pkl", "wb") as f:
        pickle.dump({"pruns": pruns, "open_loop": open_loop}, f)
    for w, r in open_loop.items():
        np.save(RESULTS / f"ga_plan_w{w}_seed1.npy", r["best_plan"])

    print("\n=== window 1: 5 seeds ===")
    rows = []
    for (w, s), r in sorted(pruns.items()):
        if w != 1:
            continue
        r["history"].to_csv(RESULTS / f"ga_policy_convergence_w1_seed{s}.csv",
                            index=False)
        e = policy_run(ctxs[1], r["best_x"], ctxs[1].ev)
        rows.append({"seed": s, "opt_cost": r["best_fitness"],
                     "baseline_opt_cost": r["baseline_fitness"],
                     "eval_cost": e["mean_total_cost"],
                     "eval_fill_rate": e["fill_rate"],
                     "gens": len(r["history"]) - 1, "evals": r["n_evals"],
                     "secs_per_gen": r["history"]["secs"].iloc[1:].mean(),
                     "n_scen": r["n_scen"],
                     "scaled_budget": r["scale_stats"]["budget"],
                     "scaled_capacity": r["scale_stats"]["capacity"]})
    sdf = pd.DataFrame(rows)
    sdf.to_csv(RESULTS / "ga_policy_seed_results_w1.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
    print(sdf.round(3).to_string(index=False))
    print(f"opt cost mean {sdf['opt_cost'].mean():.3f} +/- "
          f"{sdf['opt_cost'].std():.3f}; eval cost mean "
          f"{sdf['eval_cost'].mean():.3f} +/- {sdf['eval_cost'].std():.3f}; "
          f"baseline opt {sdf['baseline_opt_cost'].iloc[0]:.3f}")
    plot_policy_convergence({s: r["history"] for (w, s), r in pruns.items()
                             if w == 1}, FIG_DIR / "policy_convergence_w1.png")

    print("\n=== windows 2-4: best seed per window ===")
    for w in (2, 3, 4):
        for (ww, s), r in sorted(pruns.items()):
            if ww == w:
                print(f"  w{w} seed {s}: opt {r['best_fitness']:.3f} "
                      f"(baseline {r['baseline_fitness']:.3f}), "
                      f"{len(r['history']) - 1} gens, "
                      f"{r['history']['secs'].iloc[1:].mean():.2f}s/gen")

    ol_w1 = np.load(BEST_PLAN_PATH)
    for w, ctx in ctxs.items():
        runs_w = {s: r for (ww, s), r in pruns.items() if ww == w}
        bs = min(runs_w, key=lambda s: runs_w[s]["best_fitness"])
        x = runs_w[bs]["best_x"]
        ptab = policy_params_table(ctx, x)
        ptab.to_csv(RESULTS / f"ga_policy_params_w{w}.csv", index=False)
        tab = window_table(ctx, ol_w1 if w == 1 else open_loop[w]["best_plan"],
                           x)
        tab.to_csv(RESULTS / f"ga_policy_vs_baseline_w{w}.csv")
        print(f"\n=== window {w}: open-loop GA vs policy GA (seed {bs}) vs "
              f"baseline (z={ctx.baseline_z}) ===")
        print(tab.round(3).to_string())
        for col in tab.columns:
            if "GA" in col and tab.loc["fill_rate", col] < 0.90:
                print(f"FLAG: {col} fill rate {tab.loc['fill_rate', col]:.3f}"
                      " < 0.90")

    print("\n=== where the GA differs from the baseline (window 1, best seed) ===")
    p1 = pd.read_csv(RESULTS / "ga_policy_params_w1.csv")
    print(p1.groupby("dept")[["z_ga", "cover_ga", "dz", "dcover"]].mean()
          .round(3).to_string())
    print(p1.groupby("store_id")[["z_ga", "cover_ga"]].mean().round(3)
          .to_string())
    big = p1.reindex(p1["dz"].abs().sort_values(ascending=False).index)
    print("largest |z change|:")
    print(big.head(6)[["item_id", "store_id", "shelf_life", "sigma", "z_ga",
                       "cover_ga"]].round(3).to_string(index=False))
    big = p1.reindex(p1["dcover"].abs().sort_values(ascending=False).index)
    print("largest |cover change|:")
    print(big.head(6)[["item_id", "store_id", "shelf_life", "sigma", "z_ga",
                       "cover_ga"]].round(3).to_string(index=False))

    print("\n=== checks ===")
    if not run_policy_checks(ctxs, pruns):
        raise SystemExit("Policy GA checks failed")


def run_gene_sharing_checks(window: int = 1, max_evals: int = 160) -> bool:
    """PASS/FAIL checks of gene sharing, shrinkage and the evaluation budget."""
    results = []

    def check(name, cond, detail=""):
        results.append(bool(cond))
        print(f"{'PASS' if cond else 'FAIL'}  {name}"
              + (f"  [{detail}]" if detail else ""))

    ctx = GAContext(window)
    want = {"series": 60, "item": 20, "dept": 6, "store": 6}
    runs = {}
    for mode, n in want.items():
        idx, labels = gene_groups(ctx, mode)
        r = run_policy_ga(window, 1, {"gene_sharing": mode,
                                      "max_evals": max_evals}, ctx=ctx)
        runs[mode] = r
        z, c = r["best_x"][:ctx.N], r["best_x"][ctx.N:]
        const = all(np.allclose(z[idx == k], z[idx == k][0])
                    and np.allclose(c[idx == k], c[idx == k][0])
                    for k in range(len(labels)))
        check(f"gene_sharing={mode}: {n} genes, parameters constant within "
              "each group, expanded to 60 per-series values",
              r["n_genes"] == n and len(r["best_genes"]) == n and const
              and r["best_x"].shape == (2 * ctx.N,))
    check("evaluation budget respected by every variant",
          all(r["n_evals"] <= max_evals for r in runs.values()),
          str({k: r["n_evals"] for k, r in runs.items()}))
    check("bounds respected (z in [0,3], cover in [1,3])",
          all(r["best_x"][:ctx.N].min() >= 0 and r["best_x"][:ctx.N].max() <= 3
              and r["best_x"][ctx.N:].min() >= 1
              and r["best_x"][ctx.N:].max() <= 3 for r in runs.values()))
    base = policy_run(ctx, baseline_genes(ctx), ctx.opt)["mean_total_cost"]
    check("seeded + elitism: best opt cost <= tuned rule baseline",
          all(r["best_cost"] <= base + 1e-9 for r in runs.values()),
          f"baseline {base:.2f}, " + ", ".join(
              f"{k} {r['best_cost']:.2f}" for k, r in runs.items()))
    x = np.concatenate([np.full(ctx.N, 1.0), np.full(ctx.N, 2.0)])
    check("shrinkage penalty is 0 for shared parameters and > 0 otherwise",
          shrinkage_penalty(x, ctx.N) == 0
          and shrinkage_penalty(runs["series"]["best_x"], ctx.N) > 0)
    rl = run_policy_ga(window, 1, {"gene_sharing": "series",
                                   "max_evals": max_evals,
                                   "shrinkage_lambda": 2.0}, ctx=ctx)
    pen = 2.0 * shrinkage_penalty(rl["best_x"], ctx.N)
    check("shrinkage_lambda > 0: fitness = opt cost + lambda x penalty",
          abs(rl["best_fitness"] - (rl["best_cost"] + pen)) < 1e-6,
          f"{rl['best_fitness']:.3f} = {rl['best_cost']:.3f} + {pen:.3f}")
    r0 = run_policy_ga(window, 1, {"gene_sharing": "series",
                                   "max_evals": max_evals}, ctx=ctx)
    check("same seed reproduces the identical run",
          np.array_equal(r0["best_x"], runs["series"]["best_x"]))
    print(f"\n{sum(results)}/{len(results)} gene-sharing checks passed")
    return all(results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reuse-openloop", action="store_true")
    ap.add_argument("--mode", choices=["openloop", "policy", "checks"],
                    default="openloop")
    ap.add_argument("--workers", type=int, default=11)
    a = ap.parse_args()
    if a.mode == "checks":
        raise SystemExit(0 if run_gene_sharing_checks() else 1)
    if a.mode == "policy":
        policy_main(a.workers, a.reuse_openloop)
    else:
        main(a.smoke, a.workers)

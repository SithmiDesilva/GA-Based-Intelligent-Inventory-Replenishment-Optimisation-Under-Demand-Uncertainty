# Stage 7 - experiments report

Cost = fixed + holding + stockout + spoilage (purchase spend is reported, not a cost). Goodwill 0.2 x price per lost unit is an ASSUMPTION. All GA runs use the saved policy-GA settings (pop 60, 100 generations, 5860 evaluations). Window 1 unless stated.

## 1. Significance (1000 eval scenarios, paired)

| Window | Policy GA vs baseline: improvement | mean diff [95% CI] | GA cheaper in | Policy GA vs open-loop GA: improvement |
|---|---|---|---|---|
| 1 | 13.5% | 25.3 [24.4, 26.3] | 96.0% of scenarios | 55.8% (100% of scenarios) |
| 2 | 14.1% | 26.3 [25.3, 27.4] | 94.7% of scenarios | 57.4% (100% of scenarios) |
| 3 | 9.8% | 18.4 [17.5, 19.4] | 90.2% of scenarios | 54.7% (100% of scenarios) |
| 4 | 10.9% | 20.7 [19.8, 21.5] | 96.1% of scenarios | 57.3% (100% of scenarios) |

Across the 5 window-1 seeds the policy-GA improvement over the baseline is 11.1% +/- 1.9% (95% CI [8.7, 13.5], seeds: 13.51;8.30;11.60;11.56;10.50). Wilcoxon p < 1e-50 in every window (see stats_tests.csv).

**Interpretation**
- The policy GA beats the tuned (s,S) baseline in all 4 windows (9.8-14.1%); the paired CIs exclude 0 and the GA is cheaper in 90-96% of scenarios.
- The open-loop GA is far worse than both (about 2x the cost): a fixed plan cannot react to realised demand, the policy can.
- Seeds differ (std 1.9 points, range 8.3-13.5%), so single-seed figures should carry that uncertainty; all 5 seeds win.
- The scenario-level test treats scenarios as independent draws of one forecast window; it says nothing about forecast error outside the 4 test weeks (only 4 windows).
- Window 3 has the smallest gain (9.8%; GA cheaper in 90.2% of scenarios).

## 2. Is the GA worth it? (same 60-gene encoding, same 200 opt scenarios, 5860 evaluations, 3 seeds)

| Method | opt cost | eval cost | evals to reach baseline (192.1) | evals to 5% better |
|---|---|---|---|---|
| GA | 166.8 +/- 5.2 | 166.7 +/- 4.9 | 60 | 717 |
| Random search | 193.7 +/- 1.9 | 191.6 +/- 2.9 | 1232 | never |
| (1+1) hill climber, from baseline | 156.9 +/- 1.1 | 158.4 +/- 1.6 | 1 | 78 |
| (1+1) hill climber, random start | 161.2 +/- 1.8 | 163.3 +/- 1.9 | 200 | 369 |
| Grid: shared z, cover | 179.0 +/- 0.0 | 174.4 +/- 0.0 | 817 | 1138 |

GA and the hill climber from the baseline start from the baseline (GA: 10% seeded population), so reaching the baseline cost is immediate for them.

**Interpretation**
- Random search never gets 5% below the baseline: in 60 dimensions uniform sampling is hopeless.
- The shared-(z, cover) grid search, a better-tuned baseline, already gains about 7% (opt 179 vs 192).
- The simple (1+1) hill climber beats the GA at equal budget (158.4 vs 166.7 eval cost) and reaches 5% better in about 80 evaluations vs about 700 for the GA; even from a random start it beats the GA.
- So on this encoding the population-based search is NOT shown to be worth its cost; the GA's value is in per-series policy parameters, which a local search finds as well. The GA settings (pop 60, 100 gens) were not tuned here; stage 7b below tunes them and adds a memetic GA.
- 3 seeds only; the hill-climber advantage (about 8 cost units, 5%) is larger than its own seed spread (1-2) but similar to the GA's (5), so treat the size with caution; the direction is the same in all 3 seeds.

## 2b. GA tuning and memetic GA (window 1; 5860-evaluation budget; 3 seeds; opt cost on the 200 optimisation scenarios)

GA tuning: population {20, 40} x polynomial-mutation per-gene probability {1/60, 5/60} x SBX eta {5, 15}; every run stops at the budget (5852-5854 evaluations). The best mean opt cost is selected.

| Population | Mutation/gene | SBX eta | opt cost mean +/- std | eval cost | selected |
|---|---|---|---|---|---|
| 40 | 5/60 | 5 | 162.4 +/- 2.4 | 163.0 | yes |
| 40 | 1/60 | 15 | 162.4 +/- 3.0 | 163.7 |  |
| 40 | 5/60 | 15 | 163.2 +/- 1.4 | 164.5 |  |
| 20 | 5/60 | 15 | 163.5 +/- 3.8 | 164.7 |  |
| 40 | 1/60 | 5 | 165.1 +/- 2.2 | 165.2 |  |
| 20 | 1/60 | 5 | 165.1 +/- 1.7 | 166.4 |  |
| 20 | 5/60 | 5 | 165.8 +/- 1.2 | 166.3 |  |
| 20 | 1/60 | 15 | 167.8 +/- 0.3 | 167.1 |  |

Memetic GA = the tuned GA plus a (1+1) hill climb of the 2 best individuals every 10 generations (23 evaluations each, 598 evaluations = 10.2% of the budget, counted in the 5844 total).

| Setting | Method | opt cost | eval cost | evals to 5% better than baseline |
|---|---|---|---|---|
| default | GA | 166.8 +/- 5.2 | 166.7 +/- 4.9 | 717 |
| default (baseline 192.1) | (1+1) hill climber, from baseline | 156.9 +/- 1.1 | 158.4 +/- 1.6 | 78 |
| default | (1+1) hill climber, random start | 161.2 +/- 1.8 | 163.3 +/- 1.9 | 369 |
| default | GA tuned (pop 40, mut 5/60, SBX eta 5) | 162.4 +/- 2.4 | 163.0 +/- 2.1 | 420 |
| default | Memetic GA | 161.9 +/- 2.7 | 162.9 +/- 4.0 | 400 |
| default | GA tuned, unseeded start | 164.7 +/- 0.4 | 166.4 +/- 1.2 | 572 |
| budget ratio 1.2 (baseline 272.3) | (1+1) hill climber, from baseline | 241.1 +/- 7.2 | 243.4 +/- 7.6 | 278 |
| budget ratio 1.2 | (1+1) hill climber, random start | 250.8 +/- 6.0 | 253.6 +/- 6.4 | 2006 |
| budget ratio 1.2 | GA tuned (pop 40, mut 5/60, SBX eta 5) | 240.5 +/- 2.3 | 244.4 +/- 2.3 | 927 |
| budget ratio 1.2 | Memetic GA | 238.7 +/- 11.8 | 241.9 +/- 11.4 | 826 |

**When and why local search competes, and what the GA adds**

At the default setting the (1+1) hill climber started from the baseline is still the best method: every one of its 3 seeds (155.8-157.8) beats every tuned-GA and memetic-GA seed (159.6-165.0). Tuning helped the GA (166.8 -> 162.4) but the top three configurations are within 0.9 cost units, less than their seed std (1.4-3.0), so the choice among them is not significant. The memetic step did not help at the default setting (161.9 vs 162.4, within noise). The plausible reason (not tested separately) is that the cost surface around the tuned baseline is smooth, so small coordinated steps on 60 parameters keep improving it, and local search spends every evaluation on exploiting that, while the GA also pays for population diversity.

With a tighter budget constraint (daily_budget_ratio 1.2; series interact more through the shared store budget) the ranking is no longer clear: hill climber 241.2 +/- 7.2, tuned GA 240.5 +/- 2.3, memetic GA 238.7 +/- 11.8 (seed ranges overlap; 3 seeds cannot separate them). Two differences are visible: the plain GA has the smallest seed spread, and the hill climber started from a random point (250.8) is clearly worse than the GA's, whose population was seeded from the baseline (a not like-for-like comparison; an unseeded GA was run only at the default setting). The memetic GA found the single best run (226.7) and also the worst (250.3).

What the GA adds, as far as these runs show: (a) Less reliance on a good start: the tuned GA without seeding reaches 164.7 +/- 0.4 vs 162.4 with it, i.e. it loses little; but at the default setting the random-start hill climber (161.2) is still better than the unseeded GA. (b) Alternative plans: the final populations contain 22-32 distinct plans within 2% of the best, but they differ from it by only 0.02-0.04 per gene (a converged cluster of minor variants, not different plans); independent hill-climber runs ended at plans about 0.32 per gene apart at similar cost (155.8-157.8), so restarts, not the GA population, gave the real alternatives here. (c) Robustness: the GA's seed std is lower than the hill climber's only in the tight-budget setting (2.3 vs 7.2); at the default setting it is higher (2.4 vs 1.1).

Conclusion: on this problem the GA is competitive, not superior. A simple local search from a good start is cheaper and better at the default setting, and the evidence for a GA advantage under tighter constraints is within seed noise (3 seeds, one window).

## 2c. Numerical methods (window 1; same 60 genes, 200 opt scenarios, budget 5860 evaluations; random starts = 3 seeds, plus one run from the baseline)

| Method | opt cost | eval cost | evaluations used | evals to 5% better than baseline | stopped because |
|---|---|---|---|---|---|
| Newsvendor (analytical) | 189.3 | 187.6 | 1 | never |  |
| L-BFGS-B (eps 1e-8), random starts | 243.9 +/- 8.8 | 242.4 +/- 8.2 | 61 | never | gradient exactly 0 -> converged at the start (61 evaluations) |
| L-BFGS-B (eps 1e-8), baseline start | 192.1 | 187.6 | 61 | never | gradient exactly 0 at the baseline (61 evaluations) |
| L-BFGS-B (eps 0.05), random starts | 192.5 +/- 6.2 | 190.2 +/- 5.2 | 4658 | never | line-search failure (ABNORMAL) in 2 of 3 random starts, budget in the others |
| L-BFGS-B (eps 0.05), baseline start | 183.1 | 181.4 | 5860 | never | budget exhausted |
| Nelder-Mead, random starts | 238.9 +/- 11.0 | 238.0 +/- 9.3 | 5860 | never | budget exhausted |
| Nelder-Mead, baseline start | 187.6 | 184.3 | 5860 | never | budget exhausted |
| Powell, random starts | 162.0 +/- 0.6 | 162.2 +/- 0.7 | 5036 | 833 | converged (4-5 iterations) |
| Powell, baseline start | 162.6 | 163.6 | 4287 | 405 | converged (4-5 iterations) |
| SPSA, random starts | 159.7 +/- 0.6 | 161.4 +/- 1.7 | 5860 | 294 | budget exhausted |
| SPSA, baseline start | 161.1 | 160.2 | 5860 | 361 | budget exhausted |
| (1+1) hill climber, from baseline | 156.9 +/- 1.1 | 158.4 +/- 1.6 | 5860 | 78 |  |
| GA tuned (pop 40, mut 5/60, SBX eta 5) | 162.4 +/- 2.4 | 163.0 +/- 2.1 | 5854 | 420 |  |
| Memetic GA | 161.9 +/- 2.7 | 162.9 +/- 4.0 | 5844 | 400 |  |

Newsvendor: z_i = Phi^-1(CR), CR = underage / (underage + overage); underage = stockout cost per unit; overage = holding x (shelf life / 2) + spoilage cost / shelf life (crude approximation: a surplus unit waits half its shelf life and expires with probability 1/shelf life); cover = 2. It gives z between 0.77 and 1.30. SPSA: gains a_k = a/(k+1+A)^0.602, c_k = 0.1/(k+1)^0.101 on [0,1]-scaled genes, a set from 5 initial gradient estimates (counted); the best evaluated point is reported. Nelder-Mead uses scipy's adaptive variant; all scipy methods use default tolerances, bounds, and the budget enforced in the objective. The 20 runs took about 29 minutes (more than the 11-14 minutes estimated before the run, because evaluations are slower when 12 workers run at once).

**Interpretation**
- The analytical newsvendor answer (189.3 opt, 187.6 eval, 1 evaluation) is only 1.5% better than the tuned baseline (192.1; 187.6 eval): safety stock alone is a small part of the gain, the rest comes from per-series cover and order timing, which the formula ignores (fixed cost, shared budget).
- Gradient-based search fails on this objective: the finite-difference gradient at eps 1e-8 is exactly zero in all 60 genes (demand and orders are whole numbers, so the cost is piecewise constant), so L-BFGS-B stops after 61 evaluations at its start point. With eps 0.05 the gradient is informative (5% zeros) but the staircase breaks the line search (ABNORMAL stop in 2 of 3 random starts; the staircase is the likely cause, not tested separately): 192.5 +/- 6.2, no better than the baseline. The landscape slice (landscape_slice.png) is a rugged staircase with jumps of 1-3 cost units on a range of about 6.5.
- Derivative-free: Powell converges in about 5000 evaluations to 162.0 +/- 0.6, the same as the tuned GA (162.4) and memetic GA (161.9); Nelder-Mead does not work in 60 dimensions (238.9 +/- 11.0 from random starts, 187.6 from the baseline).
- SPSA is the best random-start numerical method: 159.7 +/- 0.6 (eval 161.4), about 2.7 below the tuned GA on average and the fastest to reach 5% better than the baseline (about 290 evaluations); but the seed ranges overlap (SPSA 158.9-160.1, tuned GA 159.6-164.1), and the (1+1) hill climber from the baseline (155.8-157.8) is still better than every numerical method.
- Gradient-based and analytical methods fail on this piecewise-constant, simulation-based objective. The GA is competitive with the best derivative-free methods (SPSA, Powell, local search), though not uniquely superior on this smooth policy encoding. Its advantage is robustness from a population, which matters more as constraints couple the series.

## 3. Sensitivity to cost assumptions (2 seeds; baseline z re-tuned per setting; improvement = eval-cost gain over that baseline)

| Factor | Level | Baseline z | Baseline eval cost | GA eval cost | Improvement (min-max) |
|---|---|---|---|---|---|
| daily_budget_ratio | 1.2 | 1 | 272.4 | 248.5 | 8.8% (8.4-9.1) |
| daily_budget_ratio | 2 | 1 | 175.2 | 155.0 | 11.5% (10.5-12.5) |
| default | default | 1.28 | 187.6 | 167.2 | 10.9% (8.3-13.5) |
| goodwill_ratio | 0 | 0.5 | 178.5 | 154.6 | 13.4% (13.2-13.5) |
| goodwill_ratio | 0.5 | 1.28 | 198.1 | 177.9 | 10.2% (10.2-10.2) |
| order_fixed_cost | 0.5 | 1.28 | 119.3 | 105.2 | 11.8% (11.3-12.3) |
| order_fixed_cost | 2 | 0.5 | 325.4 | 269.5 | 17.2% (16.3-18.1) |
| unit_cost_ratio | 0.6 | 1.28 | 186.3 | 167.6 | 10.0% (9.9-10.1) |
| unit_cost_ratio | 0.8 | 1 | 187.4 | 163.2 | 12.9% (12.3-13.5) |

**Interpretation**
- The GA beats the re-tuned baseline in every setting (8.8-17.2%); the conclusion does not hinge on one assumption.
- The largest gain is with a high fixed order cost (2.0: 17%), where choosing when to order matters most; the smallest is with a tight budget (1.2: 8.8%), where scaling dominates.
- Goodwill 0 (13%) vs 0.5 (10%) and unit cost ratio change the gain by only 1-3 points, comparable to the 2-seed spread (about 5 points at the default setting).
- Except for the fixed cost 2.0 setting, differences between levels are within seed noise; do not rank them.
- The baseline's tuned z moves between 0.5 and 1.28, confirming the baseline needs retuning per setting (it was).

## 4. Uncertainty level (residuals x scale, new scenario sets with the same seeds; sigma scaled too; 2 seeds)

| Scale | Baseline z | Baseline eval cost | GA eval cost | Improvement | Saving |
|---|---|---|---|---|---|
| 0.5 | 1.28 | 136.7 | 106.7 | 21.9% | 29.9 |
| 1 | 1.28 | 187.6 | 167.2 | 10.9% | 20.5 |
| 1.5 | 1 | 286.1 | 262.2 | 8.3% | 23.9 |

**Interpretation**
- Costs rise steeply with uncertainty for both methods (137 -> 188 -> 286 for the baseline).
- The relative GA advantage shrinks as uncertainty grows (22% -> 11% -> 8%), while the absolute saving stays at about 20-30 cost units.
- At low uncertainty a per-series tuned safety level can trim buffers; at high uncertainty everything needs large buffers and the gap narrows.
- Fill rates stay about equal between GA and baseline (0.975-0.998), so the saving comes from cheaper ordering.
- Only residual scale was varied; forecast bias or different demand distributions were not tested.

## 5. Final summary

results/final_summary.csv has window x method x (eval, actual) with all cost components, purchase spend, fill rate, lost and spoiled units. Figures: main_total_cost.png, cost_components_stacked.png, fill_rate.png, policy_params_heatmap.png, method_convergence.png, sensitivity.png, uncertainty.png (results/legacy_shared_split/figures/).

**Interpretation**
- Ranking is the same in every window on the eval scenarios: policy GA < baseline << open-loop GA.
- On the single actual demand the ranking holds except that the policy-GA advantage is small in window 3 (203 vs 212).
- The open-loop GA falls below fill rate 0.90 on actual demand in windows 3 and 4; the policy methods stay at 0.96-0.998.
- The GA's z_i and cover_i vary a lot by series and by window (heatmap), so part of the gain may be window-specific tuning rather than a stable rule.
- Caveat: model costs (goodwill 0.2, order cost, shelf lives) are assumptions, not M5 data.

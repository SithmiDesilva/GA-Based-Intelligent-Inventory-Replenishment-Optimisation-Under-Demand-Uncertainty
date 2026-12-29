# Experiments report (revised pipeline)

All numbers are produced by `python -m src.experiments` from `results/experiments_cache.pkl`; nothing is edited by hand. Costs are totals over the four 7-day test windows (2016-04-25 to 2016-05-22) for the 30 series unless stated. Actual demand is used only to score the final policies; fitting and grid search use the 200 optimisation scenarios and the final GA variant is chosen from optimisation / evaluation scenario cost.

## 1. Opt / eval scenario independence (Task 2)

Residual blocks for the optimisation scenarios come from the cross-validation folds, those for the evaluation scenarios from the validation residuals only (`scenarios.residual_split: disjoint`). A block never straddles two sources, so no source day is shared. Overlap per store and window (share of evaluation store-blocks equal to an optimisation block; share of evaluation source days that are also optimisation days):

| window | store | opt_distinct_blocks | eval_distinct_blocks | identical_block_pct | shared_day_pct |
|---|---|---|---|---|---|
| 1 | CA_1 | 60 | 22 | 0.0 | 0.0 |
| 1 | TX_1 | 62 | 22 | 0.0 | 0.0 |
| 1 | WI_1 | 60 | 22 | 0.0 | 0.0 |
| 2 | CA_1 | 65 | 22 | 0.0 | 0.0 |
| 2 | TX_1 | 64 | 22 | 0.0 | 0.0 |
| 2 | WI_1 | 63 | 22 | 0.0 | 0.0 |
| 3 | CA_1 | 60 | 22 | 0.0 | 0.0 |
| 3 | TX_1 | 64 | 22 | 0.0 | 0.0 |
| 3 | WI_1 | 63 | 22 | 0.0 | 0.0 |
| 4 | CA_1 | 61 | 22 | 0.0 | 0.0 |
| 4 | TX_1 | 65 | 22 | 0.0 | 0.0 |
| 4 | WI_1 | 64 | 22 | 0.0 | 0.0 |

Before the fix (`shared`): 82-96% of evaluation store-blocks were identical to an optimisation block. Caveat: the disjoint evaluation set has only 22 distinct source blocks per store (the 28 validation days), so the 1000 evaluation scenarios contain far fewer independent draws than 1000; the primary tests therefore use actual demand per series.

## 2. Primary result: actual-demand cost (Tasks 2, 3)

Total cost on the actual demand of each window. Search methods show the run with the lowest optimisation cost in each window; `total_seedmean` is the mean over all seeds (windows summed).
`evals_per_window` = simulations of the 200-scenario optimisation set used per run and window (rule_z_fixed: its z grid, tuned once on window 1; tuned_shared: 13 x 9 grid; search methods: the evaluation budget). `ga:dept_seeded` is an extra experiment added after the main design (see section 3).

| method | w1 | w2 | w3 | w4 | total | total_seedmean | evals_per_window | runs_per_window |
|---|---|---|---|---|---|---|---|---|
| rule_z_fixed (baseline) | 152.16 | 172.89 | 223.11 | 170.35 | 718.51 | 718.51 | 8.00 | 1.00 |
| tuned_shared (baseline) | 123.15 | 145.10 | 180.28 | 157.30 | 605.83 | 605.83 | 117.00 | 1.00 |
| ga:series | 138.17 | 136.40 | 199.83 | 158.12 | 632.53 | 652.41 | 5854.00 | 3.50 |
| ga:item | 136.08 | 135.50 | 216.33 | 173.29 | 661.19 | 628.84 | 5854.00 | 3.50 |
| ga:dept | 133.00 | 146.64 | 176.45 | 161.16 | 617.26 | 622.65 | 5854.00 | 3.50 |
| ga:store | 137.32 | 154.44 | 192.91 | 153.43 | 638.11 | 633.08 | 5854.00 | 3.50 |
| ga:series_lam0.5 | 146.27 | 146.23 | 191.02 | 145.13 | 628.65 | 647.36 | 5854.00 | 3.50 |
| ga:series_lam2 | 154.21 | 132.37 | 184.76 | 156.06 | 627.39 | 623.01 | 5854.00 | 3.50 |
| ga:dept_seeded | 140.46 | 141.28 | 168.48 | 161.15 | 611.37 | 623.34 | 5854.00 | 3.50 |
| hill climber | 139.90 | 143.17 | 173.40 | 141.73 | 598.20 | 595.04 | 5860.00 | 3.00 |
| SPSA | 121.48 | 146.27 | 190.36 | 136.69 | 594.81 | 626.99 | 5860.00 | 3.00 |
| Powell | 165.14 | 134.11 | 213.91 | 155.86 | 669.02 | 669.02 | 4968.25 | 1.00 |

### Paired tests on actual-demand cost

Primary: Wilcoxon signed-rank over the 30 series x 4 windows = 120 paired costs; confidence intervals resample SERIES (not scenarios). Improvement > 0 means the first method is cheaper. Caveat: series in the same store share scenario blocks (and the store's budget / capacity), so the 120 pairs are not fully independent and the p-values are optimistic. Two coarser tests are shown alongside: the 12 store-window totals and the 4 window totals (with 4 pairs the smallest possible two-sided Wilcoxon p is 0.125, so it can only show the direction).

| comparison | n_pairs | total_cost_a | total_cost_b | improvement_pct | ci95_low_pct | ci95_high_pct | a_cheaper_series_pct | wilcoxon_p | store_windows_a_cheaper | wilcoxon_p_store_windows | window_totals_a_cheaper | wilcoxon_p_window_totals |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ga_dept vs tuned_shared | 120.000 | 617.255 | 605.834 | -1.885 | -12.010 | 6.429 | 46.667 | 0.796 | 5/12 | 0.622 | 1/4 | 0.375 |
| ga_dept vs rule_z_fixed | 120.000 | 617.255 | 718.510 | 14.092 | 4.287 | 23.612 | 73.333 | 2.03e-08 | 8/12 | 0.021 | 4/4 | 0.125 |
| tuned_shared vs rule_z_fixed | 120.000 | 605.834 | 718.510 | 15.682 | 7.349 | 24.214 | 73.333 | 3.63e-08 | 11/12 | 0.007 | 4/4 | 0.125 |
| hill vs tuned_shared | 120.000 | 598.195 | 605.834 | 1.261 | -7.542 | 10.281 | 37.500 | 0.325 | 8/12 | 0.850 | 3/4 | 0.875 |
| spsa vs tuned_shared | 120.000 | 594.806 | 605.834 | 1.820 | -10.925 | 12.665 | 45.000 | 0.999 | 6/12 | 0.733 | 2/4 | 0.875 |
| powell vs tuned_shared | 120.000 | 669.023 | 605.834 | -10.430 | -25.913 | 3.515 | 43.333 | 0.238 | 4/12 | 0.301 | 2/4 | 0.625 |
| ga_dept vs hill | 120.000 | 617.255 | 598.195 | -3.186 | -14.503 | 6.066 | 52.500 | 0.410 | 4/12 | 0.470 | 1/4 | 0.625 |
| ga_dept vs spsa | 120.000 | 617.255 | 594.806 | -3.774 | -17.799 | 9.065 | 48.333 | 0.991 | 4/12 | 0.424 | 1/4 | 0.625 |
| ga_dept vs powell | 120.000 | 617.255 | 669.023 | 7.738 | -5.633 | 20.039 | 50.833 | 0.339 | 7/12 | 0.233 | 2/4 | 0.625 |
| ga_series vs tuned_shared | 120.000 | 632.528 | 605.834 | -4.406 | -16.435 | 6.112 | 40.833 | 0.174 | 5/12 | 0.569 | 1/4 | 0.375 |
| ga_item vs tuned_shared | 120.000 | 661.193 | 605.834 | -9.138 | -24.499 | 4.009 | 35.000 | 0.064 | 6/12 | 0.380 | 1/4 | 0.250 |
| ga_store vs tuned_shared | 120.000 | 638.113 | 605.834 | -5.328 | -12.453 | 1.087 | 39.167 | 0.048 | 4/12 | 0.176 | 1/4 | 0.250 |
| ga_series_lam0.5 vs tuned_shared | 120.000 | 628.646 | 605.834 | -3.765 | -15.058 | 7.269 | 33.333 | 0.010 | 5/12 | 0.970 | 1/4 | 0.625 |
| ga_series_lam2 vs tuned_shared | 120.000 | 627.395 | 605.834 | -3.559 | -15.040 | 6.410 | 42.500 | 0.142 | 4/12 | 0.470 | 2/4 | 0.875 |
| ga_dept_seeded vs tuned_shared | 120.000 | 611.365 | 605.834 | -0.913 | -11.118 | 7.336 | 52.500 | 0.566 | 5/12 | 0.733 | 2/4 | 0.875 |

Per-window comparison (cost of the second method minus the first, on actual demand; > 0: first method cheaper):

| comparison | diff_b_minus_a_window1 | diff_b_minus_a_window2 | diff_b_minus_a_window3 | diff_b_minus_a_window4 |
|---|---|---|---|---|
| ga_dept vs tuned_shared | -9.85 | -1.54 | 3.83 | -3.86 |
| ga_dept vs rule_z_fixed | 19.16 | 26.24 | 46.66 | 9.19 |
| tuned_shared vs rule_z_fixed | 29.01 | 27.78 | 42.83 | 13.05 |
| hill vs tuned_shared | -16.75 | 1.93 | 6.88 | 15.57 |
| spsa vs tuned_shared | 1.67 | -1.17 | -10.08 | 20.61 |
| powell vs tuned_shared | -41.99 | 10.99 | -33.62 | 1.44 |
| ga_dept vs hill | 6.90 | -3.47 | -3.05 | -19.43 |
| ga_dept vs spsa | -11.53 | -0.37 | 13.92 | -24.47 |
| ga_dept vs powell | 32.14 | -12.53 | 37.46 | -5.30 |
| ga_series vs tuned_shared | -15.02 | 8.70 | -19.55 | -0.82 |
| ga_item vs tuned_shared | -12.93 | 9.60 | -36.05 | -15.99 |
| ga_store vs tuned_shared | -14.17 | -9.34 | -12.63 | 3.87 |
| ga_series_lam0.5 vs tuned_shared | -23.12 | -1.12 | -10.74 | 12.17 |
| ga_series_lam2 vs tuned_shared | -31.06 | 12.73 | -4.48 | 1.24 |
| ga_dept_seeded vs tuned_shared | -17.31 | 3.83 | 11.80 | -3.85 |

Selected final GA variant: **dept** (6 genes). GA(dept) vs tuned_shared: -1.89% (95% series-bootstrap CI -12.01 to +6.43%, Wilcoxon p = 0.796). GA vs rule_z_fixed: +14.09% (p = 2.03e-08). tuned_shared vs rule_z_fixed: +15.68% (p = 3.63e-08).

**On actual demand the GA is not shown to beat the per-window tuned shared (z, cover) baseline** (confidence interval includes 0 or the sign is negative). Any larger gain versus rule_z_fixed reflects the weaker baseline.

## 3. Gene sharing and shrinkage (Task 4)

Cost per window: mean over seeds within each window, then over windows; `actual_cost_seed_std` = seed std within a window, averaged over windows; `actual_minus_opt_gap` = actual - opt (a growing gap with more genes indicates overfitting to the optimisation scenarios).

| variant | n_genes | opt_cost_mean_per_window | heldout_eval_scenario_cost_mean_per_window | actual_cost_mean_per_window | actual_cost_seed_std | actual_minus_opt_gap |
|---|---|---|---|---|---|---|
| series_lam2 | 60 | 153.79 | 206.81 | 155.75 | 7.71 | 1.96 |
| series_lam0.5 | 60 | 153.29 | 214.86 | 161.84 | 8.61 | 8.55 |
| series | 60 | 153.33 | 211.40 | 163.10 | 10.26 | 9.78 |
| item | 20 | 153.04 | 200.96 | 157.21 | 10.49 | 4.17 |
| dept | 6 | 162.29 | 198.33 | 155.66 | 5.67 | -6.63 |
| dept_seeded | 6 | 162.24 | 198.43 | 155.83 | 3.89 | -6.41 |
| store | 6 | 160.28 | 203.06 | 158.27 | 5.64 | -2.01 |

tuned_shared (2 parameters per window) for reference: opt 167.83, held-out eval scenario 206.77, actual 151.46. The shrinkage penalty is lambda x mean((z_i - mean z)^2 + (cover_i - mean cover)^2) in cost units (for `dept_seeded`: towards the window's tuned_shared (z, cover) instead of the mean). `dept_seeded` is the extra experiment: dept genes, initial population seeded with tuned_shared's (z, cover), shrinkage lambda 2 towards it.

![genes vs cost](figures/genes_vs_cost.png)

## 4. Final variant selection rule (Task 5)

GA settings (config `ga_policy`): population 40, SBX eta 5, polynomial mutation eta 20 with per-gene probability 5/n_genes, tournament 3, elitism 2, 10% seeded with the baseline, budget 5860 evaluations per run. These come from the earlier tuning experiment, which was run on the old (shared-split) scenarios and was not repeated.

Rule: the variant with the lowest held-out eval scenario cost (eval scenarios are disjoint from the opt scenarios), averaged over seeds and windows; a variant within 0.25% of the best is replaced by the one with fewer genes. Actual demand plays no role. The rule was coded before any actual-demand result of the new pipeline was seen and was not changed afterwards.

| variant | n_genes | opt_cost | heldout_eval_scenario_cost | selected |
|---|---|---|---|---|
| dept | 6 | 162.29 | 198.33 | True |
| dept_seeded | 6 | 162.24 | 198.43 | False |
| item | 20 | 153.04 | 200.96 | False |
| series | 60 | 153.33 | 211.40 | False |
| series_lam0.5 | 60 | 153.29 | 214.86 | False |
| series_lam2 | 60 | 153.79 | 206.81 | False |
| store | 6 | 160.28 | 203.06 | False |

**Post-hoc sensitivity check (NOT the selection).** What other candidate rules would have picked; the last row uses actual demand and is shown only to make the gap visible:

| rule | picks | actual_cost_mean_per_window_of_pick |
|---|---|---|
| pre-coded rule (used): lowest eval cost, 0.25% Occam | dept | 155.66 |
| lowest eval-scenario cost (no Occam) | dept | 155.66 |
| lowest opt-scenario cost | item | 157.21 |
| fewest genes (ties: lowest eval cost) | dept | 155.66 |
| lowest ACTUAL cost (hindsight; not a usable rule) | dept | 155.66 |

## 5. Scenario calibration (diagnostic)

Coverage of the ACTUAL test demand (30 series x 7 days per window) by the 5-95% band of each scenario set, the scenario bias (mean scenario demand - actual), band width and spread, and the residual pools against the test-period forecast errors (actual - forecast). Not used for any tuning.

| window | pool | coverage_90_pct | below_band_pct | above_band_pct | scenario_mean_minus_actual | mean_band_width | scenario_std | pool_resid_mean | pool_resid_std | test_error_mean | test_error_std |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | opt | 87.14 | 9.52 | 3.33 | 1.84 | 20.65 | 6.45 | 0.44 | 7.34 | -1.13 | 6.27 |
| 1 | eval | 85.71 | 8.57 | 5.71 | 0.95 | 19.22 | 6.25 | -0.50 | 7.34 | -1.13 | 6.27 |
| 2 | opt | 88.57 | 5.24 | 6.19 | -0.11 | 20.84 | 6.49 | 0.44 | 7.34 | 0.68 | 5.95 |
| 2 | eval | 89.52 | 3.81 | 6.67 | -0.88 | 20.04 | 6.29 | -0.50 | 7.34 | 0.68 | 5.95 |
| 3 | opt | 87.62 | 5.24 | 7.14 | -1.30 | 20.89 | 6.55 | 0.44 | 7.34 | 2.08 | 9.09 |
| 3 | eval | 86.67 | 3.33 | 10.00 | -2.28 | 19.26 | 6.31 | -0.50 | 7.34 | 2.08 | 9.09 |
| 4 | opt | 82.86 | 9.52 | 7.62 | -0.26 | 20.78 | 6.51 | 0.44 | 7.34 | 0.90 | 8.10 |
| 4 | eval | 82.38 | 5.71 | 11.90 | -1.10 | 20.18 | 6.31 | -0.50 | 7.34 | 0.90 | 8.10 |
| all | opt | 86.55 | 7.38 | 6.07 | 0.04 | 20.79 | 6.50 | 0.44 | 7.34 | 0.63 | 7.55 |
| all | eval | 86.07 | 5.36 | 8.57 | -0.83 | 19.68 | 6.29 | -0.50 | 7.34 | 0.63 | 7.55 |

Per-series spread (root-mean-square deviation from the forecast, averaged over series; ratio > 1 = scenarios wider than the actual errors) and share of zero-demand series-days:

| window | pool | rms_scenario_minus_forecast | rms_actual_minus_forecast | median_series_width_ratio | zero_share_scenarios_pct | zero_share_actual_pct |
|---|---|---|---|---|---|---|
| 1 | opt | 6.69 | 5.81 | 1.15 | 4.53 | 1.43 |
| 1 | eval | 6.67 | 5.81 | 1.11 | 7.02 | 1.43 |
| 2 | opt | 6.72 | 5.58 | 1.31 | 3.32 | 1.43 |
| 2 | eval | 6.70 | 5.58 | 1.19 | 6.11 | 1.43 |
| 3 | opt | 6.81 | 7.48 | 0.98 | 2.97 | 1.43 |
| 3 | eval | 6.72 | 7.48 | 1.01 | 5.43 | 1.43 |
| 4 | opt | 6.77 | 7.10 | 1.01 | 3.58 | 3.33 |
| 4 | eval | 6.72 | 7.10 | 1.03 | 6.33 | 3.33 |
| all | opt | 6.75 | 6.91 | 1.03 | 3.60 | 1.90 |
| all | eval | 6.70 | 6.91 | 1.02 | 6.22 | 1.90 |

Where the actual-demand cost falls in the eval-scenario cost distribution of the same policy:

| method | window | eval_mean | eval_p5 | eval_p95 | actual_cost | actual_percentile_in_eval |
|---|---|---|---|---|---|---|
| rule_z_fixed | 1 | 197.05 | 152.98 | 258.38 | 152.16 | 4.40 |
| rule_z_fixed | 2 | 191.47 | 148.28 | 252.24 | 172.89 | 34.60 |
| rule_z_fixed | 3 | 204.44 | 158.29 | 269.74 | 223.11 | 69.40 |
| rule_z_fixed | 4 | 205.60 | 153.83 | 259.46 | 170.35 | 13.00 |
| tuned_shared | 1 | 207.93 | 148.70 | 288.20 | 123.15 | 0.10 |
| tuned_shared | 2 | 187.53 | 132.93 | 266.70 | 145.10 | 12.00 |
| tuned_shared | 3 | 214.96 | 144.88 | 311.07 | 180.28 | 32.20 |
| tuned_shared | 4 | 216.67 | 154.80 | 297.00 | 157.30 | 6.20 |
| ga:dept | 1 | 200.69 | 134.88 | 292.42 | 133.00 | 4.10 |
| ga:dept | 2 | 185.62 | 129.89 | 261.05 | 146.64 | 13.80 |
| ga:dept | 3 | 204.17 | 143.33 | 284.00 | 176.45 | 31.10 |
| ga:dept | 4 | 197.85 | 139.36 | 269.01 | 161.16 | 18.90 |

Over all windows the 5-95% band covers 86.5% (opt) and 86.1% (eval) of the actual values (target 90%), the mean bias is +0.04 (opt) and -0.83 (eval) units per series-day, and the pool residual std (7.34) compares with the test forecast-error std (7.55). Zero-demand series-days are 6.2% of the eval scenarios and 3.6% of the opt scenarios against 1.9% of the actual test demand, and the median series is 1.02x (eval) as wide as its actual errors over all windows (per window: 1.11, 1.19, 1.01, 1.03). The median percentile of the actual cost within the eval cost distribution is 13; the actual cost is below the eval median in 11 of 12 policy-windows.

## 6. Cost breakdown on actual demand

| method | fixed | holding | stockout | spoilage | total | fill_rate | fixed_share_% |
|---|---|---|---|---|---|---|---|
| rule_z_fixed (baseline) | 542.00 | 13.40 | 153.87 | 9.24 | 718.51 | 0.98 | 75.43 |
| tuned_shared (baseline) | 434.00 | 16.43 | 116.71 | 38.70 | 605.83 | 0.99 | 71.64 |
| GA (dept) | 444.00 | 15.64 | 115.67 | 41.94 | 617.26 | 0.99 | 71.93 |

The fixed ordering cost is 75% of the objective for rule_z_fixed, 72% for tuned_shared and 72% for the GA, so differences between policies are largely differences in the number of orders placed.

## 7. Joint replenishment and tight budget (Task 8)

Windows 1-4 (totals over windows); mean and seed spread of 3 seeds (GA variants dept, item); `main` = the default setting on the same windows (GA seeds 1-3 only, so the spread is comparable). `store_delivery`: fixed cost 6.57 once per store-day with any order, calibrated so rule_z_fixed pays the same fixed spend as under per_line (see config). `budget1.2`: daily_budget_ratio 1.2.

| setting | method | n_seeds | opt_mean | heldout_eval_mean | heldout_eval_std | actual_mean | actual_std | actual_min | actual_max | heldout_eval_vs_tuned_shared_pct | actual_vs_tuned_shared_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main | rule_z_fixed | 1 | 736.35 | 798.56 |  | 718.51 |  | 718.51 | 718.51 | 3.45 | -18.60 |
| main | tuned_shared | 1 | 671.31 | 827.08 |  | 605.83 |  | 605.83 | 605.83 | 0.00 | 0.00 |
| main | ga:dept | 3 | 649.22 | 793.01 | 2.59 | 622.90 | 17.63 | 605.98 | 641.15 | 4.12 | -2.82 |
| main | ga:item | 3 | 611.76 | 801.17 | 1.18 | 624.98 | 34.52 | 604.65 | 664.84 | 3.13 | -3.16 |
| main | hill | 3 | 598.46 | 835.52 | 20.92 | 595.04 | 4.14 | 592.39 | 599.81 | -1.02 | 1.78 |
| main | spsa | 3 | 606.32 | 834.34 | 17.87 | 626.99 | 25.89 | 604.50 | 655.30 | -0.88 | -3.49 |
| main | powell | 1 | 612.41 | 858.97 |  | 669.02 |  | 669.02 | 669.02 | -3.86 | -10.43 |
| store_delivery | rule_z_fixed | 1 | 717.00 | 883.60 |  | 687.93 |  | 687.93 | 687.93 | -5.82 | -1.01 |
| store_delivery | tuned_shared | 1 | 694.41 | 834.97 |  | 681.05 |  | 681.05 | 681.05 | 0.00 | 0.00 |
| store_delivery | ga:dept | 3 | 682.10 | 822.41 | 1.78 | 646.74 | 5.58 | 640.29 | 650.03 | 1.50 | 5.04 |
| store_delivery | ga:item | 3 | 671.38 | 884.78 | 6.05 | 696.52 | 8.93 | 690.72 | 706.81 | -5.97 | -2.27 |
| store_delivery | hill | 3 | 663.18 | 890.06 | 19.34 | 716.92 | 4.22 | 712.08 | 719.79 | -6.60 | -5.27 |
| store_delivery | spsa | 3 | 666.66 | 899.84 | 19.51 | 693.47 | 18.89 | 677.95 | 714.51 | -7.77 | -1.82 |
| store_delivery | powell | 1 | 665.31 | 873.70 |  | 727.87 |  | 727.87 | 727.87 | -4.64 | -6.88 |
| budget1.2 | rule_z_fixed | 1 | 1110.32 | 1205.82 |  | 1114.84 |  | 1114.84 | 1114.84 | -10.11 | -20.30 |
| budget1.2 | tuned_shared | 1 | 943.30 | 1095.12 |  | 926.71 |  | 926.71 | 926.71 | 0.00 | 0.00 |
| budget1.2 | ga:dept | 3 | 899.09 | 1049.81 | 10.16 | 987.47 | 28.63 | 955.66 | 1011.17 | 4.14 | -6.56 |
| budget1.2 | ga:item | 3 | 892.86 | 1129.95 | 16.54 | 913.67 | 17.33 | 901.18 | 933.46 | -3.18 | 1.41 |
| budget1.2 | hill | 3 | 904.57 | 1184.18 | 9.62 | 972.67 | 44.02 | 946.89 | 1023.50 | -8.13 | -4.96 |
| budget1.2 | spsa | 3 | 926.32 | 1117.58 | 31.42 | 957.56 | 26.38 | 930.60 | 983.32 | -2.05 | -3.33 |
| budget1.2 | powell | 1 | 975.36 | 1195.45 |  | 1031.80 |  | 1031.80 | 1031.80 | -9.16 | -11.34 |

Paired tests on actual-demand cost in these settings (same method as section 2: per window the GA run with the lowest opt cost among seeds 1-3, so the GA totals can differ from the seed means above; Wilcoxon over 30 series x 4 windows = 120 pairs, CI resamples series; > 0: GA cheaper):

| setting | comparison | total_cost_a | total_cost_b | improvement_pct | ci95_low_pct | ci95_high_pct | wilcoxon_p | store_windows_a_cheaper | wilcoxon_p_store_windows | window_totals_a_cheaper | wilcoxon_p_window_totals |
|---|---|---|---|---|---|---|---|---|---|---|---|
| store_delivery | ga_dept vs tuned_shared | 649.070 | 681.046 | 4.695 | 0.329 | 9.654 | 0.403 | 11/12 | 0.002 | 4/4 | 0.125 |
| store_delivery | ga_item vs tuned_shared | 675.538 | 681.046 | 0.809 | -5.095 | 6.912 | 0.801 | 5/12 | 0.733 | 1/4 | 0.875 |
| budget1.2 | ga_dept vs tuned_shared | 993.073 | 926.706 | -7.162 | -16.628 | 0.758 | 0.672 | 5/12 | 0.151 | 0/4 | 0.125 |
| budget1.2 | ga_item vs tuned_shared | 906.461 | 926.706 | 2.185 | -7.027 | 10.764 | 0.060 | 5/12 | 0.910 | 2/4 | 1.000 |

Per-window difference (tuned_shared cost - GA cost):

| setting | comparison | diff_b_minus_a_window1 | diff_b_minus_a_window2 | diff_b_minus_a_window3 | diff_b_minus_a_window4 |
|---|---|---|---|---|---|
| store_delivery | ga_dept vs tuned_shared | 18.47 | 5.88 | 5.24 | 2.39 |
| store_delivery | ga_item vs tuned_shared | -1.41 | 14.75 | -2.68 | -5.15 |
| budget1.2 | ga_dept vs tuned_shared | -9.63 | -10.15 | -32.72 | -13.87 |
| budget1.2 | ga_item vs tuned_shared | -7.01 | -8.68 | 34.45 | 1.49 |

## 8. Limitations

- Only 22 distinct evaluation blocks per store (28 validation days): scenario-level statistics are weak, and conclusions rest on the actual demand of one 28-day test period (30 series, 4 windows).
- One residual model (block bootstrap of RF residuals); the optimisation set uses cross-validation residuals, which come from models trained on less data than the final forecaster.
- Costs, the goodwill ratio, case pack, budget and capacity are assumptions (M5 has no cost data). No series changes its sell price during the test period, so per-window prices (Task 6) do not change any number here.
- `sim.lead_time_days`, `sim.terminal_value` and `sim.chain_windows` are implemented and tested but not used in the headline experiments (defaults off); no result here depends on them.
- The 120 series-window pairs of the primary test are not independent (series of a store share scenario blocks and constraints); the store-window and window-total tests are coarser but have little power (4 windows).
- The tuned GA settings (population, SBX eta, mutation rate) come from tuning on the old shared-split scenarios and were not re-tuned.
- `ga:dept_seeded` was added after the main design as an extra experiment; it is a candidate under the same pre-coded selection rule (which did not pick it), and it was not run under the Task-8 settings (those cover the selected `dept` variant and `item`).
- tuned_shared chose cover = 3 (the upper bound of the cover range [1, 3]) in 6 of 8 main / budget1.2 windows (store_delivery: 0 of 4). All methods share this range, so the bound was often active and results could change with a wider range; it was not widened because that would mean changing the design after seeing results (choices in `results/tuned_shared_params.csv`).
- Powell stops when its own convergence test is met, so it used fewer evaluations than the 5,860 budget in some windows.
- Not re-run under the new scenarios: the cost-ratio sensitivity and residual-scale uncertainty experiments and the open-loop 210-gene GA; their old results are in `results/legacy_shared_split/` and must not be quoted as current.
- The legacy numerical-method evidence (finite-difference gradient of zero almost everywhere because order quantities are whole cases, L-BFGS-B stalling at its start point, the newsvendor comparison) was not re-run, but it does not depend on the scenario split: it follows from the piecewise-constant objective, which is the same for any scenario set.

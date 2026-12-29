# Preprocessing report (Stage 3)

All numbers below were produced by `notebooks/03_data_preprocessing.ipynb`.

## Scope

Stage 3 only: selection, cleaning, feature engineering and splitting. No forecasting model, scenarios or GA.

## Selected series

10 FOODS items x 3 stores ['CA_1', 'TX_1', 'WI_1'] = 30 series.

Items: FOODS_1_218, FOODS_2_204, FOODS_3_586, FOODS_3_295, FOODS_3_714, FOODS_3_694, FOODS_3_282, FOODS_3_587, FOODS_3_329, FOODS_2_360.

Demand types (series): {'smooth': 19, 'intermittent': 6, 'erratic': 5}.

Rules: FOODS; stores=['CA_1', 'TX_1', 'WI_1']; item present in all stores; main group smooth/erratic in every store, min mean >= 3.0, zero share < 0.2; 2 intermittent items with min mean >= 1.0. Pools: 1306 candidate items in all stores, main pool 41, intermittent pool 47.

## Missing prices

5,390 rows had no price record; 5,390 were pre-launch (units sold on them: 0) and dropped; 0 post-launch gaps were forward-filled within the series. No 0 or global-mean fill, no back-fill.

## Missing values by source

```
                                     source  n_missing
                            original: sales          0
                  original: date/d/wm_yr_wk          0
                     price gaps: sell_price          0
                             lag NaN: lag_1         30
                             lag NaN: lag_7        210
                            lag NaN: lag_14        420
                            lag NaN: lag_28        840
                rolling NaN: rolling_mean_7        210
               rolling NaN: rolling_mean_28        840
                 rolling NaN: rolling_std_7        210
price_change NaN (first row of each series)         30
```

## Warm-up

840 rows (first 28 per series) were the only rows with NaN features and were dropped.

## Split

Chronological, no shuffling. Test = last 28 days, validation = the 28 days before, train = earlier.

```
split  rows  n_series start_date   end_date  n_days
train 19380        30 2014-06-21 2016-03-27     646
  val   840        30 2016-03-28 2016-04-24      28
 test   840        30 2016-04-25 2016-05-22      28
```

## Features

dow, month, year, week_of_year, is_weekend, has_event, event_type, snap, sell_price, price_change, lag_1, lag_7, lag_14, lag_28, rolling_mean_7, rolling_mean_28, rolling_std_7, item_id, store_id. Lag and rolling features use sales.shift(1). item_id/store_id categories fitted on train only.

## Validation

All assert-based checks passed (no NaN features, no duplicate keys, integer non-negative sales, continuous sorted dates, 30 series per split, no split overlap, and a hand-recomputed lag/rolling leakage test including a +1000 perturbation of today's sales).

## Unavailable periods = censored demand

Runs of >= 28 consecutive days in which an item sold 0 units in ALL its stores are item unavailability (stock-out or delisting), not zero demand. Those zeros are **censored demand**: the true demand is unobserved. The rows are **flagged** (`available = False`), **kept** in the data, and **excluded** from demand typing (`demand_type_adjusted`) and from the Stage 5 zero-share check. No row, feature or split changed.

```
    item_id start_date   end_date  n_days
FOODS_2_360 2014-09-04 2015-03-03     181
FOODS_2_360 2015-10-30 2016-03-01     124
FOODS_3_295 2015-08-06 2015-09-29      55
FOODS_3_329 2015-01-30 2015-10-15     259
```

Demand type before and after excluding unavailable days (changed series only):

```
    item_id store_id  demand_type demand_type_adjusted  zero_share  zero_share_adj  n_unavailable_days
FOODS_3_329     CA_1 intermittent               smooth       0.392           0.057                 259
FOODS_3_329     TX_1 intermittent               smooth       0.407           0.081                 259
FOODS_3_329     WI_1 intermittent               smooth       0.390           0.055                 259
FOODS_2_360     CA_1 intermittent               smooth       0.429           0.019                 305
FOODS_2_360     TX_1 intermittent               smooth       0.473           0.094                 305
FOODS_2_360     WI_1 intermittent               smooth       0.447           0.049                 305
```

## Row flow

```
                                 step  rows_in  rows_out  rows_removed
        1 select subset (series rows)    30490        30         30460
                       2 melt to long       30     58230        -58200
                     3 merge calendar    58230     58230             0
                       4 merge prices    58230     58230             0
               5 drop pre-launch rows    58230     52840          5390
6 forward-fill post-launch price gaps    52840     52840             0
          7 restrict to last 730 days    52840     21900         30940
          7b flag unavailable periods    21900     21900             0
                  8 drop warm-up rows    21900     21060           840
                9 chronological split    21060     21060             0
```

## Limitations and assumptions

- M5 contains **no** on-hand stock, capacity, ordering/holding/shortage costs or lead times. Any such values used later are simulation assumptions, not Walmart data. The cost and GA numbers currently in `config.yaml` are unvalidated placeholders.
- Sales are observed sales, i.e. demand censored by stock-outs that M5 does not record. True demand may be higher.
- Only 30 item-store series (10 FOODS items x CA_1, TX_1, WI_1) are used; results do not automatically generalise to other stores or categories.
- The history window is the last 730 days; demand types were classified on that same window, so a series' type may differ in other periods.
- Item selection used the candidate statistics from the full 730-day window, which includes the validation and test weeks. This influences WHICH items are chosen, not the model inputs; it is a mild selection leak.
- Item/store categories are fitted on train only; `event_type` uses the fixed calendar vocabulary.
- The validation period (28 days) is reserved for forecast residuals; tuning on it and also using it for residual-based scenarios must be handled carefully in the next stage.

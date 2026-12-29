# Raw M5 data (not included in the repository)

The raw M5 Forecasting - Accuracy files are not shipped (about 450 MB). Download them from Kaggle:
https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

Either use the website (accept the competition rules first, then "Download All") or the Kaggle CLI:

```bash
pip install kaggle                     # needs ~/.kaggle/kaggle.json with your API token
kaggle competitions download -c m5-forecasting-accuracy -p data/raw
cd data/raw && unzip m5-forecasting-accuracy.zip
```

Place these three files directly in `data/raw/`:

| file | used for |
|---|---|
| `sales_train_evaluation.csv` | daily unit sales per item and store (to day d_1941, 2016-05-22) |
| `calendar.csv` | dates, weekdays, events, SNAP flags, `wm_yr_wk` week ids |
| `sell_prices.csv` | weekly sell price per store and item (`wm_yr_wk`) |

`sales_train_validation.csv`, `sample_submission.csv` and `sell_prices` extras are not needed.
The Git ignore rules keep these files out of version control.

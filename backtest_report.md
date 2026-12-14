# SARIMA back-test report

MAE of one-month-ahead forecasts for **Jun 2026 to Nov 2026** (6 months), in USD.

| Program | SARIMA MAE | Baseline MAE | Mean monthly actual | SARIMA MAE as % of mean |
|---|---:|---:|---:|---:|
| Education | 1,013.62 | 953.11 | 7,125.15 | 14.2% |
| Food Relief | 348.03 | 425.44 | 4,177.76 | 8.3% |
| Healthcare | 808.17 | 733.88 | 7,716.30 | 10.5% |

**Result:** SARIMA beat the 3-month-average baseline only for Food Relief; the baseline was better for the others.

## Method
- **Data:** `cleaned_donations.csv`, totalled per program per complete calendar month (24 months).
- **Model:** SARIMA(1, 0, 0)x(1, 0, 0)[12] with a constant, fitted per program with `statsmodels`.
- **Rolling back-test:** for each of the last 6 months, fit on all earlier months (expanding window), forecast the next month, compare with the actual. The model is refitted at every step, so it never sees the month it predicts.
- **Metric:** MAE = mean of |actual - forecast| over the 6 forecasts.
- **Baseline:** average of the previous 3 months, the same rule as `baseline_forecast.py`, scored on the same 6 months.
- **Saved models:** a final SARIMA per program, fitted on all 24 months, saved as `model_<program>.pkl`.

## Caveats
- Only 24 months of data: a 12-month seasonal pattern is seen about twice, so the seasonal terms are weakly estimated. The back-test months (Jun-Nov) also do not include the December spike, so it is not tested here.
- Optimizer convergence warnings: 0 of 21 fits.
- Six test points is a small sample, so the SARIMA vs baseline comparison is tentative.
- Orders are fixed defaults (`ORDER`, `SEASONAL_ORDER` in `sarima_model.py`), not tuned.
- Per-month actual vs predicted values are in `backtest_predictions.csv`.

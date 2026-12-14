# Donation Data

Synthetic donation records for prototyping fundraising analytics and dashboards.

## Purpose
Provide a realistic, reproducible dataset (no real donor data) covering the past
two years across three programs, so analysis and reporting work can start early.

## Structure
- `data_generation.py`: generates the raw dataset (seeded, so output is reproducible)
- `donations.csv`: raw generated output with columns `date`, `program`, `amount`
- `feature_engineering.ipynb`: cleans the raw data and adds time-based features
- `cleaned_donations.csv`: model-ready output (see columns below)
- `baseline_forecast.py`: baseline model, next month's total per program = average of the previous 3 months
- `forecast_baseline.csv`: baseline forecast with columns `program`, `forecast_month`, `forecast_amount`
- `tests/test_baseline.py`: pytest that checks the forecast output shape
- `sarima_model.py`: fits a SARIMA model per program, runs the rolling back-test, and saves the models
- `backtest_report.md`: MAE per program from the back-test (SARIMA vs the 3-month-average baseline)
- `backtest_predictions.csv`: actual vs predicted value for every back-test month
- `forecast_sarima.csv`: SARIMA forecast for the next month (`program`, `forecast_month`, `forecast_amount`)
- `streamlit_app.py`: the dashboard (see **Dashboard** below)
- `tests/test_app.py`: checks the app runs for every program
- `docs/app_screenshot.png`: screenshot used in this README
- `model_<program>.pkl`: final fitted SARIMA models (one per program) for later dashboard use
- `requirements.txt`: runtime dependencies (what the Streamlit app needs)
- `requirements-dev.txt`: everything else (notebook, pytest, statsmodels); includes `requirements.txt`

## Usage
    pip install -r requirements-dev.txt
    python data_generation.py                 # writes donations.csv
    jupyter nbconvert --to notebook --execute --inplace feature_engineering.ipynb   # writes cleaned_donations.csv

Or open `feature_engineering.ipynb` in VS Code / Jupyter and use **Run All**.

## Data notes (raw)
- Date range: the 2 years ending on the day the script is run
- Programs: Education, Healthcare, Food Relief
- Amounts are in USD, right-skewed (many small gifts, a few large ones)
- December giving spikes; weekends are slightly lower

## Feature engineering
`feature_engineering.ipynb` reads `donations.csv` and:
1. Parses `date` as a datetime.
2. Checks for missing values. Rows missing `date` or `program` are dropped, missing `amount` is filled with the program median, and amounts <= 0 are dropped. The synthetic data is clean, so nothing is removed.
3. Adds time features.
4. Adds a rolling 3-month total per program.
5. Saves the result to `cleaned_donations.csv`.

### `cleaned_donations.csv` columns
| Column | Description |
|---|---|
| `date` | Donation date |
| `program` | Education, Healthcare, or Food Relief |
| `amount` | Gift amount in USD |
| `month` | Month number (1-12) |
| `week_of_year` | ISO week number (1-53) |
| `day_of_week` | 0 = Monday ... 6 = Sunday |
| `rolling_sum` | Total donated to that program over the trailing 90 days (about 3 months), including the current day. Rows on the same date and program share one value. The first 90 days of data use a shorter window. |

## Baseline forecast
`baseline_forecast.py` reads `cleaned_donations.csv`, totals donations per program per calendar month, and forecasts the next month as the mean of the previous 3 complete months. Partial months at the start or end of the data are ignored so they don't pull the average down.

    python baseline_forecast.py               # writes forecast_baseline.csv

Optional flags: `--input <csv>` and `--output <csv>`.

## Tests
    python -m pytest

`tests/test_baseline.py` runs the script and checks that the output has the columns `program`, `forecast_month`, `forecast_amount`, one row per program (3 rows), and positive, non-null amounts.

## Back-testing methodology (SARIMA)
`sarima_model.py` builds a monthly series per program from `cleaned_donations.csv` (complete months only, 24 months) and fits `SARIMA(1,0,0)(1,0,0,12)` with a constant using `statsmodels`.

**Rolling back-test:** for each of the last 6 months (Jun-Nov 2026), the model is refitted on all earlier months (expanding window) and asked for a one-month-ahead forecast, which is compared with the actual total. The metric is MAE per program, reported next to the 3-month-average baseline scored on the same months. Results are in `backtest_report.md`; the per-month actual vs predicted values are in `backtest_predictions.csv`.

After the back-test, a final model per program is fitted on all 24 months and saved as `model_<program>.pkl`.

### Reproduce
    pip install -r requirements-dev.txt
    python sarima_model.py

This regenerates `model_*.pkl`, `forecast_sarima.csv`, `backtest_predictions.csv` and `backtest_report.md`. The model order is set by `ORDER` and `SEASONAL_ORDER` at the top of `sarima_model.py`.

### Using a saved model
    import joblib
    model = joblib.load("model_education.pkl")
    model.forecast(1)        # next month's total

Load the pickles with the same `statsmodels` version that created them.

## Dashboard
A Streamlit app for program managers: pick a program in the sidebar, see its monthly donation history next to the baseline and SARIMA forecasts, and read the back-test MAE for both.

**Live app:** _paste the public Streamlit Community Cloud URL here after deploying (it looks like `https://<your-app-name>.streamlit.app`)_

![Dashboard screenshot](docs/app_screenshot.png)

The app reads only committed files: `cleaned_donations.csv`, `forecast_baseline.csv`, `forecast_sarima.csv`, `backtest_predictions.csv` and `backtest_report.md`. It does not need `statsmodels` or the `.pkl` models.

### Run locally
    pip install -r requirements.txt
    streamlit run streamlit_app.py

### Deploy on Streamlit Community Cloud
1. Push this repo to GitHub (public).
2. Sign in at https://share.streamlit.io with GitHub and click **Create app**.
3. Choose this repo, branch `main`, main file path `streamlit_app.py`.
4. Under **Advanced settings**, pick Python 3.12 (or 3.13).
5. Click **Deploy**, then copy the public URL into the **Live app** line above.

## Hand-over checklist
- [ ] Repo is public and the latest commit is on `main`
- [ ] Live app URL works and is pasted in the **Live app** line above
- [ ] App shows all three programs, the chart, and the MAE under it
- [ ] `python -m pytest` passes (2 tests)
- [ ] Data refresh steps are known (below)
- [ ] The person taking over has access to the GitHub repo and the Streamlit Cloud app
- [ ] Known limits understood (below)

### Refreshing the data and models
    python data_generation.py        # new synthetic donations.csv (ends today)
    jupyter nbconvert --to notebook --execute --inplace feature_engineering.ipynb
    python baseline_forecast.py
    python sarima_model.py
    git add -A && git commit -m "Refresh data and forecasts" && git push

Streamlit Cloud redeploys automatically when `main` changes.

### Known limits
- The data is synthetic; replace `donations.csv` with real data to use this for decisions.
- Only 24 months of history: seasonal terms are weakly estimated, and the 6-month back-test (Jun-Nov) does not cover the December spike.
- SARIMA beat the 3-month-average baseline for only one program in the back-test; see `backtest_report.md`.
- Free Streamlit Cloud apps go to sleep after a period of inactivity and wake up when someone visits.

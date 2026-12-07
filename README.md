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
- `requirements.txt`: Python dependencies

## Usage
    pip install -r requirements.txt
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

### Baseline forecast using a simple moving average
- `baseline_forecast.py`: baseline model, next month's total per program = average of the previous 3 months
- `forecast_baseline.csv`: baseline forecast with columns `program`, `forecast_month`, `forecast_amount`
- `tests/test_baseline.py`: pytest that checks the forecast output shape
- `baseline_forecast.py`: baseline model, next month's total per program = average of the previous 3 months
- `forecast_baseline.csv`: baseline forecast with columns `program`, `forecast_month`, `forecast_amount`
- `tests/test_baseline.py`: pytest that checks the forecast output shape

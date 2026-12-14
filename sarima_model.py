"""SARIMA per program: rolling 6-month back-test, MAE report, and saved model objects.

Run:  python sarima_model.py
Outputs: model_<program>.pkl, forecast_sarima.csv, backtest_predictions.csv, backtest_report.md
"""
import argparse
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from baseline_forecast import monthly_totals

# SARIMA(p,d,q)(P,D,Q,s) defaults. With only ~24 monthly points, seasonal
# differencing (D=1) would leave too little data, so D=0 with a seasonal AR term.
ORDER = (1, 0, 0)
SEASONAL_ORDER = (1, 0, 0, 12)
TREND = "c"
BACKTEST_MONTHS = 6
BASELINE_WINDOW = 3


def load_monthly(path: str) -> pd.DataFrame:
    """Complete-month totals, one column per program, monthly DatetimeIndex."""
    df = pd.read_csv(path, parse_dates=["date"])
    wide = monthly_totals(df).pivot(index="month", columns="program", values="monthly_total")
    wide.index = wide.index.to_timestamp()
    wide.index.freq = "MS"
    return wide


def fit_sarima(series: pd.Series) -> tuple[Any, bool]:
    """Fit one SARIMA model; returns (results, converged_flag)."""
    model = SARIMAX(
        series,
        order=ORDER,
        seasonal_order=SEASONAL_ORDER,
        trend=TREND,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = model.fit(disp=False, maxiter=200)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return results, converged


def rolling_backtest(series: pd.Series, n_test: int = BACKTEST_MONTHS):
    """Expanding-window, one-step-ahead forecasts for the last n_test months."""
    if len(series) <= n_test + BASELINE_WINDOW:
        raise ValueError(
            f"Need more than {n_test + BASELINE_WINDOW} months of history for a rolling "
            f"back-test ({n_test} test months + {BASELINE_WINDOW} baseline window); "
            f"got {len(series)}"
        )
    rows, not_converged = [], 0
    for i in range(len(series) - n_test, len(series)):
        train = series.iloc[:i]
        results, ok = fit_sarima(train)
        not_converged += 0 if ok else 1
        rows.append(
            {
                "month": series.index[i].date(),
                "actual": series.iloc[i],
                "sarima_pred": float(results.forecast(1).iloc[0]),
                "baseline_pred": train.tail(BASELINE_WINDOW).mean(),
            }
        )
    return pd.DataFrame(rows), not_converged


def slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def write_report(path: Path, summary: pd.DataFrame, first, last, n_fits, n_bad) -> None:
    table = "| Program | SARIMA MAE | Baseline MAE | Mean monthly actual | SARIMA MAE as % of mean |\n"
    table += "|---|---:|---:|---:|---:|\n"
    for r in summary.itertuples():
        table += (
            f"| {r.program} | {r.sarima_mae:,.2f} | {r.baseline_mae:,.2f} | "
            f"{r.mean_actual:,.2f} | {100 * r.sarima_mae / r.mean_actual:.1f}% |\n"
        )
    wins = summary.loc[summary["sarima_mae"] < summary["baseline_mae"], "program"].tolist()
    if len(wins) == len(summary):
        verdict = "SARIMA had a lower MAE than the 3-month-average baseline for every program."
    elif wins:
        verdict = f"SARIMA beat the 3-month-average baseline only for {', '.join(wins)}; the baseline was better for the others."
    else:
        verdict = "The 3-month-average baseline had a lower MAE than SARIMA for every program."
    path.write_text(
        f"""# SARIMA back-test report

MAE of one-month-ahead forecasts for **{first:%b %Y} to {last:%b %Y}** (6 months), in USD.

{table}
**Result:** {verdict}

## Method
- **Data:** `cleaned_donations.csv`, totalled per program per complete calendar month (24 months).
- **Model:** SARIMA{ORDER}x{SEASONAL_ORDER[:3]}[{SEASONAL_ORDER[3]}] with a constant, fitted per program with `statsmodels`.
- **Rolling back-test:** for each of the last 6 months, fit on all earlier months (expanding window), forecast the next month, compare with the actual. The model is refitted at every step, so it never sees the month it predicts.
- **Metric:** MAE = mean of |actual - forecast| over the 6 forecasts.
- **Baseline:** average of the previous 3 months, the same rule as `baseline_forecast.py`, scored on the same 6 months.
- **Saved models:** a final SARIMA per program, fitted on all 24 months, saved as `model_<program>.pkl`.

## Caveats
- Only 24 months of data: a 12-month seasonal pattern is seen about twice, so the seasonal terms are weakly estimated. The back-test months (Jun-Nov) also do not include the December spike, so it is not tested here.
- Optimizer convergence warnings: {n_bad} of {n_fits} fits.
- Six test points is a small sample, so the SARIMA vs baseline comparison is tentative.
- Orders are fixed defaults (`ORDER`, `SEASONAL_ORDER` in `sarima_model.py`), not tuned.
- Per-month actual vs predicted values are in `backtest_predictions.csv`.
"""
    )


def process_program(
    program: str, series: pd.Series, outdir: Path
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], int, int]:
    """Back-test, summarise, fit the final model and forecast one month ahead.

    Returns (predictions_with_program, summary_row, forecast_row, n_fits, n_bad).
    """
    preds, bad = rolling_backtest(series)
    preds.insert(0, "program", program)
    n_fits = BACKTEST_MONTHS
    n_bad = bad
    summary_row = {
        "program": program,
        "sarima_mae": (preds["actual"] - preds["sarima_pred"]).abs().mean(),
        "baseline_mae": (preds["actual"] - preds["baseline_pred"]).abs().mean(),
        "mean_actual": preds["actual"].mean(),
    }

    final, ok = fit_sarima(series)  # final model on all data
    n_fits += 1
    n_bad += 0 if ok else 1
    nxt = final.forecast(1)
    forecast_row = {
        "program": program,
        "forecast_month": nxt.index[0].date(),
        "forecast_amount": round(float(nxt.iloc[0]), 2),
    }
    joblib.dump(final, outdir / f"model_{slug(program)}.pkl")
    print(f"{program}: saved model_{slug(program)}.pkl")
    return preds, summary_row, forecast_row, n_fits, n_bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="cleaned_donations.csv")
    parser.add_argument("--outdir", default=".")
    args = parser.parse_args()
    outdir = Path(args.outdir)

    monthly = load_monthly(args.input)
    if monthly.empty:
        raise ValueError(f"{args.input}: no complete months found; nothing to model")

    min_months = BACKTEST_MONTHS + BASELINE_WINDOW
    series_by_program = {p: monthly[p].dropna() for p in monthly.columns}
    short = {p: len(s) for p, s in series_by_program.items() if len(s) < min_months}
    if short:
        details = ", ".join(f"{p} ({n})" for p, n in short.items())
        raise ValueError(
            f"Need at least {min_months} complete months of history per program "
            f"({BACKTEST_MONTHS} back-test months + {BASELINE_WINDOW} baseline window); "
            f"too short: {details}"
        )

    all_preds, summary, forecasts, n_fits, n_bad = [], [], [], 0, 0

    for program, series in series_by_program.items():
        preds, summary_row, forecast_row, fits, bad = process_program(program, series, outdir)
        all_preds.append(preds)
        summary.append(summary_row)
        forecasts.append(forecast_row)
        n_fits += fits
        n_bad += bad

    pd.DataFrame(forecasts).to_csv(outdir / "forecast_sarima.csv", index=False)
    if not all_preds:
        raise ValueError("No back-test predictions were produced; check the input data")
    preds_df = pd.concat(all_preds, ignore_index=True).round(2)
    preds_df.to_csv(outdir / "backtest_predictions.csv", index=False)
    summary_df = pd.DataFrame(summary)

    first, last = monthly.index[-BACKTEST_MONTHS], monthly.index[-1]
    write_report(outdir / "backtest_report.md", summary_df, first, last, n_fits, n_bad)
    print(summary_df.round(2).to_string(index=False))
    print("Wrote forecast_sarima.csv, backtest_report.md and backtest_predictions.csv")


if __name__ == "__main__":
    main()

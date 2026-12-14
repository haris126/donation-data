import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sarima_model import (  # noqa: E402
    BACKTEST_MONTHS,
    BASELINE_WINDOW,
    rolling_backtest,
    write_report,
)


def synthetic_series(n: int = 12) -> pd.Series:
    """Monthly series with a mild trend so SARIMA has something to fit."""
    idx = pd.date_range("2022-01-01", periods=n, freq="MS")
    values = 100 + 10 * np.arange(n) + 5 * np.sin(np.arange(n))
    return pd.Series(values, index=idx, name="Education")


def test_rolling_backtest_row_count_and_no_leakage():
    series = synthetic_series(12)
    preds, not_converged = rolling_backtest(series, n_test=BACKTEST_MONTHS)

    # One row per back-test month, covering the last BACKTEST_MONTHS months.
    assert len(preds) == BACKTEST_MONTHS
    assert list(preds.columns) == ["month", "actual", "sarima_pred", "baseline_pred"]
    assert preds["month"].tolist() == [d.date() for d in series.index[-BACKTEST_MONTHS:]]
    assert not_converged <= BACKTEST_MONTHS

    # No leakage: each recorded month is predicted from earlier data only.
    for i in range(len(series) - BACKTEST_MONTHS, len(series)):
        train = series.iloc[:i]
        assert train.index.max() < series.index[i]
        row = preds.loc[preds["month"] == series.index[i].date()].iloc[0]
        assert row["actual"] == series.iloc[i]
        assert np.isclose(row["baseline_pred"], train.tail(BASELINE_WINDOW).mean())


def test_write_report_contains_mae_table_header(tmp_path):
    summary = pd.DataFrame(
        [
            {"program": "Education", "sarima_mae": 1200.0, "baseline_mae": 1500.0, "mean_actual": 5000.0},
            {"program": "Healthcare", "sarima_mae": 900.0, "baseline_mae": 800.0, "mean_actual": 4000.0},
        ]
    )
    path = tmp_path / "backtest_report.md"
    write_report(
        path,
        summary,
        pd.Timestamp("2023-06-01"),
        pd.Timestamp("2023-11-01"),
        n_fits=14,
        n_bad=0,
    )

    report = path.read_text(encoding="utf-8")
    assert (
        "| Program | SARIMA MAE | Baseline MAE | Mean monthly actual | SARIMA MAE as % of mean |"
        in report
    )
    assert "| Education | 1,200.00 | 1,500.00 | 5,000.00 | 24.0% |" in report
    # Mixed result: SARIMA wins for Education only.
    assert "SARIMA beat the 3-month-average baseline only for Education" in report

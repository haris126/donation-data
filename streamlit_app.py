"""Donation forecast dashboard: actual vs baseline vs SARIMA, with back-test MAE.

Run locally:  streamlit run streamlit_app.py
Reads only committed files: cleaned_donations.csv, forecast_baseline.csv,
forecast_sarima.csv, backtest_predictions.csv and backtest_report.md.
"""
import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from baseline_forecast import monthly_totals

ROOT = Path(__file__).resolve().parent
ACTUAL, BASELINE, SARIMA = "Actual", "Baseline (3-mo avg)", "SARIMA"
COLORS = {ACTUAL: "#1f77b4", BASELINE: "#ff7f0e", SARIMA: "#2ca02c"}

st.set_page_config(page_title="Donation forecasts", page_icon="📈", layout="wide")


@st.cache_data
def load_data():
    donations = pd.read_csv(ROOT / "cleaned_donations.csv", parse_dates=["date"])
    monthly = monthly_totals(donations)
    monthly["month"] = monthly["month"].dt.to_timestamp()
    return {
        "monthly": monthly,
        "baseline": pd.read_csv(ROOT / "forecast_baseline.csv", parse_dates=["forecast_month"]),
        "sarima": pd.read_csv(ROOT / "forecast_sarima.csv", parse_dates=["forecast_month"]),
        "backtest": pd.read_csv(ROOT / "backtest_predictions.csv", parse_dates=["month"]),
        "mae": parse_mae_table((ROOT / "backtest_report.md").read_text(encoding="utf-8")),
    }


def parse_mae_table(markdown: str) -> pd.DataFrame:
    """Pull the Program / SARIMA MAE / Baseline MAE columns out of backtest_report.md."""
    rows = []
    for line in markdown.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and re.fullmatch(r"[\d,]+(\.\d+)?", cells[1]):
            rows.append(
                {
                    "program": cells[0],
                    "sarima_mae": float(cells[1].replace(",", "")),
                    "baseline_mae": float(cells[2].replace(",", "")),
                }
            )
    return pd.DataFrame(rows, columns=["program", "sarima_mae", "baseline_mae"])


def money(x: float) -> str:
    return f"${x:,.0f}"


def first_row(df: pd.DataFrame, program: str, source: str) -> pd.Series:
    """Return the single row for `program`, or stop the app with a clear message."""
    if df.empty:
        st.error(
            f"No {source} data found for {program!r}. "
            "Re-run the pipeline so the CSV files include this program."
        )
        st.stop()
    return df.iloc[0]


data = load_data()
programs = sorted(data["monthly"]["program"].unique())

st.sidebar.header("Filters")
program = st.sidebar.selectbox("Program", programs)
st.sidebar.caption(
    "Forecasts are one month ahead. The baseline is the average of the previous 3 months; "
    "SARIMA is fitted per program."
)

st.title("Donation forecasts")
st.subheader(program)

# ---- data for the selected program -------------------------------------------------
hist = data["monthly"].query("program == @program").sort_values("month")
bt = data["backtest"].query("program == @program").sort_values("month")
next_base = first_row(data["baseline"].query("program == @program"), program, "baseline forecast")
next_sarima = first_row(data["sarima"].query("program == @program"), program, "SARIMA forecast")
mae = first_row(data["mae"].query("program == @program"), program, "back-test MAE")

# ---- next-month forecast -----------------------------------------------------------
forecast_month = next_base["forecast_month"]
c1, c2 = st.columns(2)
c1.metric(f"Baseline forecast, {forecast_month:%b %Y}", money(next_base["forecast_amount"]))
c2.metric(f"SARIMA forecast, {forecast_month:%b %Y}", money(next_sarima["forecast_amount"]))

# ---- chart: actual vs both forecasts ----------------------------------------------
actual = hist.rename(columns={"monthly_total": "value"})[["month", "value"]].assign(series=ACTUAL)
base_line = pd.concat(
    [
        bt[["month", "baseline_pred"]].rename(columns={"baseline_pred": "value"}),
        pd.DataFrame({"month": [forecast_month], "value": [next_base["forecast_amount"]]}),
    ]
).assign(series=BASELINE)
sarima_line = pd.concat(
    [
        bt[["month", "sarima_pred"]].rename(columns={"sarima_pred": "value"}),
        pd.DataFrame({"month": [forecast_month], "value": [next_sarima["forecast_amount"]]}),
    ]
).assign(series=SARIMA)
chart_df = pd.concat([actual, base_line, sarima_line], ignore_index=True)

chart = (
    alt.Chart(chart_df)
    .mark_line(point=True)
    .encode(
        x=alt.X("month:T", title="Month"),
        y=alt.Y("value:Q", title="Monthly total donations (USD)"),
        color=alt.Color(
            "series:N",
            scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
            legend=alt.Legend(title=None, orient="top"),
        ),
        strokeDash=alt.condition(alt.datum.series == ACTUAL, alt.value([1, 0]), alt.value([5, 3])),
        tooltip=[
            alt.Tooltip("series:N", title="Series"),
            alt.Tooltip("month:T", title="Month", format="%b %Y"),
            alt.Tooltip("value:Q", title="USD", format=",.0f"),
        ],
    )
    .properties(height=380)
)
st.altair_chart(chart, use_container_width=True)
st.caption(
    f"Solid line: actual monthly totals. Dashed lines: back-test forecasts for the last "
    f"{len(bt)} months, then the forecast for {forecast_month:%b %Y}."
)

# ---- MAE beneath the charts --------------------------------------------------------
st.markdown("#### Back-test error (MAE)")
m1, m2, m3 = st.columns(3)
m1.metric("SARIMA MAE", money(mae["sarima_mae"]), delta=f"{mae['sarima_mae'] - mae['baseline_mae']:+,.0f} vs baseline", delta_color="inverse")
m2.metric("Baseline MAE", money(mae["baseline_mae"]))
better = "SARIMA" if mae["sarima_mae"] < mae["baseline_mae"] else "The baseline"
m3.metric("Lower error", better)
st.caption(
    f"MAE = average of |actual - forecast| over {len(bt)} one-month-ahead forecasts "
    f"({bt['month'].min():%b %Y} to {bt['month'].max():%b %Y}). Lower is better. "
    "With only 24 months of history and 6 test points, the comparison is tentative."
)

with st.expander("Back-test details"):
    detail = bt.assign(month=bt["month"].dt.strftime("%b %Y"))[
        ["month", "actual", "baseline_pred", "sarima_pred"]
    ].rename(
        columns={
            "month": "Month",
            "actual": "Actual",
            "baseline_pred": "Baseline forecast",
            "sarima_pred": "SARIMA forecast",
        }
    )
    st.dataframe(detail.style.format({c: "{:,.0f}" for c in detail.columns[1:]}), hide_index=True, use_container_width=True)

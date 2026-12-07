"""Baseline forecast: next month's total donation per program = mean of the previous 3 months."""
import argparse

import pandas as pd

WINDOW = 3


def monthly_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Total donations per program per calendar month, keeping only complete months."""
    first, last = df["date"].min(), df["date"].max()
    monthly = (
        df.groupby(["program", df["date"].dt.to_period("M")])["amount"]
        .sum()
        .rename("monthly_total")
        .reset_index()
        .rename(columns={"date": "month"})
    )
    # The first/last month may be partial, which would drag the average down.
    if first.day != 1:
        monthly = monthly[monthly["month"] != first.to_period("M")]
    if last != last + pd.offsets.MonthEnd(0):
        monthly = monthly[monthly["month"] != last.to_period("M")]
    return monthly


def build_forecast(df: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    monthly = monthly_totals(df)
    rows = []
    for program, g in monthly.groupby("program"):
        g = g.sort_values("month")
        if len(g) < window:
            raise ValueError(f"{program}: need at least {window} complete months, found {len(g)}")
        last_months = g.tail(window)
        rows.append(
            {
                "program": program,
                "forecast_month": (last_months["month"].iloc[-1] + 1).to_timestamp().date(),
                "forecast_amount": round(last_months["monthly_total"].mean(), 2),
            }
        )
    return pd.DataFrame(rows, columns=["program", "forecast_month", "forecast_amount"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="cleaned_donations.csv")
    parser.add_argument("--output", default="forecast_baseline.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input, parse_dates=["date"])
    forecast = build_forecast(df)
    forecast.to_csv(args.output, index=False)
    print(f"Wrote {len(forecast)} rows to {args.output}")
    print(forecast.to_string(index=False))


if __name__ == "__main__":
    main()
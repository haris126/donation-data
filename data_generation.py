"""Generate synthetic donation records (date, program, amount) for the past two years."""
import numpy as np
import pandas as pd

SEED = 42
PROGRAMS = {
    # program: (avg donations/day, median gift, spread)
    "Education":   (3.0, 50, 0.9),
    "Healthcare":  (2.0, 75, 1.0),
    "Food Relief": (4.0, 25, 0.8),
}

def seasonal_factor(date: pd.Timestamp) -> float:
    factor = 1.0
    if date.month == 12:
        factor *= 2.2          # year-end giving
    elif date.month == 11:
        factor *= 1.3
    if date.weekday() >= 5:
        factor *= 0.8          # quieter weekends
    return factor

def generate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    end = pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(years=2) + pd.Timedelta(days=1)
    rows = []
    for date in pd.date_range(start, end, freq="D"):
        for program, (rate, median, sigma) in PROGRAMS.items():
            n = rng.poisson(rate * seasonal_factor(date))
            amounts = rng.lognormal(np.log(median), sigma, n)
            # round to whole dollars mostly, cents occasionally
            amounts = np.where(rng.random(n) < 0.8, np.round(amounts), np.round(amounts, 2))
            amounts = np.clip(amounts, 5, 5000)
            rows += [(date.date(), program, a) for a in amounts]
    return pd.DataFrame(rows, columns=["date", "program", "amount"])

if __name__ == "__main__":
    df = generate()
    df.to_csv("donations.csv", index=False)
    print(f"Wrote {len(df):,} rows to donations.csv")
    print(df.groupby("program")["amount"].agg(["count", "sum", "median"]))

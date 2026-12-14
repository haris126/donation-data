import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_forecast_output_shape(tmp_path):
    out = tmp_path / "forecast_baseline.csv"
    subprocess.run(
        [sys.executable, "baseline_forecast.py", "--output", str(out)],
        cwd=ROOT,
        check=True,
    )
    df = pd.read_csv(out)

    assert list(df.columns) == ["program", "forecast_month", "forecast_amount"]
    assert len(df) == 3                      # one row per program
    assert df["program"].nunique() == 3
    assert df["forecast_month"].nunique() == 1
    assert df["forecast_amount"].notna().all()
    assert (df["forecast_amount"] > 0).all()

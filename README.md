# Donation Data

Synthetic donation records for prototyping fundraising analytics and dashboards.

## Purpose
Provide a realistic, reproducible dataset (no real donor data) covering the past
two years across three programs, so analysis and reporting work can start early.

## Structure
- `data_generation.py`: generates the dataset (seeded, so output is reproducible)
- `donations.csv`: generated output with columns `date`, `program`, `amount`
- `requirements.txt`: Python dependencies

## Usage
    pip install -r requirements.txt
    python data_generation.py

## Data notes
- Date range: the 2 years ending on the day the script is run
- Programs: Education, Healthcare, Food Relief
- Amounts are in USD, right-skewed (many small gifts, a few large ones)
- December giving spikes; weekends are slightly lower

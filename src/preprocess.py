"""Clean the raw data, build features and the target, and save the training table.

Run from the project folder:  python src/preprocess.py
"""
from pathlib import Path

import pandas as pd

from features import FEATURES, RAIN_THRESHOLD_MM, TARGET, add_features

RAW = Path("data/raw/cabadbaran_weather_2010_2024.csv")
OUT = Path("data/processed/cabadbaran_processed.csv")

# 1. Load and sort by date
df = pd.read_csv(RAW, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
print(f"Raw rows: {len(df)}")

# 2. Clean: remove duplicate days and rows with missing values
print(f"Duplicate dates removed: {df['date'].duplicated().sum()}")
df = df.drop_duplicates(subset="date")
print(f"Rows with missing values removed: {df.isna().any(axis=1).sum()}")
df = df.dropna().reset_index(drop=True)

# 3. Yesterday's rain and tomorrow's answer
df["rain_yesterday_mm"] = df["precipitation_sum"].shift(1)
rain_next_day = df["precipitation_sum"].shift(-1)
df[TARGET] = (rain_next_day >= RAIN_THRESHOLD_MM).astype(int)

# The first day has no "yesterday" and the last day has no "tomorrow": drop both.
df = df[df["rain_yesterday_mm"].notna() & rain_next_day.notna()]

# 4. Engineered features (month and wind direction as sin/cos)
df = add_features(df)

# 5. Keep only what training needs and save
df = df[["date"] + FEATURES + [TARGET]]
OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)

print(f"Saved {len(df)} rows to {OUT}")
print("Class balance (share of days):")
print(df[TARGET].value_counts(normalize=True).rename({0: "No Rain", 1: "Rain"}).round(3))
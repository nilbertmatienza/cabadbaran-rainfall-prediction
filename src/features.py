"""Feature rules shared by preprocessing, training and the app."""
import numpy as np
import pandas as pd

# A day counts as "Rain" when it gets this much precipitation or more.
RAIN_THRESHOLD_MM = 5.0

TARGET = "rain_tomorrow"

FEATURES = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "dew_point_2m_mean",
    "pressure_msl_mean",
    "cloud_cover_mean",
    "wind_speed_10m_mean",
    "wind_dir_sin",
    "wind_dir_cos",
    "rain_today_mm",
    "rain_yesterday_mm",
    "month_sin",
    "month_cos",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered columns.

    df needs: date, the six weather columns above, wind_direction_10m_dominant,
    precipitation_sum (today's rain) and rain_yesterday_mm.
    """
    df = df.copy()
    month = pd.to_datetime(df["date"]).dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    direction = np.deg2rad(df["wind_direction_10m_dominant"])
    df["wind_dir_sin"] = np.sin(direction)
    df["wind_dir_cos"] = np.cos(direction)

    df["rain_today_mm"] = df["precipitation_sum"]
    return df
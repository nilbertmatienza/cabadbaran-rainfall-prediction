"""Download daily historical weather data for Cabadbaran City from Open-Meteo.

Source: Open-Meteo Historical Weather API (https://open-meteo.com), CC BY 4.0.
Run from the project folder:  python src/download_data.py
"""
from pathlib import Path

import pandas as pd
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
PARAMS = {
    "latitude": 9.12,
    "longitude": 125.53,
    "start_date": "2010-01-01",
    "end_date": "2024-12-31",
    "daily": ",".join([
        "temperature_2m_mean",          # average air temperature, °C
        "temperature_2m_max",           # highest temperature, °C
        "temperature_2m_min",           # lowest temperature, °C
        "relative_humidity_2m_mean",    # average humidity, %
        "dew_point_2m_mean",            # average dew point, °C
        "pressure_msl_mean",            # average sea-level air pressure, hPa
        "cloud_cover_mean",             # average cloud cover, %
        "wind_speed_10m_mean",          # average wind speed, km/h
        "wind_direction_10m_dominant",  # main wind direction, degrees (0 = north)
        "precipitation_sum",            # total rain that day, mm
    ]),
    "timezone": "Asia/Manila",
}

print("Downloading from Open-Meteo...")
response = requests.get(URL, params=PARAMS, timeout=120)
response.raise_for_status()  # stops with an error if the download failed

df = pd.DataFrame(response.json()["daily"]).rename(columns={"time": "date"})

out = Path("data/raw/cabadbaran_weather_2010_2024.csv")
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)

print(f"Saved {len(df)} rows and {df.shape[1]} columns to {out}")
print("Missing values per column:")
print(df.isna().sum())
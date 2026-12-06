"""Cabadbaran Rain Predictor: Streamlit web app.

Run from the project folder:  streamlit run app/app.py
"""
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from features import FEATURES, RAIN_THRESHOLD_MM, add_features  # noqa: E402

LAT, LON = 9.12, 125.53
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_VARS = [
    "temperature_2m_mean", "relative_humidity_2m_mean", "dew_point_2m_mean",
    "pressure_msl_mean", "cloud_cover_mean", "wind_speed_10m_mean",
    "wind_direction_10m_dominant", "precipitation_sum",
]

# Each input: label, unit, lowest allowed, highest allowed
FIELDS = {
    "temperature_2m_mean": ("Average temperature", "°C", 15.0, 40.0),
    "relative_humidity_2m_mean": ("Average humidity", "%", 0.0, 100.0),
    "dew_point_2m_mean": ("Average dew point", "°C", 5.0, 35.0),
    "pressure_msl_mean": ("Air pressure (sea level)", "hPa", 900.0, 1050.0),
    "cloud_cover_mean": ("Average cloud cover", "%", 0.0, 100.0),
    "wind_speed_10m_mean": ("Average wind speed", "km/h", 0.0, 200.0),
    "wind_direction_10m_dominant": ("Wind direction (0 = N, 90 = E)", "°", 0.0, 360.0),
    "precipitation_sum": ("Rain today", "mm", 0.0, 500.0),
    "rain_yesterday_mm": ("Rain yesterday", "mm", 0.0, 500.0),
}

st.set_page_config(page_title="Cabadbaran Rain Predictor", page_icon="🌧️")


@st.cache_resource
def load_model():
    model = joblib.load(ROOT / "models" / "model.pkl")
    info = json.loads((ROOT / "models" / "model_info.json").read_text())
    return model, info


@st.cache_data(ttl=1800)  # re-download at most every 30 minutes
def fetch_recent_weather():
    params = {
        "latitude": LAT, "longitude": LON, "daily": ",".join(WEATHER_VARS),
        "past_days": 7, "forecast_days": 1, "timezone": "Asia/Manila",
    }
    response = requests.get(FORECAST_URL, params=params, timeout=15)
    response.raise_for_status()
    return pd.DataFrame(response.json()["daily"]).rename(columns={"time": "date"})


def autofill():
    """Fill the form with today's and yesterday's weather from Open-Meteo."""
    try:
        recent = fetch_recent_weather()
    except requests.RequestException:
        st.session_state.autofill_error = (
            "Could not reach Open-Meteo. Check your internet connection, "
            "or type the values yourself."
        )
        return
    today, yesterday = recent.iloc[-1], recent.iloc[-2]
    values = {col: today[col] for col in WEATHER_VARS}
    values["rain_yesterday_mm"] = yesterday["precipitation_sum"]
    for key, value in values.items():
        _, _, low, high = FIELDS[key]
        st.session_state[key] = None if pd.isna(value) else min(max(float(value), low), high)
    st.session_state.recent = recent
    st.session_state.autofill_error = None


def advice(prob):
    if prob >= 0.7:
        return ("High chance of significant rain. Bring an umbrella, avoid flood-prone "
                "roads, and watch for class suspension announcements.")
    if prob >= 0.4:
        return "Rain is possible. Bring an umbrella just in case."
    return "Significant rain is unlikely tomorrow, but light showers are still possible."


# ---------------- Page ----------------
st.title("🌧️ Cabadbaran Rain Predictor")
st.caption(f"Predicts whether Cabadbaran City will get significant rain "
           f"({RAIN_THRESHOLD_MM:g} mm or more) tomorrow, using a machine learning model "
           f"trained on 2010–2023 weather data.")

try:
    model, info = load_model()
except FileNotFoundError:
    st.error("Model files not found. Run `python src/train.py` first.")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

tab_predict, tab_model, tab_help = st.tabs(["Predict", "Model info", "How to use"])

with tab_predict:
    st.button("📡 Auto-fill today's weather", on_click=autofill,
              help="Gets today's and yesterday's weather for Cabadbaran from Open-Meteo.")
    if st.session_state.get("autofill_error"):
        st.error(st.session_state.autofill_error)

    today_date = st.date_input("Today's date", value="today")

    values = {}
    left, right = st.columns(2)
    for i, (key, (label, unit, low, high)) in enumerate(FIELDS.items()):
        with (left if i % 2 == 0 else right):
            values[key] = st.number_input(
                f"{label} ({unit})", min_value=low, max_value=high, value=None,
                step=0.1, key=key, placeholder=f"{low:g} to {high:g}",
            )

    if st.button("Predict tomorrow's rain", type="primary"):
        missing = [FIELDS[k][0] for k, v in values.items() if v is None]
        if missing:
            st.error("Please fill in: " + ", ".join(missing))
        elif values["dew_point_2m_mean"] > values["temperature_2m_mean"] + 0.5:
            st.error("Dew point cannot be higher than the temperature. Please check both values.")
        else:
            row = pd.DataFrame([{"date": pd.Timestamp(today_date), **values}])
            X = add_features(row)[FEATURES]
            prob = float(model.predict_proba(X)[0, 1])
            label = "Rain" if prob >= 0.5 else "No Rain"

            st.subheader(f"Tomorrow: {'🌧️' if label == 'Rain' else '⛅'} {label}")
            st.metric("Chance of significant rain", f"{prob:.0%}")
            st.progress(prob)
            st.info(advice(prob))

            st.session_state.history.append({
                "date entered": str(today_date),
                "prediction for tomorrow": label,
                "chance of rain": f"{prob:.0%}",
            })

    if "recent" in st.session_state:
        st.subheader("Rain in the last 7 days")
        chart = st.session_state.recent.set_index("date")["precipitation_sum"]
        st.bar_chart(chart, y_label="Rain (mm)")
        st.caption(f"Days with {RAIN_THRESHOLD_MM:g} mm or more count as Rain. "
                   "Today's value is Open-Meteo's estimate so far.")

    if st.session_state.history:
        st.subheader("Your predictions")
        history = pd.DataFrame(st.session_state.history)
        st.dataframe(history, hide_index=True)
        st.download_button("Download history (CSV)", history.to_csv(index=False),
                           "prediction_history.csv", "text/csv")

with tab_model:
    st.subheader(f"Model: {info['model_name']}")
    st.write(f"Trained on {info['trained_on']} and tested on {info['tested_on']}, "
             "a year the model never saw during training.")
    metrics = info["test_metrics"]
    cols = st.columns(4)
    for col, name in zip(cols, ["accuracy", "precision", "recall", "f1"]):
        col.metric(name.capitalize() if name != "f1" else "F1-score", f"{metrics[name]:.2f}")

    results_file = ROOT / "docs" / "results_test.csv"
    if results_file.exists():
        st.write("Comparison with the baselines on 2024:")
        st.dataframe(pd.read_csv(results_file).round(3), hide_index=True)
    for image in ["confusion_matrix.png", "feature_importance.png"]:
        if (ROOT / "docs" / image).exists():
            st.image(str(ROOT / "docs" / image))

with tab_help:
    st.markdown(f"""
**How to use**

1. Click **Auto-fill today's weather**, or type today's values yourself.
2. Check the date and the values. Every field must be filled.
3. Click **Predict tomorrow's rain**.
4. Read the chance of rain and the advice.

**What the result means:** "Rain" means {RAIN_THRESHOLD_MM:g} mm or more of rain tomorrow,
enough to get wet and, on heavy days, to cause flooding.

**Limits:** this is a student project, not an official forecast. Always follow
PAGASA advisories and announcements from the LGU and your school.

**Data:** weather data by [Open-Meteo.com](https://open-meteo.com) (CC BY 4.0).
""")
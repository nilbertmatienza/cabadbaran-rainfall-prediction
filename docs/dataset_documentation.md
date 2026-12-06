# Dataset and Preparation Documentation

**Project:** Rainfall Prediction for Cabadbaran City Using Machine Learning
**Members:** Nilbert T. Matienza and Art Florence T. Umas-as — BSCpE-2, CKUL3
**Course:** CpE Elective 1, 1st Semester A.Y. 2026–2027

## 1. Source

| Item | Details |
| --- | --- |
| Provider | Open-Meteo Historical Weather API — <https://open-meteo.com/en/docs/historical-weather-api> |
| License | CC BY 4.0 (weather data by Open-Meteo.com) |
| Location | Cabadbaran City, Agusan del Norte — latitude 9.12, longitude 125.53 |
| Period | 1 January 2010 to 31 December 2024, one record per day |
| Timezone | Asia/Manila |
| Data type | ERA5 reanalysis: a modeled estimate built from satellite, weather station and weather balloon observations, given for a grid area around the coordinates |
| Downloaded with | `src/download_data.py` |
| Saved as | `data/raw/cabadbaran_weather_2010_2024.csv` |

**Exact request used** (opening it returns the same data as JSON):

```
https://archive-api.open-meteo.com/v1/archive?latitude=9.12&longitude=125.53&start_date=2010-01-01&end_date=2024-12-31&daily=temperature_2m_mean,temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean,dew_point_2m_mean,pressure_msl_mean,cloud_cover_mean,wind_speed_10m_mean,wind_direction_10m_dominant,precipitation_sum&timezone=Asia/Manila
```

## 2. Collection method

The script `src/download_data.py` sends one request to the Open-Meteo archive API with Cabadbaran's coordinates, the date range and the list of daily variables. The reply (JSON) is converted into a table with one row per day and saved as a CSV file. Anyone can re-run the script to get the same data:

```
python src/download_data.py
```

No data was collected by hand, and no records were created, copied or augmented.

## 3. Records

| Item | Value |
| --- | --- |
| Original daily records | **5,479** (more than the 5,000 minimum) |
| Columns | 11 (date + 10 weather variables) |
| Missing values | 0 |
| Duplicate dates | 0 |
| Synthetic, duplicated or augmented records | None |
| Records after preprocessing | 5,477 (see section 6) |

## 4. Variables

| Column | Unit | Meaning | Min | Mean | Max |
| --- | --- | --- | --- | --- | --- |
| date | — | Day of the record | 2010-01-01 | — | 2024-12-31 |
| temperature_2m_mean | °C | Average air temperature at 2 m | 23.0 | 26.7 | 30.2 |
| temperature_2m_max | °C | Highest temperature of the day | 23.9 | 29.7 | 35.3 |
| temperature_2m_min | °C | Lowest temperature of the day | 18.7 | 24.2 | 28.2 |
| relative_humidity_2m_mean | % | Average relative humidity | 56.0 | 85.1 | 98.0 |
| dew_point_2m_mean | °C | Average dew point | 18.0 | 23.9 | 26.1 |
| pressure_msl_mean | hPa | Average air pressure at sea level | 1001.0 | 1009.8 | 1016.7 |
| cloud_cover_mean | % | Average cloud cover | 6.0 | 79.1 | 100.0 |
| wind_speed_10m_mean | km/h | Average wind speed at 10 m | 1.6 | 5.9 | 30.8 |
| wind_direction_10m_dominant | degrees | Main wind direction (0 = north, 90 = east) | 0 | — | 360 |
| precipitation_sum | mm | Total rain for the day | 0.0 | 7.0 | 274.2 |

## 5. Target variable

**`rain_tomorrow`** = 1 (Rain) if the **next day's** `precipitation_sum` is **5 mm or more**, otherwise 0 (No Rain).

| Threshold | Share of days counted as Rain |
| --- | --- |
| 0.1 mm | 91.1% |
| 1 mm | 74.4% |
| **5 mm (chosen)** | **39.0%** |
| 10 mm | 21.0% |

**Why 5 mm:** at 0.1 mm, 91% of days count as Rain, so a model could simply predict Rain every day and learn nothing useful. A 5 mm threshold gives a workable balance and matches rain that affects commuting, classes and flooding ("significant rain").

**Final class balance (5,477 records):** 3,342 No Rain (61%) and 2,135 Rain (39%).

## 6. Preprocessing steps

Done by `src/preprocess.py`, using the feature rules in `src/features.py`.

1. Loaded the raw CSV and sorted it by date.
2. Checked for and removed duplicate dates (0 found) and rows with missing values (0 found).
3. Created `rain_yesterday_mm` (the previous day's rain) and the target `rain_tomorrow` (from the next day's rain).
4. Removed the first day (it has no "yesterday") and the last day (it has no "tomorrow"): 5,479 → 5,477 records.
5. Converted **month** into `month_sin` and `month_cos`, and **wind direction** into `wind_dir_sin` and `wind_dir_cos`. These values are circular: December is next to January, and 359° is next to 1°. Sine and cosine keep that closeness, while the raw numbers would treat them as far apart.
6. Renamed today's rain to `rain_today_mm`.
7. Saved the training table as `data/processed/cabadbaran_processed.csv`.
8. In training (`src/train.py`), split the data **by time**, never randomly:

| Set | Years | Days | Used for |
| --- | --- | --- | --- |
| Training | 2010–2021 | 4,382 | Fitting the models |
| Validation | 2022–2023 | 730 | Choosing the best model |
| Test | 2024 | 365 | Final score on an unseen year |

   A random split would let the model learn from days that come after the day it predicts, which cannot happen in real use and makes scores look better than they are.
9. Scaled features with `StandardScaler` for Logistic Regression only (inside its pipeline). Tree models (Random Forest, XGBoost) do not need scaling.
10. Used class weights (`class_weight="balanced"`, `scale_pos_weight` for XGBoost) so the smaller Rain class is not ignored.

## 7. Final features (12)

| Feature | Comes from |
| --- | --- |
| temperature_2m_mean | Raw data |
| relative_humidity_2m_mean | Raw data |
| dew_point_2m_mean | Raw data |
| pressure_msl_mean | Raw data |
| cloud_cover_mean | Raw data |
| wind_speed_10m_mean | Raw data |
| wind_dir_sin, wind_dir_cos | Wind direction |
| rain_today_mm | Today's precipitation |
| rain_yesterday_mm | Yesterday's precipitation |
| month_sin, month_cos | Date |

## 8. Exploration findings

All charts were made in `notebooks/01_eda.ipynb`.

### Rainfall by month

![Average daily rainfall by month](rain_by_month.png)

Cabadbaran is wettest from November to February, with January the rainiest month (about 12.5 mm per day on average), followed by December (about 9.6 mm). The driest months are April (4.7 mm) and August (4.6 mm), but every month averages more than 4 mm, so there is no true dry season. This seasonal pattern is why month is included as a feature.

### Class balance

![Class balance](class_balance.png)

About 61% of days are followed by a day with no significant rain and 39% by a day with 5 mm or more. The classes are somewhat imbalanced but not extreme. Because a model that always predicts "No Rain" would already be about 61% accurate, models are compared using the F1-score instead of accuracy, and class weights are used during training.

### Correlation

![Correlation heatmap](correlation_heatmap.png)

The features most related to rain tomorrow are humidity (0.28), today's rain (0.23) and cloud cover (0.20), while higher temperatures go with less rain tomorrow (about −0.19). All these correlations are weak (below 0.3), so no single variable can predict rain on its own and the model must combine several features. Average and maximum temperature are strongly correlated (0.87), so they carry similar information. Wind direction shows almost no linear correlation, but correlation cannot measure circular values, which is why it is converted to sine and cosine.

## 9. Limitations

- The data is reanalysis for a grid area, not readings from a single rain gauge in Cabadbaran.
- Only one location is used, and the model predicts one day ahead only.
- Daily averages hide changes within the day (for example, an afternoon thunderstorm).

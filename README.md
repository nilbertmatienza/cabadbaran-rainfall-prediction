# Rainfall Prediction for Cabadbaran City Using Machine Learning

A web app that predicts whether Cabadbaran City will get **significant rain (5 mm or more) tomorrow**, so students, commuters and residents can prepare earlier.

**Live app:** <https://cabadbaran-rainfall-prediction-yjymkwsfj3dtk2mgxqsxyb.streamlit.app>

**Members:** Nilbert T. Matienza and Art Florence T. Umas-as — BSCpE-2, CKUL3
**Course:** CpE Elective 1 (Applied Machine Learning and Software Development), 1st Semester A.Y. 2026–2027

![App screenshot](docs/screenshots/03_prediction.png)

## Problem

Cabadbaran gets frequent heavy rain that leads to flooding and class suspensions. Most people only know it will rain when it is already raining. This project uses 15 years of local weather data to estimate tomorrow's chance of significant rain from today's weather.

**Who benefits:** students and parents (planning for possible class suspensions), commuters, and residents of flood-prone areas.

## Features of the app

| Feature | What it does |
| --- | --- |
| Input | A form for today's weather (temperature, humidity, dew point, pressure, cloud cover, wind speed and direction, rain today, rain yesterday) |
| Auto-fill | Fetches today's and yesterday's Cabadbaran weather from the Open-Meteo API with one click |
| Prediction | Runs the trained XGBoost model on the inputs |
| Results | Rain or No Rain, the percentage chance, a progress bar and advice |
| Validation | Allowed range on every field, a message for empty fields, a dew point check, and clear errors when the model file or the internet is missing |
| Extras | Rain chart for the last 7 days, prediction history with CSV download, a Model info tab with test scores and charts, and a How to use tab |

## Dataset

| Item | Details |
| --- | --- |
| Source | [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 reanalysis) |
| License | CC BY 4.0 — weather data by [Open-Meteo.com](https://open-meteo.com) |
| Location | Cabadbaran City — latitude 9.12, longitude 125.53 |
| Period | 1 January 2010 to 31 December 2024 (daily) |
| Original records | **5,479** (no missing values, no duplicates, no synthetic data) |
| Target | `rain_tomorrow` = 1 if the next day's rain is 5 mm or more |
| Class balance | 61% No Rain, 39% Rain |

Full details, including preprocessing steps and exploration charts: **[docs/dataset_documentation.md](docs/dataset_documentation.md)**

Raw data file: [data/raw/cabadbaran_weather_2010_2024.csv](data/raw/cabadbaran_weather_2010_2024.csv)

## Method

1. **Download** the data from Open-Meteo (`src/download_data.py`).
2. **Explore** it: rainfall by month, class balance, correlations (`notebooks/01_eda.ipynb`).
3. **Preprocess**: create the target and lag features, convert month and wind direction to sine/cosine (`src/preprocess.py`, `src/features.py`).
4. **Split by time**: train 2010–2021 (4,382 days), validate 2022–2023 (730 days), test 2024 (365 days).
5. **Train and compare** two baselines and three models (`src/train.py`). The model with the best **validation F1-score** is chosen, retrained on 2010–2023, and tested once on 2024.
6. **Deploy** the saved model in a Streamlit web app (`app/app.py`).

## Results

### Validation (2022–2023) — used to choose the model

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Baseline: most common class | 0.503 | 0.000 | 0.000 | 0.000 | – |
| Baseline: same as today | 0.655 | 0.653 | 0.653 | 0.653 | – |
| Logistic Regression | 0.644 | 0.631 | 0.683 | 0.656 | 0.705 |
| Random Forest | 0.643 | 0.631 | 0.678 | 0.653 | 0.703 |
| **XGBoost (chosen)** | 0.647 | 0.624 | **0.730** | **0.673** | 0.690 |

### Test (2024) — final score on an unseen year

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Baseline: most common class | 0.622 | 0.000 | 0.000 | 0.000 | – |
| Baseline: same as today | 0.677 | 0.573 | 0.573 | 0.573 | – |
| Logistic Regression | 0.693 | 0.607 | 0.536 | 0.569 | 0.719 |
| Random Forest | 0.677 | 0.569 | 0.601 | 0.585 | 0.713 |
| **XGBoost (chosen)** | 0.658 | 0.542 | **0.609** | 0.573 | 0.710 |

Source: [docs/results_validation.csv](docs/results_validation.csv), [docs/results_test.csv](docs/results_test.csv)

**Interpretation:**

- XGBoost had the best F1-score on validation, so it was chosen before looking at the test year.
- On 2024 it catches more rainy days than the "same as today" baseline (recall 0.609 vs 0.573) with a similar F1-score, and unlike the baseline it gives a probability (ROC-AUC 0.71).
- The "most common class" baseline reaches 62% accuracy by never predicting Rain, which is why F1-score is used instead of accuracy.
- Predicting tomorrow's rain from one day of daily averages at one location is difficult; the small margin over persistence is an honest result, not a coding error.

![Confusion matrix](docs/confusion_matrix.png)

In 2024 the model correctly predicted 84 of 138 rainy days and 156 of 227 dry days. It gives more false alarms (71) than missed rain days (54), which suits the purpose: preparing for rain that does not come costs less than being caught unprepared.

![Feature importance](docs/feature_importance.png)

The model relies most on today's rain, then humidity, cloud cover, yesterday's rain and air pressure.

## Project structure

```
cabadbaran-rainfall-prediction/
├── app/app.py                  Streamlit web app
├── data/raw/                   Downloaded dataset (5,479 days)
├── data/processed/             Training table (5,477 days, 12 features + target)
├── docs/                       Dataset documentation, results, charts, screenshots
├── models/model.pkl            Trained XGBoost model
├── models/model_info.json      Model name, features and test scores
├── notebooks/01_eda.ipynb      Data exploration
├── src/download_data.py        Downloads the data from Open-Meteo
├── src/features.py             Feature rules shared by training and the app
├── src/preprocess.py           Cleans data and builds features and target
├── src/train.py                Trains, compares and saves the models
└── requirements.txt            Python libraries (pinned versions)
```

## Setup

Requires **Python 3.14 or 3.15** and **Git** on Windows.

```powershell
git clone https://github.com/nilbertmatienza/cabadbaran-rainfall-prediction.git
cd cabadbaran-rainfall-prediction
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.

## Reproduce the data and model

```powershell
python src/download_data.py
python src/preprocess.py
python src/train.py
```

## Run the app

```powershell
python -m streamlit run app/app.py
```

The app opens at <http://localhost:8501>.

## How to use

1. Click **Auto-fill today's weather**, or type today's values yourself.
2. Check the date and the values. Every field must be filled.
3. Click **Predict tomorrow's rain**.
4. Read the chance of rain and the advice. The **Model info** tab shows the model's test scores.

| Prediction | Model info |
| --- | --- |
| ![Prediction](docs/screenshots/03_prediction.png) | ![Model info](docs/screenshots/09_model_info.png) |

More screenshots, including the validation tests: [docs/screenshots](docs/screenshots)

## Limitations

- This is a student project, not an official forecast. Always follow PAGASA advisories and announcements from the LGU and your school.
- The data is reanalysis for a grid area, not a single rain gauge in Cabadbaran.
- One location only, and one day ahead only.

## Future work

- Add PAGASA rain gauge data and nearby towns.
- Predict the amount of rain, not only Rain / No Rain.
- Send SMS or push alerts when the chance of heavy rain is high.

## AI tools used

**Claude (Anthropic)**, an AI assistant, was used as a guide throughout the project. It helped us:

- plan the project steps after our proposal was approved,
- choose the 5 mm rain threshold and the time-based train/validation/test split,
- draft the starter code (`download_data.py`, `features.py`, `preprocess.py`, `train.py`, `app.py`) and the notebook cells,
- explain errors we ran into (Python environment, Jupyter kernel, Git and antivirus issues),
- draft the chart observations, this README and the dataset documentation.

**What we did ourselves:**

- Installed and set up Python, VS Code, Git, GitHub and the project environment on our own laptop.
- Created the GitHub repository, added Umas-as as a collaborator, and committed and pushed every step of the work.
- Ran every script and notebook cell ourselves: downloaded the dataset, explored it, preprocessed it, and trained and compared the models.
- Checked every output against what was expected (5,479 records, no missing values, the 61% / 39% class balance, and the model results tables).
- Fixed the problems we met along the way, such as a duplicate Python environment, the Jupyter kernel selection, the Git author name and a rejected push.
- Ran and tested the app, including the validation tests, and took all the screenshots in `docs/screenshots`.
- Deployed the app on Streamlit Community Cloud and tested it online.
- Reviewed the chart observations and documentation and checked that they match our real results.

We understand each part of the code, data, model and results, and we take responsibility for the final project.

## Data credit

Weather data by [Open-Meteo.com](https://open-meteo.com), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

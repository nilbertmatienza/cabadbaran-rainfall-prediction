"""Train baselines and three ML models, compare them, and save the best one.

Run from the project folder:  python src/train.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # save charts to files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import FEATURES, RAIN_THRESHOLD_MM, TARGET

DATA = Path("data/processed/cabadbaran_processed.csv")
MODELS_DIR = Path("models")
DOCS_DIR = Path("docs")
MODELS_DIR.mkdir(exist_ok=True)
DOCS_DIR.mkdir(exist_ok=True)

# ---------- 1. Split by time ----------
df = pd.read_csv(DATA, parse_dates=["date"])
year = df["date"].dt.year
train = df[year <= 2021]
val = df[(year >= 2022) & (year <= 2023)]
test = df[year == 2024]
print(f"Train: {len(train)} days | Validation: {len(val)} days | Test: {len(test)} days")

X_train, y_train = train[FEATURES], train[TARGET]
X_val, y_val = val[FEATURES], val[TARGET]
X_test, y_test = test[FEATURES], test[TARGET]


# ---------- 2. Models ----------
def make_models(y):
    """Fresh, untrained models. Class weights make Rain days count as much as No Rain days."""
    ratio = (y == 0).sum() / (y == 1).sum()
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced",
            random_state=42, n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=ratio,
            eval_metric="logloss", random_state=42,
        ),
    }


def score(name, y_true, y_pred, y_prob=None):
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if y_prob is not None else np.nan,
    }


def evaluate_all(X_fit, y_fit, X_eval, y_eval):
    """Train everything on X_fit, score everything on X_eval."""
    rows = []

    majority = DummyClassifier(strategy="most_frequent").fit(X_fit, y_fit)
    rows.append(score("Baseline: most common class", y_eval, majority.predict(X_eval)))

    same_as_today = (X_eval["rain_today_mm"] >= RAIN_THRESHOLD_MM).astype(int)
    rows.append(score("Baseline: same as today", y_eval, same_as_today))

    fitted = {}
    for name, model in make_models(y_fit).items():
        model.fit(X_fit, y_fit)
        prob = model.predict_proba(X_eval)[:, 1]
        rows.append(score(name, y_eval, (prob >= 0.5).astype(int), prob))
        fitted[name] = model
    return pd.DataFrame(rows), fitted


# ---------- 3. Choose the best model on validation (2022-2023) ----------
print("\n=== Validation 2022-2023 (used to choose the model) ===")
val_results, _ = evaluate_all(X_train, y_train, X_val, y_val)
print(val_results.round(3).to_string(index=False))

ml_only = val_results[~val_results["model"].str.startswith("Baseline")]
best_name = ml_only.loc[ml_only["f1"].idxmax(), "model"]
print(f"\nBest model by validation F1: {best_name}")

# ---------- 4. Retrain on 2010-2023, test once on 2024 ----------
X_fit = pd.concat([X_train, X_val])
y_fit = pd.concat([y_train, y_val])
print("\n=== Test 2024 (final score on an unseen year) ===")
test_results, fitted = evaluate_all(X_fit, y_fit, X_test, y_test)
print(test_results.round(3).to_string(index=False))

val_results.round(4).to_csv(DOCS_DIR / "results_validation.csv", index=False)
test_results.round(4).to_csv(DOCS_DIR / "results_test.csv", index=False)

best = fitted[best_name]

# ---------- 5. Charts for the documentation and slides ----------
ConfusionMatrixDisplay.from_predictions(
    y_test, best.predict(X_test), display_labels=["No Rain", "Rain"], cmap="Blues"
)
plt.title(f"{best_name}: 2024 test set")
plt.tight_layout()
plt.savefig(DOCS_DIR / "confusion_matrix.png", dpi=150)
plt.close()

if hasattr(best, "feature_importances_"):
    importance = best.feature_importances_
else:  # Logistic Regression pipeline: size of each coefficient
    importance = np.abs(best[-1].coef_[0])
pd.Series(importance, index=FEATURES).sort_values().plot(
    kind="barh", figsize=(7, 5), color="steelblue"
)
plt.title(f"{best_name}: feature importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(DOCS_DIR / "feature_importance.png", dpi=150)
plt.close()

# ---------- 6. Save the model and its details for the app ----------
joblib.dump(best, MODELS_DIR / "model.pkl")
best_row = test_results.set_index("model").loc[best_name]
info = {
    "model_name": best_name,
    "features": FEATURES,
    "rain_threshold_mm": RAIN_THRESHOLD_MM,
    "trained_on": "2010-2023",
    "tested_on": "2024",
    "test_metrics": {k: round(float(best_row[k]), 3)
                     for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]},
}
(MODELS_DIR / "model_info.json").write_text(json.dumps(info, indent=2))
print(f"\nSaved {MODELS_DIR / 'model.pkl'} and model_info.json")
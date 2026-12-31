"""Train the churn model and save it as churn_model.joblib.

Run it once before you start the app:  python train.py
"""

from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_URL = "https://raw.githubusercontent.com/404rush/ml-0-to-100/main/data/telco_churn.csv"
MODEL_FILE = Path(__file__).parent / "churn_model.joblib"

NUMBERS = ["tenure", "MonthlyCharges"]
CHOICES = [
    "Contract",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "PaymentMethod",
    "PaperlessBilling",
]


def train(data):
    X = data[NUMBERS + CHOICES]
    y = (data["Churn"] == "Yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    prepare = ColumnTransformer([
        ("numbers", StandardScaler(), NUMBERS),
        ("choices", OneHotEncoder(handle_unknown="error"), CHOICES),
    ])
    model = make_pipeline(prepare, LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)

    return {
        "model": model,
        "numbers": {name: [float(X_train[name].min()), float(X_train[name].max())] for name in NUMBERS},
        "choices": {name: sorted(X_train[name].unique()) for name in CHOICES},
        "threshold": 10 / 60,
        "test_roc_auc": float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])),
        "trained_on": date.today().isoformat(),
        "sklearn_version": sklearn.__version__,
    }


if __name__ == "__main__":
    package = train(pd.read_csv(DATA_URL))
    joblib.dump(package, MODEL_FILE)
    print(f"Saved {MODEL_FILE.name}, test ROC-AUC {package['test_roc_auc']:.3f}")

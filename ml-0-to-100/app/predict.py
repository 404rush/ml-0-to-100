"""Load the saved model, check the input and make a prediction."""

import math
from pathlib import Path

import joblib
import pandas as pd

MODEL_FILE = Path(__file__).parent / "churn_model.joblib"
NO_INTERNET = "No internet service"


def load_package(path=MODEL_FILE):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run train.py first.")
    return joblib.load(path)


def check_input(customer, package):
    """Return two lists: errors that stop the prediction, and warnings."""
    errors = []
    warnings = []

    for name, (lowest, highest) in package["numbers"].items():
        value = customer.get(name)
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not is_number or not math.isfinite(value):
            errors.append(f"{name} must be a number.")
        elif value < 0:
            errors.append(f"{name} cannot be negative.")
        elif value < lowest or value > highest:
            warnings.append(
                f"{name} = {value:g} is outside the training data "
                f"({lowest:g} to {highest:g}). The result is a guess."
            )

    for name, allowed in package["choices"].items():
        if customer.get(name) not in allowed:
            errors.append(f"{name} must be one of: {', '.join(allowed)}.")

    has_internet = customer.get("InternetService") != "No"
    for name in ["OnlineSecurity", "TechSupport"]:
        if customer.get(name) in package["choices"][name]:
            if has_internet == (customer[name] == NO_INTERNET):
                errors.append(f"{name} does not fit InternetService.")

    return errors, warnings


def predict(customer, package):
    errors, warnings = check_input(customer, package)
    if errors:
        raise ValueError(" ".join(errors))

    columns = list(package["numbers"]) + list(package["choices"])
    row = pd.DataFrame([customer])[columns]
    probability = float(package["model"].predict_proba(row)[0, 1])
    return {
        "probability": probability,
        "send_voucher": probability >= package["threshold"],
        "warnings": warnings,
    }

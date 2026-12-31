"""Checks for predict.py. Run them with:  python -m pytest"""

import pytest

from predict import check_input, load_package, predict

PACKAGE = load_package()

GOOD_CUSTOMER = {
    "tenure": 2,
    "MonthlyCharges": 80.0,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "TechSupport": "No",
    "PaymentMethod": "Electronic check",
    "PaperlessBilling": "Yes",
}


def test_probability_is_between_0_and_1():
    result = predict(GOOD_CUSTOMER, PACKAGE)
    assert 0 <= result["probability"] <= 1


def test_long_contract_lowers_the_risk():
    loyal = GOOD_CUSTOMER | {"tenure": 60, "Contract": "Two year"}
    assert predict(loyal, PACKAGE)["probability"] < predict(GOOD_CUSTOMER, PACKAGE)["probability"]


def test_bad_input_is_refused():
    wrong_values = [
        {"tenure": -1},
        {"tenure": "five"},
        {"MonthlyCharges": float("nan")},
        {"Contract": "Weekly"},
        {"InternetService": "No"},
    ]
    for change in wrong_values:
        with pytest.raises(ValueError):
            predict(GOOD_CUSTOMER | change, PACKAGE)


def test_missing_field_is_refused():
    incomplete = GOOD_CUSTOMER.copy()
    del incomplete["tenure"]
    errors, warnings = check_input(incomplete, PACKAGE)
    assert errors == ["tenure must be a number."]


def test_unusual_value_gives_a_warning():
    result = predict(GOOD_CUSTOMER | {"tenure": 200}, PACKAGE)
    assert len(result["warnings"]) == 1

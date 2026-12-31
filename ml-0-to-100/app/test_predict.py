"""Checks for predict.py. Run them with:  pytest"""

import pytest

from predict import check_input, load_package, predict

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


@pytest.fixture(scope="module")
def package():
    return load_package()


def test_probability_is_between_0_and_1(package):
    result = predict(GOOD_CUSTOMER, package)
    assert 0 <= result["probability"] <= 1


def test_long_contract_lowers_the_risk(package):
    loyal = GOOD_CUSTOMER | {"tenure": 60, "Contract": "Two year"}
    assert predict(loyal, package)["probability"] < predict(GOOD_CUSTOMER, package)["probability"]


@pytest.mark.parametrize("change", [
    {"tenure": -1},
    {"tenure": "five"},
    {"MonthlyCharges": float("nan")},
    {"Contract": "Weekly"},
    {"InternetService": "No"},
])
def test_bad_input_is_refused(package, change):
    with pytest.raises(ValueError):
        predict(GOOD_CUSTOMER | change, package)


def test_missing_field_is_refused(package):
    incomplete = {key: value for key, value in GOOD_CUSTOMER.items() if key != "tenure"}
    errors, _ = check_input(incomplete, package)
    assert errors == ["tenure must be a number."]


def test_unusual_value_gives_a_warning(package):
    result = predict(GOOD_CUSTOMER | {"tenure": 200}, package)
    assert len(result["warnings"]) == 1

---
title: "Project 9: A churn app"
description: Turn the churn model into a small web app with input checks and tests.
---

# Project 9: From notebook to app

[Open in Colab](https://colab.research.google.com/github/404rush/ml-0-to-100/blob/main/notebooks/09-churn-app.ipynb) · [Starter notebook](https://github.com/404rush/ml-0-to-100/blob/main/notebooks/09-churn-app.ipynb) · [Solution notebook](https://github.com/404rush/ml-0-to-100/blob/main/solutions/09-churn-app.ipynb) · [Solution as .py](https://github.com/404rush/ml-0-to-100/blob/main/solutions/09-churn-app.py) · [Finished app](https://github.com/404rush/ml-0-to-100/tree/main/app)

| | |
|---|---|
| You build | A web page where someone enters a customer and sees the chance that they leave |
| You learn | Saving a whole pipeline, checking input, splitting code into files, Streamlit, tests |
| Data | IBM Telco Customer Churn, as in Project 2 |
| Time | 5 to 7 days, about an hour a day |
| Before this | [Project 2](02-customer-churn.md) |

In this project the model leaves the notebook and becomes a page that another person can use without knowing Python.

Days 1 to 3 work in Colab. From Day 4 on you write normal Python files and start a program, so you need [Python on your computer](../start/setup-local.md). If you only have Colab, read Days 4 to 6 and use the finished app in the repo as a reference.

---

## Day 1: A smaller model

The model from Project 2 uses 19 columns. Nobody fills in a form with 19 fields. So first find out how few will do.

The eight columns below are a sensible first choice and not the only one. Most of them stood out in Project 2, and online security behaves much like tech support. `TotalCharges` is left out because it is roughly tenure times monthly charges.

```python
import pandas as pd

DATA = "https://raw.githubusercontent.com/404rush/ml-0-to-100/main/data/"

customers = pd.read_csv(DATA + "telco_churn.csv")

numbers = ["tenure", "MonthlyCharges"]
choices = ["Contract", "InternetService", "OnlineSecurity",
           "TechSupport", "PaymentMethod", "PaperlessBilling"]

print(customers[numbers + choices].head(3).T)
```

```text title="Output"
                                 0             1               2
tenure                           1            34               2
MonthlyCharges               29.85         56.95           53.85
Contract            Month-to-month      One year  Month-to-month
InternetService                DSL           DSL             DSL
OnlineSecurity                  No           Yes             Yes
TechSupport                     No            No              No
PaymentMethod     Electronic check  Mailed check    Mailed check
PaperlessBilling               Yes            No             Yes
```

### Task 1.1: Is it good enough?

Compare the ROC-AUC of logistic regression with all columns and with these eight. Use 5-fold cross-validation on a training part.

Later steps use `X_train`, `X_test`, `y_train`, `y_test` (split as in Project 2) and the function `make_model(number_columns, choice_columns)`.

<details markdown="1">
<summary>Hint</summary>

Write a function that takes the two lists of columns and returns a pipeline. Put `TotalCharges` through `pd.to_numeric(..., errors="coerce").fillna(0)` first, as in Project 2.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

customers["TotalCharges"] = pd.to_numeric(customers["TotalCharges"], errors="coerce").fillna(0)
X = customers.drop(columns=["customerID", "Churn"])
y = (customers["Churn"] == "Yes").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


def make_model(number_columns, choice_columns):
    prepare = ColumnTransformer([
        ("numbers", StandardScaler(), number_columns),
        ("choices", OneHotEncoder(handle_unknown="error"), choice_columns),
    ])
    return make_pipeline(prepare, LogisticRegression(max_iter=1000))


all_numbers = ["tenure", "MonthlyCharges", "TotalCharges"]
all_choices = [column for column in X.columns if column not in all_numbers]

for name, model in [("19 columns", make_model(all_numbers, all_choices)),
                    (" 8 columns", make_model(numbers, choices))]:
    score = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc").mean()
    print(f"{name}: ROC-AUC {score:.3f}")
```

```text title="Output"
19 columns: ROC-AUC 0.846
 8 columns: ROC-AUC 0.841
```

Eleven fewer fields cost less than 0.01. The small model also leaves out gender and age group, which you do not want in such a tool anyway.

`ColumnTransformer` drops every column that you do not list, so you can pass the whole table.

</details>

---

## Day 2: Save more than the model

If you save only the model, you will soon have a file and no idea what it expects. Put everything the app needs into one dictionary.

### Task 2.1: Build and save the package

Train the small model on `X_train`. Save a dictionary with:

- `model`: the trained pipeline
- `numbers`: the lowest and highest training value of each number column
- `choices`: the allowed values of each category column
- `threshold`: 10 / 60, the voucher threshold from Project 2
- `test_roc_auc`, and the scikit-learn version

Later steps use the dictionary under the name `package`.

<details markdown="1">
<summary>Solution</summary>

```python
import joblib
import sklearn
from sklearn.metrics import roc_auc_score

model = make_model(numbers, choices)
model.fit(X_train, y_train)

package = {
    "model": model,
    "numbers": {name: [float(X_train[name].min()), float(X_train[name].max())] for name in numbers},
    "choices": {name: sorted(X_train[name].unique()) for name in choices},
    "threshold": 10 / 60,
    "test_roc_auc": float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])),
    "sklearn_version": sklearn.__version__,
}

joblib.dump(package, "churn_model.joblib")
print("Numbers:", package["numbers"])
print("Contracts:", package["choices"]["Contract"])
print("Test ROC-AUC:", round(package["test_roc_auc"], 3))
```

```text title="Output"
Numbers: {'tenure': [0.0, 72.0], 'MonthlyCharges': [18.4, 118.75]}
Contracts: ['Month-to-month', 'One year', 'Two year']
Test ROC-AUC: 0.835
```

Saving the whole pipeline is what matters most. It includes the scaler with its learned mean and the encoder with its categories. If the app scaled the numbers in its own way, the predictions would be wrong and no error would appear.

The version is there because a file saved with one version of scikit-learn may not load correctly with another. Use the same version for training and for the app.

</details>

> A joblib file can run hidden code when you open it. Load only files that you or someone you trust created.

---

## Day 3: Never trust the input

People type wrong things. They leave fields empty, mix up units and enter 200 months. A model does not complain about nonsense. It returns a number with the same confidence as always.

There are three levels:

| Case | Example | Reaction |
|---|---|---|
| Impossible | tenure of -3, contract "Weekly" | Refuse with a clear message |
| Contradiction | No internet, but online security "Yes" | Refuse |
| Unusual | tenure of 200, the data ends at 72 | Predict and warn |

You will test your functions with this customer:

```python
customer = {
    "tenure": 2, "MonthlyCharges": 80.0, "Contract": "Month-to-month",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "TechSupport": "No",
    "PaymentMethod": "Electronic check", "PaperlessBilling": "Yes",
}
```

### Task 3.1: Write the check

Write `check_input(customer, package)`. `customer` is a dictionary with the eight fields. Return two lists, `errors` and `warnings`.

<details markdown="1">
<summary>Hint</summary>

`customer.get(name)` returns `None` if a field is missing, where `customer[name]` would stop with a `KeyError`. `isinstance(value, (int, float))` checks for a number. `math.isfinite` is false for `NaN` and infinity.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
import math

NO_INTERNET = "No internet service"


def check_input(customer, package):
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
            warnings.append(f"{name} = {value:g} is outside the training data ({lowest:g} to {highest:g}).")

    for name, allowed in package["choices"].items():
        if customer.get(name) not in allowed:
            errors.append(f"{name} must be one of: {', '.join(allowed)}.")

    has_internet = customer.get("InternetService") != "No"
    for name in ["OnlineSecurity", "TechSupport"]:
        if customer.get(name) in package["choices"][name]:
            if has_internet == (customer[name] == NO_INTERNET):
                errors.append(f"{name} does not fit InternetService.")

    return errors, warnings


print(check_input(customer, package))
print(check_input(customer | {"tenure": 200}, package))
print(check_input(customer | {"Contract": "Weekly", "InternetService": "No"}, package))
```

```text title="Output"
([], [])
([], ['tenure = 200 is outside the training data (0 to 72).'])
(['Contract must be one of: Month-to-month, One year, Two year.', 'OnlineSecurity does not fit InternetService.', 'TechSupport does not fit InternetService.'], [])
```

`customer | {...}` makes a copy of the dictionary with some values replaced. `isinstance(True, int)` is true in Python, so booleans are ruled out separately.

</details>

### Task 3.2: Predict

Write `predict(customer, package)`. It should stop with a `ValueError` if there are errors. Otherwise it returns a dictionary with `probability`, `send_voucher` and `warnings`.

<details markdown="1">
<summary>Solution</summary>

```python
def predict(customer, package):
    errors, warnings = check_input(customer, package)
    if errors:
        raise ValueError(" ".join(errors))

    row = pd.DataFrame([customer])[numbers + choices]
    probability = float(package["model"].predict_proba(row)[0, 1])
    return {
        "probability": round(probability, 3),
        "send_voucher": probability >= package["threshold"],
        "warnings": warnings,
    }


print(predict(customer, package))
print(predict(customer | {"tenure": 60, "Contract": "Two year"}, package))
```

```text title="Output"
{'probability': 0.758, 'send_voucher': True, 'warnings': []}
{'probability': 0.124, 'send_voucher': False, 'warnings': []}
```

`raise` stops the function and reports a problem. The code that called it can catch the error and show the message, which the app will do on Day 5.

</details>

---

## Day 4: From cells to files

Now leave the notebook. Open a terminal in the `ml-0-to-100` folder and activate the environment as in [the setup](../start/setup-local.md#3-make-a-virtual-environment), so that `(.venv)` stands at the start of the line. Then install two more libraries and make a folder for the app:

```bash
python -m pip install streamlit pytest
mkdir churn-app
cd churn-app
```

The environment stays active when you change the folder. Open `churn-app` in your editor. If the editor asks for a Python interpreter, choose the one in `.venv`, one folder up.

The app gets three files, each with one job:

| File | Job | Runs |
|---|---|---|
| `train.py` | Trains the model and saves it | Now and then, by you |
| `predict.py` | Loads, checks, predicts | Used by the app and the tests |
| `app.py` | Shows the page | All the time |

With this split, you can change how the page looks without any risk for the model, and you can train again without touching the page.

### Task 4.1: train.py and predict.py

Move your code into the two files. Then run `python train.py`. A file `churn_model.joblib` should appear.

<details markdown="1">
<summary>Solution: train.py</summary>

<!-- file: app/train.py -->
```python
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
```

`if __name__ == "__main__":` is true only when you run this file directly. If another file imports it, that part is skipped.

`Path(__file__).parent` is the folder of the file itself, so the model is found no matter where you start the program from.

</details>

<details markdown="1">
<summary>Solution: predict.py</summary>

<!-- file: app/predict.py -->
```python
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
```

</details>

---

## Day 5: The page

Streamlit turns a Python script into a web page. Each `st.` line adds an element. When someone changes a field, Streamlit runs the script again from the top.

### Task 5.1: app.py

Build a page with one input per field, a button, the probability and the recommendation. Show warnings and errors. Start it with:

```bash
streamlit run app.py
```

Your browser opens `http://localhost:8501`. This address works only on your computer. Stop the app with `Ctrl+C` in the terminal.

<details markdown="1">
<summary>Hint</summary>

`st.number_input`, `st.selectbox` and `st.radio` return the chosen value. `if st.button("Check"):` runs its lines after a click. Put `@st.cache_resource` above the function that loads the model, so that it loads only once.

</details>

<details markdown="1">
<summary>Solution</summary>

<!-- file: app/app.py -->
```python
"""A small web page for the churn model.

Start it with:  streamlit run app.py
"""

import streamlit as st

from predict import NO_INTERNET, load_package, predict

st.set_page_config(page_title="Churn check")


@st.cache_resource
def get_package():
    return load_package()


st.title("Will this customer leave?")
st.write("Practice app from ML 0 to 100. The phone company and its customers are invented.")

try:
    package = get_package()
except FileNotFoundError as problem:
    st.error(str(problem))
    st.stop()

choices = package["choices"]

tenure = st.number_input("Months with the company", min_value=0, max_value=600, value=5)
charges = st.number_input("Monthly charges ($)", min_value=0.0, max_value=1000.0, value=70.0, step=1.0)
contract = st.selectbox("Contract", choices["Contract"])
internet = st.selectbox("Internet service", choices["InternetService"])

if internet == "No":
    security = NO_INTERNET
    support = NO_INTERNET
else:
    security = st.radio("Online security", ["No", "Yes"], horizontal=True)
    support = st.radio("Tech support", ["No", "Yes"], horizontal=True)

payment = st.selectbox("Payment method", choices["PaymentMethod"])
paperless = st.radio("Paperless billing", ["No", "Yes"], horizontal=True)

if st.button("Check this customer", type="primary"):
    customer = {
        "tenure": tenure,
        "MonthlyCharges": charges,
        "Contract": contract,
        "InternetService": internet,
        "OnlineSecurity": security,
        "TechSupport": support,
        "PaymentMethod": payment,
        "PaperlessBilling": paperless,
    }
    try:
        result = predict(customer, package)
    except ValueError as problem:
        st.error(str(problem))
        st.stop()

    st.metric("Chance of leaving", f"{result['probability']:.0%}")
    if result["send_voucher"]:
        st.write("Above the limit. Send a voucher.")
    else:
        st.write("Below the limit. No voucher needed.")
    for warning in result["warnings"]:
        st.warning(warning)

with st.expander("About the model"):
    st.write(
        f"Logistic regression, trained on {package['trained_on']}. "
        f"ROC-AUC on test customers: {package['test_roc_auc']:.2f}. "
        f"A voucher is suggested from {package['threshold']:.0%}."
    )
    st.write("It learned from one sample of a made-up company. Do not use it for real customers.")
```

The lists in the drop-down menus come from the saved package. If you train again with a new contract type, it appears in the app by itself.

The page asks about security and support only if there is internet. The best way to deal with a contradiction is to make it impossible to enter. The check in `predict.py` stays anyway, because one day something other than this page may call it.

</details>

![The finished app with its form and a result](../assets/figures/p09-app.png)

---

## Day 6: Tests

A test is a small function that runs your code and checks the result. After each change you run all tests and know in seconds whether something broke.

`pytest` finds every function that starts with `test_` in files that start with `test_`. `assert` fails when the condition is not true.

### Task 6.1: Write tests

Write `test_predict.py` with tests for these statements:

1. The probability is between 0 and 1.
2. A long stay with a two-year contract gives a lower risk than a new customer with a monthly contract.
3. Wrong input is refused.
4. An unusual value gives a warning.

Run them with `pytest`.

<details markdown="1">
<summary>Solution</summary>

<!-- file: app/test_predict.py -->
```python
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
```

- `GOOD_CUSTOMER | {...}` makes a copy with one value changed.
- `with pytest.raises(ValueError):` passes only if the code inside stops with that error.

The second test does not check an exact number. It checks what must hold for any sensible churn model, so it survives a new training.

</details>

---

## Optional: put it online

Streamlit Community Cloud can run an app from a public GitHub repo.

Before you do it:

- **Cost.** At the time of writing there is a free offer for public apps. Read the current terms, they can change.
- **Limits.** Free apps have little memory and go to sleep when nobody uses them.
- **Privacy.** Anybody with the link can open the page. Do not put real customer data in the repo or in the form.

The steps are:

1. Copy the folder `churn-app` out of `ml-0-to-100` and make a new GitHub repo from it. Inside the old folder, Git ignores model files. The new repo needs the three files, `churn_model.joblib` and a `requirements.txt`. List the exact versions you trained with. `pip freeze` prints them.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
3. Choose the repo and `app.py`, and deploy.

The model file belongs in the repo here because it is small. The [Streamlit docs](https://docs.streamlit.io/deploy/streamlit-community-cloud) have the details.

If you want an API for other programs instead of a page, follow [Ship the Churn Model](https://pocket-ml.vercel.app/#/ship) in Pocket ML. It uses FastAPI and Docker.

---

## Common mistakes

| Mistake | What goes wrong |
|---|---|
| Saving only the classifier, without the preparation | The app has to rebuild it and gets it slightly wrong |
| Training when the app starts | Slow start, and a different model each time the data changes |
| Different library versions for training and app | Loading fails, or gives different results without a warning |
| Checking the input only on the page | Every other way to call the model stays open |
| Showing "82.4731%" | It looks far more exact than the model is |

## Check yourself

<details markdown="1">
<summary>Why save the allowed values together with the model?</summary>

The app and the model then always agree. If they were typed into the app by hand, they would drift apart after the next training.

</details>

<details markdown="1">
<summary>The model gives an answer for a customer with 200 months. Why warn?</summary>

It has never seen anything above 72 months. The formula still returns a number, but no data backs it up.

</details>

<details markdown="1">
<summary>Why are there three files and not one?</summary>

Training, predicting and showing change for different reasons and at different times. Separate files can be changed and tested separately.

</details>

## Limits of this app

- No login and no history. A real tool needs both, and rules about who may see what.
- The model never learns from what happens later. Somebody has to compare its predictions with the customers who really left, and train it again when it gets worse. See [monitoring drift](https://pocket-ml.vercel.app/#/mlops/monitor-drift).
- The page shows a probability without a reason. Before an employee acts on it, they should know what the model looked at.

## Checklist

- [ ] I showed that eight fields are nearly as good as nineteen
- [ ] I saved the pipeline with everything the app needs to know
- [ ] My check refuses impossible input and warns about unusual input
- [ ] Training, prediction and page are in separate files
- [ ] The app runs on my computer
- [ ] My tests pass
- [ ] I know what can go wrong before putting it online

## Try more

- Add a line that shows how the risk changes if the customer takes a one-year contract. Call `predict` twice.
- Build the same kind of app for the spam filter from Project 3. One text field is enough.

## Data and sources

Data as in [Project 2](02-customer-churn.md#data-and-sources). Tools: [Streamlit](https://docs.streamlit.io/), [pytest](https://docs.pytest.org/), [joblib](https://joblib.readthedocs.io/en/stable/persistence.html).

Pocket ML sheets for this project: [Deploying Models & MLOps](https://pocket-ml.vercel.app/#/mlops), [from notebook to script](https://pocket-ml.vercel.app/#/tools/from-notebook-to-script).

Next: [Project 10, on your own](10-capstone.md)

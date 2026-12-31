---
title: "Project 6: Credit risk"
description: Estimate the risk of a missed payment, check whether the probabilities can be trusted, and test the model for unfair treatment.
---

# Project 6: Credit risk

[Open in Colab](https://colab.research.google.com/github/404rush/ml-0-to-100/blob/main/notebooks/06-credit-risk.ipynb) · [Starter notebook](https://github.com/404rush/ml-0-to-100/blob/main/notebooks/06-credit-risk.ipynb) · [Solution notebook](https://github.com/404rush/ml-0-to-100/blob/main/solutions/06-credit-risk.ipynb) · [Solution as .py](https://github.com/404rush/ml-0-to-100/blob/main/solutions/06-credit-risk.py)

| | |
|---|---|
| You build | A model that estimates the chance that a customer misses next month's credit card payment |
| You learn | Precision-recall trade-offs, calibration, cost-based decisions, explaining a model, checking fairness |
| Data | Default of Credit Card Clients, 30,000 customers of a bank in Taiwan in 2005 |
| Time | 8 to 10 days, about an hour a day |
| Before this | [Project 2](02-customer-churn.md), [Project 3](03-spam-messages.md) (for average precision) and [Project 5](05-bike-rentals.md) (for gradient boosting) |

> **For learning only.** This model must not be used to decide about anyone's credit. The data is from one bank in 2005, during a credit card crisis. In most countries, lending decisions fall under strict laws on discrimination, explanation and privacy. A model like this one meets none of them.

In Project 2 a wrong prediction cost a voucher. Here a wrong prediction could refuse a person a loan. The code will look familiar. The new part is asking whether you can trust the probabilities, what each error costs, and who carries the errors.

---

## Day 1: Know the data

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA = "https://raw.githubusercontent.com/404rush/ml-0-to-100/main/data/"

credit = pd.read_csv(DATA + "credit_default.csv")
credit = credit.rename(columns={"default payment next month": "default", "PAY_0": "PAY_1"})

print(credit.shape)
print(credit.iloc[:2].T)
```

```text title="Output"
(30000, 25)
               0       1
ID             1       2
LIMIT_BAL  20000  120000
SEX            2       2
EDUCATION      2       2
MARRIAGE       1       2
AGE           24      26
PAY_1          2      -1
PAY_2          2       2
PAY_3         -1       0
PAY_4         -1       0
PAY_5         -2       0
PAY_6         -2       2
BILL_AMT1   3913    2682
BILL_AMT2   3102    1725
BILL_AMT3    689    2682
BILL_AMT4      0    3272
BILL_AMT5      0    3455
BILL_AMT6      0    3261
PAY_AMT1       0       0
PAY_AMT2     689    1000
PAY_AMT3       0    1000
PAY_AMT4       0    1000
PAY_AMT5       0       0
PAY_AMT6       0    2000
default        1       1
```

| Columns | Meaning |
|---|---|
| `LIMIT_BAL` | Credit limit in New Taiwan dollars |
| `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | About the person. `SEX` is 1 for male and 2 for female |
| `PAY_1` to `PAY_6` | Payment status from September back to April 2005. 1 means one month late, 2 means two months late, and so on. -1 means paid in full |
| `BILL_AMT1` to `BILL_AMT6` | Bill for the same months |
| `PAY_AMT1` to `PAY_AMT6` | Amount paid in the same months |
| `default` | Target: 1 if the customer missed the payment in October 2005 |

The original file calls the first status column `PAY_0` and then goes on with `PAY_2`. The code renames it to `PAY_1` to match the other columns.

### Task 1.1: Compare the data with its description

The description lists these codes: `EDUCATION` 1 to 4, `MARRIAGE` 1 to 3, and `PAY` values of -1 and 1 to 9. Check whether the data keeps to that. Look for duplicates too, without counting `ID`.

<details markdown="1">
<summary>Solution</summary>

```python
for column in ["EDUCATION", "MARRIAGE", "PAY_1"]:
    print(column, credit[column].value_counts().sort_index().to_dict())

print("Duplicates without ID:", credit.drop(columns="ID").duplicated().sum())
print("Default rate:", round(credit["default"].mean(), 3))
```

```text title="Output"
EDUCATION {0: 14, 1: 10585, 2: 14030, 3: 4917, 4: 123, 5: 280, 6: 51}
MARRIAGE {0: 54, 1: 13659, 2: 15964, 3: 323}
PAY_1 {-2: 2759, -1: 5686, 0: 14737, 1: 3688, 2: 2667, 3: 322, 4: 76, 5: 26, 6: 11, 7: 9, 8: 19}
Duplicates without ID: 35
Default rate: 0.221
```

The data does not match its description. `EDUCATION` has the codes 0, 5 and 6, `MARRIAGE` has 0, and `PAY_1` has -2 and 0, which is the most common value of all. People who work with this dataset usually read -2 as "no spending this month" and 0 as "paid the minimum", but the official page does not say so.

This happens in real projects all the time. Write it down, ask the owner of the data if you can, and do not make up a meaning.

</details>

```python
credit = credit.drop(columns="ID", errors="ignore").drop_duplicates().reset_index(drop=True)
print("Rows left:", len(credit))
```

```text title="Output"
Rows left: 29965
```

`errors="ignore"` keeps pandas quiet if the column is already gone, so you can run the cell again.

### Task 1.2: Privacy

There are no names in this file. Is it anonymous?

<details markdown="1">
<summary>Answer</summary>

Not fully. Age, sex, education, marital status, credit limit and twelve exact amounts together probably describe only one person. Somebody who knows a few of your bills could find your row and read the rest. This is called re-identification. Removing names is a first step and nothing more. Collect only what you need, and limit who can open it.

</details>

---

## Day 2: Which columns may you use?

Using sex, marital status or age to decide about credit is forbidden or restricted in many places. Leave them out of the model from the start, and keep them aside for the fairness check on Day 7. Education is not on every such list, but it is closely tied to family background, and this file has codes for it that nobody explains. So it stays out too.

```python
from sklearn.model_selection import train_test_split

personal_columns = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]

y = credit["default"]
X = credit.drop(columns=["default"] + personal_columns)
personal = credit[personal_columns]

X_train, X_test, y_train, y_test, personal_train, personal_test = train_test_split(
    X, y, personal, test_size=0.2, random_state=42, stratify=y
)

print(X_train.shape, X_test.shape)
```

```text title="Output"
(23972, 19) (5993, 19)
```

`train_test_split` can split several tables at once and keeps their rows together.

### Task 2.1: The strongest signal

Compute the default rate for each value of `PAY_1` in the training data, with the number of customers.

<details markdown="1">
<summary>Solution</summary>

```python
rates = y_train.groupby(X_train["PAY_1"]).agg(["mean", "count"]).round(3)
print(rates)
```

```text title="Output"
        mean  count
PAY_1
-2     0.132   2167
-1     0.170   4528
 0     0.126  11820
 1     0.342   2949
 2     0.693   2143
 3     0.772    250
 4     0.694     62
 5     0.450     20
 6     0.500     10
 7     0.750      8
 8     0.467     15
```

Of the customers who were two months late in September, about 70% missed the next payment. Of those not late at all, about 13 to 17% did.

</details>

### Task 2.2: Is this leakage?

`PAY_1` is about September and the target is about October. Is it fair to use it? What if the file also had a column "number of reminder letters sent in October"?

<details markdown="1">
<summary>Answer</summary>

`PAY_1` is fine if you predict at the end of September, because the bank knows it by then. Reminder letters in October would be leakage. They are sent because someone missed the payment, so the column already contains the answer.

Financial data is full of such columns, like "sent to collections" or "account closed". For each column, write down when it is known.

</details>

---

## Day 3: Features and models

### Task 3.1: Add features

Write `add_features(table)` that returns a copy with four new columns:

- `limit_used`: `BILL_AMT1` divided by `LIMIT_BAL`
- `paid_share`: `PAY_AMT1` divided by `BILL_AMT2`. The payment in September settles the bill from August. Use 1 where the bill is 0 or negative, and cap the value at 1
- `months_late`: how many of the six `PAY` columns are 1 or more
- `worst_delay`: the highest of the six `PAY` columns

Then replace both tables: `X_train = add_features(X_train)` and the same for `X_test`.

<details markdown="1">
<summary>Hint</summary>

`(table[pay_columns] >= 1).sum(axis=1)` counts along each row. `np.where(condition, a, b)` takes `a` where the condition is true and `b` elsewhere. `.clip(upper=1)` caps values.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
pay_columns = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]


def add_features(table):
    table = table.copy()
    table["limit_used"] = table["BILL_AMT1"] / table["LIMIT_BAL"]

    has_bill = table["BILL_AMT2"] > 0
    safe_bill = table["BILL_AMT2"].where(has_bill, 1)
    table["paid_share"] = np.where(has_bill, table["PAY_AMT1"] / safe_bill, 1)
    table["paid_share"] = table["paid_share"].clip(upper=1)

    table["months_late"] = (table[pay_columns] >= 1).sum(axis=1)
    table["worst_delay"] = table[pay_columns].max(axis=1)
    return table


X_train = add_features(X_train)
X_test = add_features(X_test)
print(X_train[["limit_used", "paid_share", "months_late", "worst_delay"]].describe().round(2))
```

```text title="Output"
       limit_used  paid_share  months_late  worst_delay
count    23972.00    23972.00     23972.00     23972.00
mean         0.43        0.40         0.83         0.44
std          0.41        0.44         1.55         1.34
min         -0.62        0.00         0.00        -2.00
25%          0.02        0.04         0.00         0.00
50%          0.32        0.10         0.00         0.00
75%          0.83        1.00         1.00         2.00
max          6.46        1.00         6.00         8.00
```

`safe_bill` puts 1 in place of zero and negative bills, so the division never divides by zero. Those rows get the value 1 from `np.where` anyway. A bill can be negative when the bank owes the customer money.

</details>

### The right metric

About 22% of the customers default. As in Project 3, average precision shows how well the rare class is found, and the baseline is the default rate, 0.22. ROC-AUC is common in banking, so look at both. A third metric, the Brier score, is new and is explained tomorrow. Lower is better.

```python
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

models = {
    "Baseline": DummyClassifier(strategy="prior"),
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "Balanced forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=20, class_weight="balanced",
        random_state=42, n_jobs=-1),
    "Gradient boosting": HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=15, random_state=42),
}

rows = {}
for name, model in models.items():
    scores = cross_validate(
        model, X_train, y_train, cv=5,
        scoring=("average_precision", "roc_auc", "neg_brier_score"),
    )
    rows[name] = {
        "avg_precision": scores["test_average_precision"].mean(),
        "roc_auc": scores["test_roc_auc"].mean(),
        "brier": -scores["test_neg_brier_score"].mean(),
    }

print(pd.DataFrame(rows).T.round(3))
```

```text title="Output"
                     avg_precision  roc_auc  brier
Baseline                     0.221    0.500  0.172
Logistic regression          0.508    0.757  0.141
Balanced forest              0.559    0.786  0.174
Gradient boosting            0.563    0.787  0.133
```

`DummyClassifier(strategy="prior")` gives every customer the same probability, the default rate.

### Task 3.2: Read the table

Balanced forest and gradient boosting are nearly equal in average precision and ROC-AUC. But the forest has a much worse Brier score. What could that mean?

<details markdown="1">
<summary>Answer</summary>

Average precision and ROC-AUC only look at the order: who is riskier than whom. The Brier score looks at the probabilities themselves. So the forest sorts customers well, but its probabilities are off. The class weights cause this, as you saw at the end of Project 2.

</details>

---

## Day 4: Can you trust the probability?

A model is calibrated if its probabilities come true. Take all customers with a predicted risk of about 30%. If about 30% of them really default, the model is calibrated in that range.

The Brier score measures this together with the ranking. It is the average of (probability - outcome)², where the outcome is 0 or 1.

### Task 4.1: Draw the calibration curve

Get honest probabilities for the balanced forest and for gradient boosting with `cross_val_predict`. Draw both calibration curves in one chart.

Keep the probabilities in a dictionary `chances`, with the names of the models as keys. Later steps use it.

<details markdown="1">
<summary>Hint</summary>

`calibration_curve(y_train, probabilities, n_bins=10, strategy="quantile")` returns the true rate and the average prediction for ten groups of equal size.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.calibration import calibration_curve
from sklearn.model_selection import cross_val_predict

chances = {}
plt.figure(figsize=(6.5, 6))

for name in ["Balanced forest", "Gradient boosting"]:
    chances[name] = cross_val_predict(
        models[name], X_train, y_train, cv=5, method="predict_proba")[:, 1]
    true_rate, predicted = calibration_curve(
        y_train, chances[name], n_bins=10, strategy="quantile")
    plt.plot(predicted, true_rate, marker="o", label=name)

plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect")
plt.title("Calibration")
plt.xlabel("Predicted probability")
plt.ylabel("Share that really defaulted")
plt.legend()
plt.show()

for name, values in chances.items():
    print(f"{name}: average prediction {values.mean():.2f}, true rate {y_train.mean():.2f}")
```

![Calibration curves. Gradient boosting follows the diagonal, the balanced forest lies below it](../assets/figures/p06-calibration.png)

```text title="Output"
Balanced forest: average prediction 0.41, true rate 0.22
Gradient boosting: average prediction 0.22, true rate 0.22
```

Gradient boosting follows the diagonal. The balanced forest lies below it, so it promises more risk than there is. If you computed expected losses with its numbers, you would be far off.

</details>

<details markdown="1">
<summary>Optional: repair the forest</summary>

`CalibratedClassifierCV` learns a correction from the model's probabilities to the true rates, using cross-validation.

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss

repaired = CalibratedClassifierCV(models["Balanced forest"], method="isotonic", cv=5)
repaired_chances = cross_val_predict(
    repaired, X_train, y_train, cv=3, method="predict_proba")[:, 1]

print("Brier before:", round(brier_score_loss(y_train, chances["Balanced forest"]), 3))
print("Brier after: ", round(brier_score_loss(y_train, repaired_chances), 3))
```

```text title="Output"
Brier before: 0.174
Brier after:  0.134
```

The order of the customers stays nearly the same and the probabilities become usable. `isotonic` allows any curve that never goes down. It needs a few thousand rows. For less data use `method="sigmoid"`.

</details>

More in [calibration](https://pocket-ml.vercel.app/#/evaluation/calibration).

---

## Day 5: From probability to decision

With calibrated probabilities you can work out the best threshold from the costs, without trying.

Say the bank thinks about lowering the limit of risky customers:

- A customer who defaults and was not flagged costs 5,000 on average.
- A flagged customer who would have paid is annoyed and may leave. That costs 1,000 on average.

Flag a customer when the expected cost of doing nothing is higher:

$$
p \times 5000 > (1 - p) \times 1000 \quad\Rightarrow\quad p > \frac{1000}{1000 + 5000} \approx 0.167
$$

These costs are invented for practice. In a bank, finding them out is a project of its own.

### Task 5.1: Check the formula

Compute the total cost for thresholds from 0.02 to 0.90, using the probabilities of gradient boosting. Is the cheapest one near 0.167? What does the bank pay at 0.5, and with no model at all?

Put the cost into a function `total_cost(truth, flagged)`. Later steps use it.

<details markdown="1">
<summary>Solution</summary>

```python
risk = chances["Gradient boosting"]


def total_cost(truth, flagged):
    missed = ((truth == 1) & ~flagged).sum()
    false_alarms = ((truth == 0) & flagged).sum()
    return 5000 * missed + 1000 * false_alarms


thresholds = np.arange(0.02, 0.91, 0.01)
costs = [total_cost(y_train, risk >= threshold) for threshold in thresholds]
cheapest = thresholds[np.argmin(costs)]

nobody = np.zeros(len(y_train), dtype=bool)
print(f"Cheapest threshold: {cheapest:.2f}")
print(f"Cost there:         {min(costs):,}")
print(f"Cost at 0.17:       {total_cost(y_train, risk >= 0.17):,}")
print(f"Cost at 0.50:       {total_cost(y_train, risk >= 0.5):,}")
print(f"Flag nobody:        {total_cost(y_train, nobody):,}")
print(f"Flag everybody:     {total_cost(y_train, ~nobody):,}")

plt.figure(figsize=(8, 4.5))
plt.plot(thresholds, np.array(costs) / 1e6)
plt.axvline(1000 / 6000, linestyle="--", color="grey", label="From the formula")
plt.title("Cost by threshold")
plt.xlabel("Threshold")
plt.ylabel("Total cost (millions)")
plt.legend()
plt.show()
```

![Cost curve with a flat minimum close to the threshold from the formula](../assets/figures/p06-cost.png)

```text title="Output"
Cheapest threshold: 0.16
Cost there:         12,914,000
Cost at 0.17:       12,972,000
Cost at 0.50:       17,941,000
Flag nobody:        26,520,000
Flag everybody:     18,668,000
```

The curve is lowest close to the value from the formula, and it is flat there, so 0.17 costs nearly the same as the best one. The usual 0.5 would be an expensive choice.

</details>

Use 0.17 from here on. It comes from the costs and not from searching for a lucky number.

---

## Day 6: Test and explain

### Task 6.1: The final test

Train gradient boosting on all training rows. On the test set, print average precision, ROC-AUC, Brier score, precision and recall at 0.17, and the cost per customer with the model and with nobody flagged.

Later steps use `final_model` and `flagged`, which is `True` for each test customer at or above 0.17.

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.metrics import (
    average_precision_score, brier_score_loss, precision_score, recall_score, roc_auc_score
)

final_model = models["Gradient boosting"]
final_model.fit(X_train, y_train)

test_risk = final_model.predict_proba(X_test)[:, 1]
flagged = test_risk >= 0.17

print("Average precision:", round(average_precision_score(y_test, test_risk), 3))
print("ROC-AUC:          ", round(roc_auc_score(y_test, test_risk), 3))
print("Brier score:      ", round(brier_score_loss(y_test, test_risk), 3))
print("Precision at 0.17:", round(precision_score(y_test, flagged), 3))
print("Recall at 0.17:   ", round(recall_score(y_test, flagged), 3))
print("Share flagged:    ", round(flagged.mean(), 3))

nobody = np.zeros(len(y_test), dtype=bool)
print("Cost per customer, model: ", round(total_cost(y_test, flagged) / len(y_test)))
print("Cost per customer, nobody:", round(total_cost(y_test, nobody) / len(y_test)))
```

```text title="Output"
Average precision: 0.553
ROC-AUC:           0.776
Brier score:       0.136
Precision at 0.17: 0.378
Recall at 0.17:    0.725
Share flagged:     0.424
Cost per customer, model:  569
Cost per customer, nobody: 1106
```

Read the precision again. Most of the flagged customers would have paid. By the bank's calculation that is acceptable. For the people behind the false alarms it is not a small thing, and no cost formula shows that by itself.

</details>

### Task 6.2: Which features matter?

Compute the permutation importance on the test set with `scoring="average_precision"` and print the top eight.

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.inspection import permutation_importance

importance = permutation_importance(
    final_model, X_test, y_test, scoring="average_precision",
    n_repeats=5, random_state=42,
)
ranking = pd.Series(importance.importances_mean, index=X_test.columns)
print(ranking.sort_values(ascending=False).head(8).round(4))
```

```text title="Output"
PAY_1          0.0971
worst_delay    0.0494
months_late    0.0370
BILL_AMT1      0.0192
limit_used     0.0138
LIMIT_BAL      0.0031
PAY_AMT3       0.0029
PAY_6          0.0027
dtype: float64
```

The latest payment status leads by far. When two columns say almost the same thing, shuffling one of them hurts little because the model can use the other. So a low value does not mean that a column has no information.

</details>

### Task 6.3: In which direction?

Importance does not say whether a high value raises or lowers the risk. A partial dependence plot does. It sets one feature to a value for all customers, averages the predictions, and repeats this for many values. Draw it for `PAY_1` and `LIMIT_BAL`, using 2,000 random customers to save time.

<details markdown="1">
<summary>Hint</summary>

`PartialDependenceDisplay.from_estimator(model, X, [columns], method="brute")` does all of it. Convert the table with `.astype(float)`, since the method warns about whole-number columns.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.inspection import PartialDependenceDisplay

sample = X_train.sample(2000, random_state=42).astype(float)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
PartialDependenceDisplay.from_estimator(
    final_model, sample, ["PAY_1", "LIMIT_BAL"], method="brute", ax=axes
)
axes[0].set_ylabel("Average predicted risk")
fig.suptitle("How the predicted risk changes with one feature")
plt.show()
```

![Two charts. Risk jumps when the last payment was two months late, and falls with a higher limit](../assets/figures/p06-dependence.png)

`method="brute"` really predicts for each value, so the y axis shows probabilities. Without it, a faster shortcut is used for boosting, and its axis is not a probability.

The risk jumps when the last payment was two months late. A higher limit goes with a lower risk. Careful: that does not mean raising someone's limit makes them safer. The bank gave high limits to people it already trusted.

</details>

---

## Day 7: Who carries the errors?

The model never saw sex or age. It can still treat groups differently, because other columns are connected with them.

For each group, look at three numbers:

- the share that is flagged
- recall: of those who default, how many were flagged
- the false alarm rate: of those who would have paid, how many were flagged anyway

### Task 7.1: Compare the groups

Compute the three numbers for `SEX` and for age groups up to 29, 30 to 39, 40 to 49 and 50 or more.

<details markdown="1">
<summary>Solution</summary>

```python
check = pd.DataFrame({
    "truth": y_test,
    "flagged": flagged,
    "sex": personal_test["SEX"].map({1: "male", 2: "female"}),
    "age": pd.cut(personal_test["AGE"], [0, 29, 39, 49, 100],
                  labels=["up to 29", "30 to 39", "40 to 49", "50 or more"]),
})


def fairness_table(column):
    rows = {}
    for group, part in check.groupby(column, observed=True):
        rows[group] = {
            "customers": len(part),
            "default_rate": part["truth"].mean(),
            "flagged": part["flagged"].mean(),
            "recall": part.loc[part["truth"] == 1, "flagged"].mean(),
            "false_alarms": part.loc[part["truth"] == 0, "flagged"].mean(),
        }
    return pd.DataFrame(rows).T.round(3)


print(fairness_table("sex"))
print()
print(fairness_table("age"))
```

```text title="Output"
        customers  default_rate  flagged  recall  false_alarms
female     3661.0         0.207    0.412   0.733         0.328
male       2332.0         0.244    0.445   0.714         0.358

            customers  default_rate  flagged  recall  false_alarms
up to 29       1927.0         0.217    0.457   0.746         0.376
30 to 39       2208.0         0.208    0.399   0.702         0.319
40 to 49       1298.0         0.233    0.409   0.706         0.319
50 or more      560.0         0.259    0.450   0.772         0.337
```

Look at `false_alarms`. These are people who would have paid. The groups differ, although the model never saw sex or age. Women and men differ by a few points, and the youngest group has the highest rate of false alarms.

</details>

### Task 7.2: What now?

Some people say a fair model flags the same share in each group. Others say it should have the same false alarm rate. Can you have both?

<details markdown="1">
<summary>Answer</summary>

In general, no. If the groups have different default rates, equal shares and equal error rates pull in different directions, and a calibrated model cannot give equal error rates either, apart from special cases. So "fair" has to be defined first, and that is a decision for people who answer for it, with legal advice. It is not a setting in scikit-learn.

What you can always do is measure it, write it down and show it. You can also ask why the default rates differ in the first place. The data shows how a bank treated people in 2005 as much as how those people behaved.

</details>

---

## Day 8: Write a model card

A model card is one page that tells others what a model is for, how good it is and where it fails.

### Task 8.1: Write one

Use these headings: Purpose, Not for, Data, Results, Decision rule, Known problems. Use your own numbers. Keep it under 200 words.

<details markdown="1">
<summary>Solution</summary>

> **Purpose.** Practice model that estimates the chance of a missed credit card payment next month.
>
> **Not for.** Any decision about a real person. Not checked against any lending law.
>
> **Data.** 30,000 customers of one bank in Taiwan, April to September 2005, during a credit card crisis. Several codes in the file are not documented.
>
> **Results.** Tested once on 20% of the customers. Take average precision, ROC-AUC and Brier score from Task 6.1. The baseline for average precision is 0.22.
>
> **Decision rule.** Flag from 0.17, based on invented costs of 5,000 for a missed default and 1,000 for a false alarm.
>
> **Known problems.** More than half of the flagged customers would have paid. False alarms are more common among customers under 30. Trained on one short period, so it would have to be checked again before any use elsewhere.

</details>

---

## Common mistakes

| Mistake | What goes wrong |
|---|---|
| Dropping `SEX` and calling the model fair | Other columns carry the same information. You have to measure |
| Using probabilities from a model with class weights | They are too high. Calibrate or leave the weights out |
| Threshold 0.5 by habit | Ignores that a missed default costs more than a false alarm |
| Using columns that are filled in after the event | Leakage, very common in financial data |
| Making up meanings for unknown codes | Wrong conclusions that nobody can check |

## Check yourself

<details markdown="1">
<summary>A model has a high ROC-AUC and a bad Brier score. Is it useful?</summary>

For ranking, yes, for example to decide whom to call first. For calculations with the probability, only after calibration.

</details>

<details markdown="1">
<summary>What does "calibrated" mean in one sentence?</summary>

Among all cases with a predicted probability of 30%, about 30% really happen.

</details>

<details markdown="1">
<summary>A missed default now costs 2,000 instead of 5,000. What is the new threshold?</summary>

1000 / (1000 + 2000) = 0.33. When missing a default is cheaper, you flag fewer people.

</details>

<details markdown="1">
<summary>Why keep <code>SEX</code> and <code>AGE</code> if the model does not use them?</summary>

Without them you cannot check whether the model treats the groups differently.

</details>

## Limits of this model

- One bank, one country, six months in 2005. Nothing says it holds anywhere else or today.
- It only knows people who already had a card. Those who were refused are not in the data, so the model has never seen them.
- The costs are invented.
- The fairness check covers two attributes, one at a time. Young women, for example, could be worse off than either table shows.

## Checklist

- [ ] I compared the data with its description and found codes nobody explains
- [ ] I decided which columns may be used before training
- [ ] I asked for each column when its value is known
- [ ] I compared models by ranking and by the quality of their probabilities
- [ ] I drew a calibration curve and can read it
- [ ] I worked out a threshold from costs
- [ ] I explained the model with importance and partial dependence
- [ ] I compared error rates between groups
- [ ] I wrote a model card

## Try more

- Add the personal columns to the model. How much does average precision improve? Is that worth it?
- Check groups by sex and age together.
- Read about [SHAP](https://pocket-ml.vercel.app/#/evaluation/explaining-models) in Pocket ML, which explains single predictions.

## Data and sources

Default of Credit Card Clients. Yeh, I. (2009), UCI Machine Learning Repository, [doi.org/10.24432/C55S3H](https://doi.org/10.24432/C55S3H). Licence: CC BY 4.0. The copy in this repo was converted from Excel to CSV and is otherwise unchanged.

Pocket ML sheets for this project: [Model Evaluation](https://pocket-ml.vercel.app/#/evaluation), [class imbalance](https://pocket-ml.vercel.app/#/preprocessing/class-imbalance).

Next: [Project 7, movie recommendations](07-movie-recommendations.md)

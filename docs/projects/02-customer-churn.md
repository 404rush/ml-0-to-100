---
title: "Project 2: Customer churn"
description: Predict which customers will leave a phone company, and learn why accuracy alone can fool you.
---

# Project 2: Customer churn

[Open in Colab](https://colab.research.google.com/github/404rush/ml-0-to-100/blob/main/notebooks/02-customer-churn.ipynb) · [Starter notebook](https://github.com/404rush/ml-0-to-100/blob/main/notebooks/02-customer-churn.ipynb) · [Solution notebook](https://github.com/404rush/ml-0-to-100/blob/main/solutions/02-customer-churn.ipynb) · [Solution as .py](https://github.com/404rush/ml-0-to-100/blob/main/solutions/02-customer-churn.py)

| | |
|---|---|
| You build | A model that gives each customer a probability of leaving |
| You learn | Classification, encoding categories, confusion matrix, precision, recall, thresholds, class imbalance |
| Data | IBM Telco Customer Churn, 7,043 customers of a made-up phone company |
| Time | 7 to 9 days, about an hour a day |
| Before this | [Project 1](01-california-housing.md) |

"Churn" is the business word for customers leaving. Keeping a customer usually costs less than finding a new one, so a company wants to know who is about to go while there is still time to call them.

In Project 1 the answer was a number. Here the answer is yes or no, so this is binary classification. The workflow stays the same. The big change is how you measure success, and most of this project is about that.

---

## Day 1: Load and clean

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA = "https://raw.githubusercontent.com/404rush/ml-0-to-100/main/data/"

df = pd.read_csv(DATA + "telco_churn.csv")

print(df.shape)
print(df.head(3).T)
```

```text title="Output"
(7043, 21)
                                 0             1               2
customerID              7590-VHVEG    5575-GNVDE      3668-QPYBK
gender                      Female          Male            Male
SeniorCitizen                    0             0               0
Partner                        Yes            No              No
Dependents                      No            No              No
tenure                           1            34               2
PhoneService                    No           Yes             Yes
MultipleLines     No phone service            No              No
InternetService                DSL           DSL             DSL
OnlineSecurity                  No           Yes             Yes
OnlineBackup                   Yes            No             Yes
DeviceProtection                No           Yes              No
TechSupport                     No            No              No
StreamingTV                     No            No              No
StreamingMovies                 No            No              No
Contract            Month-to-month      One year  Month-to-month
PaperlessBilling               Yes            No             Yes
PaymentMethod     Electronic check  Mailed check    Mailed check
MonthlyCharges               29.85         56.95           53.85
TotalCharges                 29.85        1889.5          108.15
Churn                           No            No             Yes
```

With 21 columns the table is wide, so `.T` shows it on its side.

| Columns | Meaning |
|---|---|
| `customerID` | An identifier with no useful meaning |
| `gender`, `SeniorCitizen`, `Partner`, `Dependents` | About the person. `SeniorCitizen` is 1 or 0 |
| `tenure` | Months with the company |
| `PhoneService` to `StreamingMovies` | Services the customer has |
| `Contract`, `PaperlessBilling`, `PaymentMethod` | How they pay |
| `MonthlyCharges`, `TotalCharges` | Money, per month and since the start |
| `Churn` | Target: did the customer leave within the last month? |

### Task 1.1: Find the column with the wrong type

Print `df.dtypes`. One column holds numbers but pandas read it as text. Which one, and why?

<details markdown="1">
<summary>Hint</summary>

Turn the suspicious column into numbers with `pd.to_numeric(column, errors="coerce")`. Values that cannot be converted become `NaN`. Then look at the rows where that happened.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
total = pd.to_numeric(df["TotalCharges"], errors="coerce")
problem_rows = df[total.isna()]

print(len(problem_rows), "rows could not be converted")
print(problem_rows[["tenure", "MonthlyCharges", "TotalCharges"]].head())
```

```text title="Output"
11 rows could not be converted
      tenure  MonthlyCharges TotalCharges
488        0           52.55
753        0           20.25
936        0           80.85
1082       0           25.75
1340       0           56.05
```

`TotalCharges` holds a blank space for 11 customers. Their `tenure` is 0, so they have just joined and have not paid anything yet. One text value is enough to make pandas read a whole column as text.

</details>

### Task 1.2: Fix it and prepare X and y

1. Convert `TotalCharges` to numbers and put 0 where the value was blank.
2. Make `X` without `customerID` and `Churn`.
3. Make `y` with 1 for `"Yes"` and 0 for `"No"`.

<details markdown="1">
<summary>Solution</summary>

```python
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

X = df.drop(columns=["customerID", "Churn"])
y = (df["Churn"] == "Yes").astype(int)

print("Missing values:", X.isna().sum().sum())
print(y.value_counts())
print("Share that left:", round(y.mean(), 3))
```

```text title="Output"
Missing values: 0
Churn
0    5174
1    1869
Name: count, dtype: int64
Share that left: 0.265
```

0 is the true value here, because these customers have paid nothing so far. Always find out why a value is missing before you choose what to fill in.

`customerID` goes away because it is only a label. A tree could memorise it.

</details>

About 27% left and 73% stayed. The two classes are not the same size, which is called class imbalance. It will matter on Day 4.

### Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Churn in training:", round(y_train.mean(), 3))
print("Churn in test:", round(y_test.mean(), 3))
```

```text title="Output"
Churn in training: 0.265
Churn in test: 0.265
```

`stratify=y` keeps the same share of leavers in both parts.

---

## Day 2: Explore

For a yes or no target, the question is always the same: how does the churn rate change between groups?

```python
train = X_train.copy()
train["Churn"] = y_train

print(train.groupby("Contract")["Churn"].agg(["mean", "count"]).round(3))
```

```text title="Output"
                 mean  count
Contract
Month-to-month  0.427   3102
One year        0.111   1173
Two year        0.029   1359
```

The mean of a column of 0s and 1s is the share of 1s, so `mean` is the churn rate. Customers who can leave any month do so far more often than those with a two-year contract.

### Task 2.1: Which groups leave most?

Print the churn rate for `InternetService`, `PaymentMethod` and `TechSupport`. Use a loop.

<details markdown="1">
<summary>Solution</summary>

```python
for column in ["InternetService", "PaymentMethod", "TechSupport"]:
    print(train.groupby(column)["Churn"].mean().sort_values(ascending=False).round(3))
    print()
```

```text title="Output"
InternetService
Fiber optic    0.421
DSL            0.187
No             0.072
Name: Churn, dtype: float64

PaymentMethod
Electronic check             0.457
Mailed check                 0.193
Bank transfer (automatic)    0.162
Credit card (automatic)      0.149
Name: Churn, dtype: float64

TechSupport
No                     0.418
Yes                    0.152
No internet service    0.072
Name: Churn, dtype: float64
```

Fiber customers, people who pay by electronic check, and people without tech support leave most often. These are links, not reasons. Fiber is also more expensive, for example, so the price may be what drives people away.

</details>

### Task 2.2: Tenure

Draw two histograms of `tenure` in one chart, one for those who stayed and one for those who left.

<details markdown="1">
<summary>Hint</summary>

`sns.histplot` accepts `hue="Churn"`. Add `multiple="dodge"` to put the bars next to each other.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
plt.figure(figsize=(9, 4.5))
sns.histplot(data=train, x="tenure", hue="Churn", bins=24, multiple="dodge")
plt.title("Months with the company, stayed (0) and left (1)")
plt.xlabel("Tenure (months)")
plt.ylabel("Customers")
plt.show()
```

![Histogram of tenure. Leaving is most common in the first months and gets rare after a few years](../assets/figures/p02-tenure.png)

The first months are the riskiest. More than half of the customers in their first three months left. Later the risk falls, and people who have stayed for years rarely leave. Still, about half of all leavers had been there for ten months or more.

</details>

---

## Day 3: Turn categories into numbers

Models calculate with numbers, and most columns here are text. One-hot encoding makes one new column per category and puts a 1 in the column that applies.

| Contract | Month-to-month | One year | Two year |
|---|---|---|---|
| Month-to-month | 1 | 0 | 0 |
| Two year | 0 | 0 | 1 |

Why not simply 0, 1 and 2? That would tell a linear model that "Two year" is twice "One year" and that the steps between categories are equal. For `PaymentMethod` such an order makes no sense at all.

Number columns need scaling and text columns need encoding. `ColumnTransformer` sends each group of columns to its own step.

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

number_columns = ["tenure", "MonthlyCharges", "TotalCharges"]
text_columns = [column for column in X_train.columns if column not in number_columns]

prepare = ColumnTransformer([
    ("numbers", StandardScaler(), number_columns),
    ("text", OneHotEncoder(handle_unknown="ignore"), text_columns),
])

print(len(number_columns), "number columns,", len(text_columns), "category columns")
print("Columns after preparing:", prepare.fit_transform(X_train).shape[1])
```

```text title="Output"
3 number columns, 16 category columns
Columns after preparing: 46
```

- The line with `for` inside square brackets is a list comprehension. It builds a list with a loop in one line.
- `handle_unknown="ignore"` puts zeros in all columns when a new category turns up later. Without it, the model stops with an error.
- `SeniorCitizen` is already 0 or 1 and goes with the categories, which does no harm.

More ways to encode: [encoding categories](https://pocket-ml.vercel.app/#/preprocessing/encoding-categories).

---

## Day 4: Why accuracy fools you

Accuracy is the share of correct answers. Start with a baseline that says "nobody leaves".

```python
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_score

baseline = DummyClassifier(strategy="most_frequent")
accuracy = cross_val_score(baseline, X_train, y_train, cv=5).mean()
print("Accuracy of 'nobody leaves':", round(accuracy, 3))
```

```text title="Output"
Accuracy of 'nobody leaves': 0.735
```

It is right 73% of the time and completely useless, because it never finds a single customer who leaves. With unequal classes, accuracy mostly tells you how big the larger class is.

### The four kinds of answer

| | Model says "stays" | Model says "leaves" |
|---|---|---|
| Really stays | True negative (TN) | False positive (FP): a false alarm |
| Really leaves | False negative (FN): a missed leaver | True positive (TP) |

This table is the confusion matrix. All the usual metrics come from it.

| Metric | Formula | Question it answers |
|---|---|---|
| Precision | TP / (TP + FP) | Of those I warned about, how many really leave? |
| Recall | TP / (TP + FN) | Of those who really leave, how many did I catch? |
| F1 | 2 × precision × recall / (precision + recall) | One number that is only high when both are high |

### Task 4.1: Work it out by hand

A model checks 100 customers and 20 of them really leave. It warns about 25 customers, and 15 of those really leave. Work out TP, FP, FN, TN, then accuracy, precision and recall.

<details markdown="1">
<summary>Solution</summary>

- TP = 15, the warned customers who leave.
- FP = 25 - 15 = 10, false alarms.
- FN = 20 - 15 = 5, missed leavers.
- TN = 100 - 15 - 10 - 5 = 70.

Accuracy is (15 + 70) / 100 = 0.85. Precision is 15 / 25 = 0.60. Recall is 15 / 20 = 0.75.

</details>

### Task 4.2: Which error costs more?

The company sends a $10 voucher to each customer the model warns about. A customer who leaves costs about $200 in lost income. Would you rather have high precision or high recall?

<details markdown="1">
<summary>Answer</summary>

High recall. A false alarm wastes $10 and a missed leaver loses $200. If each warning needed a $150 discount, you would care much more about precision. The right metric depends on what the errors cost, so ask that first.

</details>

---

## Day 5: Train three classifiers

Logistic regression is linear regression with one more step. It adds up the weighted features, then squeezes the result into a number between 0 and 1, which it treats as the probability of class 1. Despite the name, it is a classifier.

Trees and forests work as in Project 1, except that a leaf votes for a class.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

models = {
    "Baseline": baseline,
    "Logistic regression": LogisticRegression(max_iter=1000),
    "Decision tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42),
}

rows = []
for name, model in models.items():
    pipeline = make_pipeline(prepare, model)
    scores = cross_validate(
        pipeline, X_train, y_train, cv=5,
        scoring=("accuracy", "recall", "f1", "roc_auc"), n_jobs=-1,
    )
    rows.append({
        "model": name,
        "accuracy": scores["test_accuracy"].mean(),
        "recall": scores["test_recall"].mean(),
        "f1": scores["test_f1"].mean(),
        "roc_auc": scores["test_roc_auc"].mean(),
    })

print(pd.DataFrame(rows).set_index("model").round(3))
```

```text title="Output"
                     accuracy  recall     f1  roc_auc
model
Baseline                0.735   0.000  0.000    0.500
Logistic regression     0.804   0.548  0.598    0.846
Decision tree           0.786   0.518  0.560    0.826
Random forest           0.800   0.498  0.569    0.846
```

`max_iter=1000` gives logistic regression more steps to finish. ROC-AUC is explained on Day 6. For now, 0.5 is guessing and 1.0 is perfect.

### Task 5.1: Read the table

1. How much better is the best accuracy than the baseline?
2. What share of leavers does logistic regression catch?
3. Which model would you pick?

<details markdown="1">
<summary>Answer</summary>

1. About 7 points, 0.80 against 0.73. That sounds small.
2. About 55%. It misses almost half of the customers who leave, even though its accuracy looks fine.
3. Logistic regression and the forest are nearly tied on ROC-AUC. Take logistic regression. It is simpler and faster, and you can explain it.

</details>

---

## Day 6: Probabilities and thresholds

A classifier gives a probability first. The yes or no comes from comparing it with a threshold, which is 0.5 unless you change it. You are free to move it.

To study thresholds you need probabilities for customers the model did not train on. `cross_val_predict` gives you that for all training rows: each customer is scored by a model that never saw them.

```python
from sklearn.model_selection import cross_val_predict

churn_model = make_pipeline(prepare, LogisticRegression(max_iter=1000))

probabilities = cross_val_predict(
    churn_model, X_train, y_train, cv=5, method="predict_proba"
)[:, 1]

print(probabilities[:5].round(3))
```

```text title="Output"
[0.321 0.309 0.044 0.082 0.383]
```

`predict_proba` returns two columns, the probability of class 0 and of class 1. `[:, 1]` keeps the second one, the probability of leaving.

### Task 6.1: Try three thresholds

For the thresholds 0.3, 0.5 and 0.7, print precision, recall and the number of customers warned.

<details markdown="1">
<summary>Hint</summary>

`warned = probabilities >= threshold` gives `True` or `False` per customer. `precision_score(y_train, warned)` and `recall_score(y_train, warned)` accept that.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.metrics import precision_score, recall_score

for threshold in [0.3, 0.5, 0.7]:
    warned = probabilities >= threshold
    precision = precision_score(y_train, warned)
    recall = recall_score(y_train, warned)
    print(f"threshold {threshold}: precision {precision:.2f}, "
          f"recall {recall:.2f}, warned {warned.sum()}")
```

```text title="Output"
threshold 0.3: precision 0.54, recall 0.76, warned 2118
threshold 0.5: precision 0.66, recall 0.55, warned 1247
threshold 0.7: precision 0.79, recall 0.21, warned 400
```

A lower threshold warns about more people. It catches more leavers and raises more false alarms. Precision and recall pull against each other, and the threshold is where you choose the balance. The model itself did not change.

</details>

### The ROC curve

The ROC curve shows all thresholds at once. The y axis is recall. The x axis is the false positive rate, the share of loyal customers who get a false alarm.

```python
from sklearn.metrics import roc_auc_score, roc_curve

false_alarm_rate, recall_values, _ = roc_curve(y_train, probabilities)

plt.figure(figsize=(6, 5.5))
plt.plot(false_alarm_rate, recall_values, label="Logistic regression")
plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Guessing")
plt.title(f"ROC curve, area = {roc_auc_score(y_train, probabilities):.3f}")
plt.xlabel("False positive rate")
plt.ylabel("Recall (true positive rate)")
plt.legend()
plt.show()
```

![ROC curve well above the diagonal of guessing](../assets/figures/p02-roc.png)

The area under the curve is ROC-AUC. It has a plain meaning: take one random leaver and one random loyal customer, and it is the chance that the model gives the leaver the higher probability.

### Task 6.2: Choose the threshold by cost

Use the costs from Task 4.2: a voucher costs $10 and a missed leaver costs $200. Assume that a voucher keeps 30% of the leavers who get one. Find the threshold from 0.05 to 0.95 with the highest profit compared with doing nothing.

Later steps use `best_threshold`.

<details markdown="1">
<summary>Hint</summary>

Every warned customer costs $10. Every warned customer who would have left brings back 0.3 × $200 = $60 on average. Try each threshold in a loop and keep the profits in a list. `np.arange(0.05, 0.96, 0.05)` makes the thresholds.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
thresholds = np.arange(0.05, 0.96, 0.05)
profits = []

for threshold in thresholds:
    warned = probabilities >= threshold
    leavers_warned = (warned & (y_train == 1)).sum()
    profits.append(60 * leavers_warned - 10 * warned.sum())

best_threshold = float(thresholds[np.argmax(profits)])
print(f"Best threshold: {best_threshold:.2f}")
print(f"Profit there: ${max(profits):,}")

plt.figure(figsize=(8, 4.5))
plt.plot(thresholds, profits, marker="o")
plt.axvline(best_threshold, linestyle="--", color="grey")
plt.title("Profit of the voucher campaign")
plt.xlabel("Threshold")
plt.ylabel("Profit ($)")
plt.show()
```

![Profit by threshold, highest at a low threshold](../assets/figures/p02-profit.png)

```text title="Output"
Best threshold: 0.15
Profit there: $50,900
```

The best threshold is far below 0.5. A voucher pays off when 60 × probability is more than 10, which means a probability above 1/6, or about 0.17. The curve found by trying agrees with that.

The 30% is an assumption for practice. In a real company you would measure it by sending vouchers to a random part of the customers.

</details>

---

## Day 7: Class imbalance

Another way to catch more leavers is to make them count more during training. `class_weight="balanced"` gives the rare class a bigger weight in the loss.

### Task 7.1: Compare with and without class weights

Train logistic regression with `class_weight="balanced"`. Get its probabilities with `cross_val_predict` and compare ROC-AUC and recall at threshold 0.5 with the plain model.

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.metrics import recall_score

balanced_model = make_pipeline(
    prepare, LogisticRegression(max_iter=1000, class_weight="balanced")
)
balanced_probabilities = cross_val_predict(
    balanced_model, X_train, y_train, cv=5, method="predict_proba"
)[:, 1]

for name, values in [("Plain", probabilities), ("Balanced", balanced_probabilities)]:
    print(f"{name:9} ROC-AUC {roc_auc_score(y_train, values):.3f}  "
          f"recall at 0.5 {recall_score(y_train, values >= 0.5):.2f}  "
          f"average probability {values.mean():.2f}")
```

```text title="Output"
Plain     ROC-AUC 0.846  recall at 0.5 0.55  average probability 0.27
Balanced  ROC-AUC 0.845  recall at 0.5 0.80  average probability 0.41
```

Recall at 0.5 jumps, and ROC-AUC stays the same. So the balanced model does not rank customers better. It only pushes all probabilities up, which does the same as lowering the threshold.

There is a price. Only 27% of customers leave, but the balanced model says 41% on average, so its numbers are no longer real probabilities. If you want to use them in a calculation like the voucher profit, keep the plain model and move the threshold.

</details>

<details markdown="1">
<summary>Optional: resampling, and the mistake to avoid</summary>

Resampling changes the training rows until the classes are equal, for example by repeating rows of the rare class. Do it only on training rows, after the split.

If you repeat rows before splitting, copies of the same customer land in training and in test. The model has then already seen the test customers and the score is far too good. The same goes for cross-validation: resample inside each fold, never before. The library `imbalanced-learn` has a pipeline that does this correctly. The Pocket ML section on [class imbalance](https://pocket-ml.vercel.app/#/preprocessing/class-imbalance) shows code.

</details>

---

## Day 8: Final test

Your choice is logistic regression, plain, with the threshold from Task 6.2. Now open the test set.

### Task 8.1: Final numbers

Train `churn_model` on all training rows. Apply `best_threshold` to the test probabilities. Draw the confusion matrix, print precision, recall and ROC-AUC, and work out the profit on the test customers.

<details markdown="1">
<summary>Hint</summary>

`ConfusionMatrixDisplay.from_predictions(y_test, warned, display_labels=[...])` draws the matrix.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.metrics import ConfusionMatrixDisplay, precision_score, recall_score

churn_model.fit(X_train, y_train)
test_probabilities = churn_model.predict_proba(X_test)[:, 1]
test_warned = (test_probabilities >= best_threshold).astype(int)

print("Precision:", round(precision_score(y_test, test_warned), 3))
print("Recall:   ", round(recall_score(y_test, test_warned), 3))
print("ROC-AUC:  ", round(roc_auc_score(y_test, test_probabilities), 3))

leavers_warned = ((test_warned == 1) & (y_test == 1)).sum()
print("Profit:   ", f"${60 * leavers_warned - 10 * test_warned.sum():,}")
print("Profit if everybody gets a voucher:", f"${60 * y_test.sum() - 10 * len(y_test):,}")

ConfusionMatrixDisplay.from_predictions(
    y_test, test_warned, display_labels=["stays", "leaves"], cmap="Blues", colorbar=False
)
plt.title("Test customers")
plt.show()
```

![Confusion matrix for the test customers](../assets/figures/p02-confusion.png)

```text title="Output"
Precision: 0.44
Recall:    0.914
ROC-AUC:   0.842
Profit:    $12,740
Profit if everybody gets a voucher: $8,350
```

At this threshold the model catches more than nine out of ten leavers. Fewer than half of the warned customers would really have left, and that is fine because a voucher is cheap. The last line is a second baseline: sending a voucher to everybody also earns money, and the model has to beat that too.

</details>

### Task 8.2: Which features push customers out?

Show the five largest and the five smallest weights of the trained model.

<details markdown="1">
<summary>Hint</summary>

`churn_model[0].get_feature_names_out()` gives the names after encoding. The weights are in `churn_model[-1].coef_[0]`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
names = churn_model[0].get_feature_names_out()
weights = pd.Series(churn_model[-1].coef_[0], index=names).sort_values()

print("Towards staying:")
print(weights.head(5).round(2))
print()
print("Towards leaving:")
print(weights.tail(5).round(2))
```

```text title="Output"
Towards staying:
numbers__tenure             -1.26
text__Contract_Two year     -0.76
text__InternetService_DSL   -0.64
numbers__MonthlyCharges     -0.60
text__PaperlessBilling_No   -0.33
dtype: float64

Towards leaving:
text__StreamingTV_Yes                0.21
text__StreamingMovies_Yes            0.21
numbers__TotalCharges                0.53
text__Contract_Month-to-month        0.59
text__InternetService_Fiber optic    0.65
dtype: float64
```

A long tenure and a two-year contract hold customers. A month-to-month contract and fiber internet push the other way. `TotalCharges` looks odd with its positive weight. It is roughly tenure times monthly charges, so the model balances it against the strong negative weight on tenure. You saw the same effect with rooms and bedrooms in Project 1.

</details>

<details markdown="1">
<summary>Optional: groups without answers</summary>

So far you always had a column with the right answers. Clustering works without one. It looks for rows that are close to each other and puts them into groups. k-means is the best known method: you say how many groups you want, and it moves the centres of the groups until every customer belongs to the nearest one.

```python
from sklearn.cluster import KMeans

columns = ["tenure", "MonthlyCharges"]
grouping = make_pipeline(StandardScaler(), KMeans(n_clusters=4, n_init=10, random_state=42))
group = grouping.fit_predict(X_train[columns])

summary = X_train[columns].assign(left=y_train).groupby(group).agg(
    customers=("tenure", "count"), tenure=("tenure", "mean"),
    charges=("MonthlyCharges", "mean"), churn_rate=("left", "mean"),
)
print(summary.round(2))
```

```text title="Output"
   customers  tenure  charges  churn_rate
0       1588   58.61    93.17        0.16
1        919   54.07    34.32        0.05
2       1391   10.61    32.44        0.24
3       1736   14.68    81.34        0.49
```

The method never saw who left. It only used the two columns, and the groups still differ a lot in their churn rate. Fairly recent customers with high bills are the group to worry about. About half of them left.

There is no right number of groups and no accuracy to check. You judge a clustering by whether the groups make sense and help somebody. Scaling matters, because the distance would otherwise depend on the column with the larger numbers. The Pocket ML sheet on [k-means](https://pocket-ml.vercel.app/#/unsupervised/kmeans) shows how to compare different numbers of groups.

</details>

---

## Common mistakes

| Mistake | What goes wrong |
|---|---|
| Reporting only accuracy | A model that finds no leavers can look good |
| Choosing the threshold on the test set | The final score is too good |
| Resampling before the split | Copies of training rows end up in the test |
| Leaving `customerID` in | The model can memorise customers |
| Calling the output of a balanced model a probability | It is too high |

## Check yourself

<details markdown="1">
<summary>What changes when you go from regression to classification?</summary>

The target is a category, the model gives a probability per class, and the metrics count right and wrong answers instead of measuring a distance.

</details>

<details markdown="1">
<summary>Give an example where precision matters more than recall.</summary>

A spam filter. A real message in the spam folder is worse than one spam message in the inbox. You will build it in Project 3.

</details>

<details markdown="1">
<summary>Two models have the same recall at 0.5 but different ROC-AUC. What does that tell you?</summary>

They catch equally many at that one threshold, but over all thresholds the one with the higher ROC-AUC ranks leavers above loyal customers more often.

</details>

<details markdown="1">
<summary>Why use <code>cross_val_predict</code> to pick the threshold?</summary>

It scores each training customer with a model that did not train on them. The probabilities are honest and the test set stays closed.

</details>

## Limits of this model

- The company is invented and the data covers one moment. A real model needs data collected before the customer left, and must be checked again as habits change.
- `Churn` means "left within the last month". Some services may have been cancelled as part of leaving, so check in a real project that each feature was known before the event.
- The model finds who may leave. It does not say who would stay because of a voucher. That needs an experiment.
- Gender and age group are in the data. Giving discounts based on them can be unfair, and in some countries it is not allowed. Try the model without them and see how little changes.

## Checklist

- [ ] I found and fixed the text values in a number column
- [ ] I compared churn rates between groups
- [ ] I encoded categories inside a pipeline
- [ ] I can fill in a confusion matrix by hand
- [ ] I can explain precision and recall without looking
- [ ] I moved the threshold and saw both change
- [ ] I chose a threshold from costs
- [ ] I know what class weights do to probabilities
- [ ] I opened the test set once

## Try more

- Remove `gender` and `SeniorCitizen` and compare the ROC-AUC.
- Change the voucher cost to $30. Where does the best threshold move, and why?
- Continue with the [Customer Churn Model](https://pocket-ml.vercel.app/#/churn) project in Pocket ML, which uses gradient boosting and explains single predictions.

## Data and sources

Telco Customer Churn, a sample dataset by IBM about a fictional company. The copy here comes from the [IBM code pattern repository](https://github.com/IBM/telco-customer-churn-on-icp4d), which is published under the Apache 2.0 licence. IBM does not state a separate licence for the data itself.

Pocket ML sheets for this project: [Model Evaluation](https://pocket-ml.vercel.app/#/evaluation), [choosing a threshold](https://pocket-ml.vercel.app/#/evaluation/choosing-a-threshold), [Scikit-learn](https://pocket-ml.vercel.app/#/sklearn/classification-models).

Next: [Project 3, spam messages](03-spam-messages.md)

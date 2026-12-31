---
title: "Project 10: On your own"
description: A full project with a brief and no step-by-step instructions. Solve it alone, then mark your own work.
---

# Project 10: On your own

[Open in Colab](https://colab.research.google.com/github/404rush/ml-0-to-100/blob/main/notebooks/10-capstone.ipynb) · [Starter notebook](https://github.com/404rush/ml-0-to-100/blob/main/notebooks/10-capstone.ipynb) · [Solution notebook](https://github.com/404rush/ml-0-to-100/blob/main/solutions/10-capstone.ipynb) · [Solution as .py](https://github.com/404rush/ml-0-to-100/blob/main/solutions/10-capstone.py)

| | |
|---|---|
| You build | A complete project, from a vague request to a recommendation |
| You learn | Making the decisions that the earlier projects made for you |
| Data | UCI Wine Quality, 6,497 Portuguese wines |
| Time | As long as you need. A weekend is realistic |
| Before this | Projects 0 to 7. Project 8 helps |

So far somebody told you which column to predict, which metric to use and where the traps are. This time you get what you would get at work: a request, a file and little else.

There is a full solution at the end of this page. Do not open it before you have a result of your own, even a poor one.

---

## The brief

> We run a wine shop and get lists of several hundred wines from producers in Portugal. Each comes with lab values. We can only taste about 100 bottles per list. A panel has already graded about 6,500 wines from 0 to 10. We want to find as many wines with 7 or more as we can among the 100 we taste. Can you tell us which bottles to open?

## The data

```python
import pandas as pd

DATA = "https://raw.githubusercontent.com/404rush/ml-0-to-100/main/data/"

red = pd.read_csv(DATA + "wine_quality_red.csv", sep=";")
white = pd.read_csv(DATA + "wine_quality_white.csv", sep=";")

print("Red:  ", red.shape)
print("White:", white.shape)
print(list(red.columns))
```

```text title="Output"
Red:   (1599, 12)
White: (4898, 12)
['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol', 'quality']
```

Each row is one wine. Eleven columns are lab values such as acidity, sugar and alcohol. `quality` is the median grade from at least three tasters.

## What to hand in

Hand it in to yourself, as a notebook that somebody else could read from top to bottom:

1. The request as an ML problem, in two sentences: what is a row, what is the target, what does the model return?
2. A look at the data, with everything odd that you found and what you did about it.
3. A split and a metric, with reasons.
4. A baseline.
5. At least two models, compared in a fair way.
6. One result on the test set, in words that the shop understands.
7. The limits. When should the shop not trust it?

<!-- cells: 1. The problem | 2. The data | 3. Split and metric | 4. Baselines | 5. Models | 6. The result | 7. Limits -->

## If you are stuck

Open one at a time.

<details markdown="1">
<summary>Nudge 1: the target</summary>

The shop does not need the exact grade. It needs the best 100 at the top of a list. Which kind of problem has a yes or no answer and still gives you an order?

</details>

<details markdown="1">
<summary>Nudge 2: the data</summary>

What was the first thing you checked in Project 3 before splitting?

</details>

<details markdown="1">
<summary>Nudge 3: the metric</summary>

Project 7 looked only at the first ten places of a list. The shop looks only at the first 100.

</details>

---

<!-- answers -->

## The solution

One way of many. Compare your reasons with these, not only your numbers.

<details markdown="1">
<summary>Solution: 1. The problem</summary>

A row is one wine. The target is 1 if the panel gave 7 or more. The model returns a probability, and the shop tastes the 100 wines with the highest one.

Predicting the grade with regression and sorting by it is just as valid. Classification matches the question "7 or more" more directly.

</details>

<details markdown="1">
<summary>Solution: 2. The data</summary>

```python
red["is_red"] = 1
white["is_red"] = 0
wine = pd.concat([red, white], ignore_index=True)

print("Missing values:", wine.isna().sum().sum())
print("Duplicate rows:", wine.duplicated().sum())
print(wine["quality"].value_counts().sort_index().to_dict())
print("Good reds:  ", round((red["quality"] >= 7).mean(), 3))
print("Good whites:", round((white["quality"] >= 7).mean(), 3))
```

```text title="Output"
Missing values: 0
Duplicate rows: 1177
{3: 30, 4: 216, 5: 2138, 6: 2836, 7: 1079, 8: 193, 9: 5}
Good reds:   0.136
Good whites: 0.216
```

More than 1,000 rows are exact copies of another row, down to the last decimal of twelve columns. That is not chance. They may be the same wine entered twice, or several bottles of one wine. Either way, a copy in the test set is a question the model has already seen. Remove them.

```python
wine = wine.drop_duplicates().reset_index(drop=True)
wine["good"] = (wine["quality"] >= 7).astype(int)

print("Rows left:", len(wine))
print("Share of good wines:", round(wine["good"].mean(), 3))
```

```text title="Output"
Rows left: 5320
Share of good wines: 0.19
```

`quality` itself must not be a feature, because it is the answer.

</details>

<details markdown="1">
<summary>Solution: 3. Split and metric</summary>

```python
from sklearn.model_selection import train_test_split

X = wine.drop(columns=["quality", "good"])
y = wine["good"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(len(X_train), "for training,", len(X_test), "for the test")
```

```text title="Output"
4256 for training, 1064 for the test
```

The shop's own measure is precision among the first 100: how many of the 100 tasted wines are good? That is the number to report. But it depends on only 100 wines and jumps around, so use average precision to choose between models. It rewards the same thing, good wines near the top, and uses all of the list.

Accuracy would be the wrong choice. Saying "no wine is good" is right about 81% of the time.

There are no dates in the file, so a random split is the only option.

</details>

<details markdown="1">
<summary>Solution: 4. and 5. Baselines and models</summary>

```python
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

alcohol_only = make_pipeline(StandardScaler(), LogisticRegression())

models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1),
    "Gradient boosting": HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=15, random_state=42),
}


def score(model, features):
    return cross_val_score(model, features, y_train, cv=5, scoring="average_precision").mean()


print(f"{'Random order':20} {score(DummyClassifier(), X_train):.3f}")
print(f"{'Alcohol only':20} {score(alcohol_only, X_train[['alcohol']]):.3f}")
for name, model in models.items():
    print(f"{name:20} {score(model, X_train):.3f}")
```

```text title="Output"
Random order         0.190
Alcohol only         0.466
Logistic regression  0.522
Random forest        0.571
Gradient boosting    0.541
```

"Alcohol only" is a baseline that the shop could use without any model: sort by alcohol and take the top. It is surprisingly good. A model has to beat this and not only the random order.

The forest is ahead. Tuning is optional. A quick look at one setting is enough here:

```python
for leaf in [1, 3, 10]:
    forest = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=leaf, random_state=42, n_jobs=-1)
    print(f"min_samples_leaf={leaf}: {score(forest, X_train):.3f}")
```

```text title="Output"
min_samples_leaf=1: 0.580
min_samples_leaf=3: 0.571
min_samples_leaf=10: 0.556
```

The differences are small. This solution keeps 3, and 1 would be just as reasonable.

</details>

<details markdown="1">
<summary>Solution: 6. The result</summary>

```python
import numpy as np
from sklearn.metrics import average_precision_score

final_model = models["Random forest"].fit(X_train, y_train)
chance = final_model.predict_proba(X_test)[:, 1]

model_pick = np.argsort(-chance)[:100]
alcohol_pick = np.argsort(-X_test["alcohol"].to_numpy(), kind="stable")[:100]
truth = y_test.to_numpy()

print("Average precision:", round(average_precision_score(y_test, chance), 3))
print("Good wines on the whole list:", truth.sum(), "of", len(truth))
print("Good among 100 random bottles, on average:", round(100 * truth.mean()))
print("Good among the 100 with most alcohol:", truth[alcohol_pick].sum())
print("Good among the 100 chosen by the model:", truth[model_pick].sum())
```

```text title="Output"
Average precision: 0.604
Good wines on the whole list: 202 of 1064
Good among 100 random bottles, on average: 19
Good among the 100 with most alcohol: 58
Good among the 100 chosen by the model: 67
```

The test list has more than 1,000 wines, but the brief speaks of several hundred. On a shorter list there are fewer good wines to find, so the same model finds fewer. Check that before you promise anything. Draw many short lists from the test set and take the average:

```python
random = np.random.default_rng(42)

for size in [300, 500]:
    found = []
    available = []
    for repeat in range(500):
        rows = random.choice(len(truth), size=size, replace=False)
        best_rows = rows[np.argsort(-chance[rows])[:100]]
        found.append(truth[best_rows].sum())
        available.append(truth[rows].sum())
    print(f"List of {size}: {np.mean(found):.0f} good among the 100 tasted, "
          f"{np.mean(available):.0f} on the list")
```

```text title="Output"
List of 300: 46 good among the 100 tasted, 57 on the list
List of 500: 55 good among the 100 tasted, 94 on the list
```

For the shop: "From a list of 500 wines, open the 100 that the model puts first. In our test, about 55 of them had a grade of 7 or better. If you opened 100 at random, it would be about 19. On a list of 300 you can expect about 46."

Leave the average precision for your notes. The shop cannot do anything with it.

</details>

<details markdown="1">
<summary>Solution: 7. Limits, and what the duplicates would have done</summary>

What would you have reported with the duplicates still in?

```python
with_copies = pd.concat([red, white], ignore_index=True)
copies_X = with_copies.drop(columns="quality")
copies_y = (with_copies["quality"] >= 7).astype(int)

for name, features, target in [("With copies", copies_X, copies_y), ("Without copies", X, y)]:
    value = cross_val_score(
        RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        features.sample(frac=1, random_state=0), target.sample(frac=1, random_state=0),
        cv=5, scoring="average_precision",
    ).mean()
    print(f"{name}: {value:.3f}")
```

```text title="Output"
With copies: 0.795
Without copies: 0.591
```

With the copies, the score looks far better, and none of that gain is real.

Limits to tell the shop:

- All wines are Portuguese "Vinho Verde". The model knows nothing about other regions.
- The target is the taste of one panel, not of your customers.
- Price, grape and year are not in the data.
- If the shop only ever tastes what the model suggests, it never finds out what the model misses. Taste ten random bottles as well.

</details>

<!-- end answers -->

---

## Mark your own work

Give yourself the points. Be strict.

| Part | Points |
|---|---|
| I wrote down row, target and output before coding | 10 |
| I found the duplicates and removed them before the split | 15 |
| `quality` is not among my features | 10 |
| My metric fits "the best 100", and I said why | 15 |
| I have a baseline, and I also compared with a simple rule such as "most alcohol first" | 10 |
| I compared two or more models with cross-validation, all on the same rows | 10 |
| I used the test set once | 10 |
| My result is a sentence that the shop understands | 10 |
| I named at least three limits | 10 |

Above 70, you can run a project alone. Between 50 and 70, look at where you lost the points and go back to that project. Below 50, do Project 2 or 3 again without looking at the solutions, then come back to this one.

## Checklist

- [ ] I finished my own version before opening the solution
- [ ] I marked my work and know where I lost points
- [ ] I fixed at least one weak part and ran the notebook again from the top
- [ ] I explained the result to somebody in a few sentences

## Do another one

The next project should be your own. Some data that is already in this repo gives new questions:

- Bike rentals: predict on which days `casual` users outnumber `registered` ones, using only what is known the evening before.
- California housing: predict the income of an area from everything else. When would that be a bad idea?
- MovieLens: predict whether a user will give 4 stars or more to a movie they have already picked.

For new topics see [what comes next](../next.md).

## Data and sources

Wine Quality. Cortez, P., Cerdeira, A., Almeida, F., Matos, T. and Reis, J. (2009), UCI Machine Learning Repository, [doi.org/10.24432/C56S3T](https://doi.org/10.24432/C56S3T). Licence: CC BY 4.0. The copies in this repo are unchanged.

Pocket ML has a [project workflow](https://pocket-ml.vercel.app/#/workflow) with a [leakage checklist](https://pocket-ml.vercel.app/#/workflow/leakage-checklist), which you may keep open while you work.

---
title: "Project 5: Bike rentals"
description: Predict how many bikes are rented each hour, and learn to validate a model in time order.
---

# Project 5: Bike rentals

[Open in Colab](https://colab.research.google.com/github/404rush/ml-0-to-100/blob/main/notebooks/05-bike-rentals.ipynb) · [Starter notebook](https://github.com/404rush/ml-0-to-100/blob/main/notebooks/05-bike-rentals.ipynb) · [Solution notebook](https://github.com/404rush/ml-0-to-100/blob/main/solutions/05-bike-rentals.ipynb) · [Solution as .py](https://github.com/404rush/ml-0-to-100/blob/main/solutions/05-bike-rentals.py)

| | |
|---|---|
| You build | A model that predicts how many bikes are rented in a given hour |
| You learn | Date features, cyclical features, gradient boosting, validation in time order, error analysis |
| Data | UCI Bike Sharing, every hour of 2011 and 2012 in Washington DC |
| Time | 7 to 9 days, about an hour a day |
| Before this | [Project 1](01-california-housing.md) |

A bike sharing company has to move bikes around the city every day. If it knows how many people will ride at 8 in the morning, it can have the bikes ready.

You go back to regression here, with one new problem. The rows are in time order, and the model will be used on the future. A random split, which was fine until now, gives a wrong picture for such data.

---

## Day 1: Load and look

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA = "https://raw.githubusercontent.com/404rush/ml-0-to-100/main/data/"

bikes = pd.read_csv(DATA + "bike_sharing_hour.csv", parse_dates=["dteday"])

print(bikes.shape)
print(bikes.head(3).T)
```

```text title="Output"
(17379, 17)
                              0                    1                    2
instant                       1                    2                    3
dteday      2011-01-01 00:00:00  2011-01-01 00:00:00  2011-01-01 00:00:00
season                        1                    1                    1
yr                            0                    0                    0
mnth                          1                    1                    1
hr                            0                    1                    2
holiday                       0                    0                    0
weekday                       6                    6                    6
workingday                    0                    0                    0
weathersit                    1                    1                    1
temp                       0.24                 0.22                 0.22
atemp                    0.2879               0.2727               0.2727
hum                        0.81                  0.8                  0.8
windspeed                   0.0                  0.0                  0.0
casual                        3                    8                    5
registered                   13                   32                   27
cnt                          16                   40                   32
```

`parse_dates` turns the text `2011-01-01` into a real date that pandas can calculate with.

| Column | Meaning |
|---|---|
| `dteday`, `hr` | Date and hour (0 to 23) |
| `yr`, `mnth`, `season` | 0 for 2011 and 1 for 2012, month, season from 1 to 4 |
| `weekday`, `workingday`, `holiday` | Day of the week (0 is Sunday), 1 if it is a working day, 1 if it is a holiday |
| `weathersit` | 1 clear, 2 cloudy or misty, 3 light rain or snow, 4 heavy rain or snow |
| `temp`, `atemp`, `hum`, `windspeed` | Temperature, how warm it feels, humidity and wind, all scaled to values from 0 to 1 |
| `casual`, `registered` | Rentals by casual users and by registered users |
| `cnt` | Target: all rentals in this hour |

### Task 1.1: Find the trap

Two columns must never be used as features. Which ones, and why? Prove it with one line of code.

<details markdown="1">
<summary>Hint</summary>

Add `casual` and `registered`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
print((bikes["casual"] + bikes["registered"] == bikes["cnt"]).all())
```

```text title="Output"
True
```

The two columns add up to the target. A model would find that at once and score almost perfectly. In real use, you do not know how many casual users will come before the hour is over. This is data leakage hidden inside a column.

Ask this about every feature: would I know this value at the moment I make the prediction?

</details>

### Task 1.2: Are hours missing?

Date and hour are in two columns. Join them into one column `time`, which you will need all through this project:

```python
bikes["time"] = bikes["dteday"] + pd.to_timedelta(bikes["hr"], unit="h")
print(bikes["time"].iloc[[0, 1, 2]].to_list())
```

```text title="Output"
[Timestamp('2011-01-01 00:00:00'), Timestamp('2011-01-01 01:00:00'), Timestamp('2011-01-01 02:00:00')]
```

`pd.to_timedelta` turns the hour into a length of time that can be added to the date.

Two years have 731 days (2012 was a leap year). How many rows should there be, and how many are there?

<details markdown="1">
<summary>Solution</summary>

```python
print("Expected:", 731 * 24)
print("Found:   ", len(bikes))
print("In time order:", bikes["time"].is_monotonic_increasing)
```

```text title="Output"
Expected: 17544
Found:    17379
In time order: True
```

165 hours are missing. They are hours without any rental, mostly at night or during storms.

This matters later: the row 24 places above is not always the same hour of the day before.

</details>

---

## Day 2: Split, then explore

### Split in time order

If you split at random, the model trains on Tuesday 9:00 and Tuesday 11:00 and is tested on Tuesday 10:00. It can fill the gap from both sides. In real use the future has no other side. So train on the past and test on what comes after.

```python
cutoff = pd.Timestamp("2012-10-01")

train = bikes[bikes["time"] < cutoff].reset_index(drop=True)
test = bikes[bikes["time"] >= cutoff].reset_index(drop=True)

print("Training:", train["time"].min(), "to", train["time"].max(), len(train), "rows")
print("Test:    ", test["time"].min(), "to", test["time"].max(), len(test), "rows")
```

```text title="Output"
Training: 2011-01-01 00:00:00 to 2012-09-30 23:00:00 15211 rows
Test:     2012-10-01 00:00:00 to 2012-12-31 23:00:00 2168 rows
```

The last three months are the test set. From here on you only look at `train`.

### Task 2.1: The shape of a day

Plot the average `cnt` for each hour in `train`, with one line for working days and one for the other days.

<details markdown="1">
<summary>Hint</summary>

`train.groupby(["hr", "workingday"])["cnt"].mean().unstack()` gives one column for each kind of day. A DataFrame has a `.plot()` method.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
by_hour = train.groupby(["hr", "workingday"])["cnt"].mean().unstack()
by_hour.columns = ["Weekend or holiday", "Working day"]

by_hour.plot(figsize=(9, 4.5), marker="o", markersize=4)
plt.title("Average rentals by hour")
plt.xlabel("Hour of the day")
plt.ylabel("Rentals")
plt.show()
```

![Two lines. Working days peak at 8 and 17, other days have one wide hump in the afternoon](../assets/figures/p05-hours.png)

Working days have two peaks, at 8 and at 17, when people go to work and back. On other days there is one wide hump in the afternoon. So the effect of the hour depends on the kind of day. When the effect of one feature depends on another, that is called an interaction.

</details>

### Task 2.2: The long view

Plot the total rentals per week in `train`.

<details markdown="1">
<summary>Hint</summary>

`train.set_index("time")["cnt"].resample("W").sum()` adds up by calendar week. The first week is not complete, so cut it off with `.iloc[1:]`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
weekly = train.set_index("time")["cnt"].resample("W").sum().iloc[1:]

plt.figure(figsize=(10, 4))
plt.plot(weekly.index, weekly.values)
plt.title("Rentals per week")
plt.ylabel("Rentals")
plt.ylim(0)
plt.show()
```

![Weekly rentals. High in summer, low in winter, and the second year is higher than the first](../assets/figures/p05-weeks.png)

There is a yearly wave, high in summer and low in winter. On top of it the service grows, and 2012 is well above 2011. Keep the growth in mind. A model that learns from 2011 has never seen numbers as high as those of 2012.

</details>

---

## Day 3: Folds in time order

Cross-validation needs the same care as the split. `TimeSeriesSplit` makes folds where the scoring part always comes after the training part:

```text
fold 1   [train][score]
fold 2   [train ......][score]
fold 3   [train .............][score]
fold 4   [train ....................][score]
```

```python
from sklearn.model_selection import TimeSeriesSplit

folds = TimeSeriesSplit(n_splits=4, test_size=24 * 7 * 6)

for number, (past, future) in enumerate(folds.split(train), start=1):
    print(f"fold {number}: train until {train['time'].iloc[past[-1]].date()}, "
          f"score {train['time'].iloc[future[0]].date()} to {train['time'].iloc[future[-1]].date()}")
```

```text title="Output"
fold 1: train until 2012-04-15, score 2012-04-16 to 2012-05-27
fold 2: train until 2012-05-27, score 2012-05-28 to 2012-07-08
fold 3: train until 2012-07-08, score 2012-07-09 to 2012-08-19
fold 4: train until 2012-08-19, score 2012-08-20 to 2012-09-30
```

`test_size` is counted in rows, and 24 × 7 × 6 rows are about six weeks.

---

## Day 4: Baselines for time

"Always the average" is a weak baseline here. Two better ones:

- the average for this hour and this kind of day
- the value from the same hour one week ago

Start with a single fold, the last one. The loop over all folds comes at the end of the day.

```python
all_folds = list(folds.split(train))
past, future = all_folds[-1]

past_rows = train.iloc[past]
future_rows = train.iloc[future]
print(len(past_rows), "rows to learn from,", len(future_rows), "rows to predict")
```

```text title="Output"
14203 rows to learn from, 1008 rows to predict
```

`folds.split(train)` gives two lists of row positions for each fold, and `iloc` picks those rows.

### Joining two tables

The first baseline needs the average for each hour and kind of day, and then the right average next to each future row. `merge` does the second part. It joins two tables on the columns that you name.

```python
averages = past_rows.groupby(["hr", "workingday"], as_index=False)["cnt"].mean()
averages = averages.rename(columns={"cnt": "average_guess"})
print(averages.head(3))

future_rows = train.iloc[future].merge(averages, on=["hr", "workingday"], how="left")
print(future_rows[["time", "workingday", "cnt", "average_guess"]].head(3))
```

```text title="Output"
   hr  workingday  average_guess
0   0           0      85.823529
1   0           1      34.894089
2   1           0      64.748663
                 time  workingday  cnt  average_guess
0 2012-08-20 00:00:00           1   26      34.894089
1 2012-08-20 01:00:00           1   10      15.985185
2 2012-08-20 02:00:00           1    5       8.394472
```

- `as_index=False` keeps `hr` and `workingday` as normal columns, so that `merge` can find them.
- For each future row, `merge` looks for the row in `averages` with the same hour and the same kind of day, and adds its guess.
- `how="left"` keeps every row of the left table, even without a partner in the right one.

### Task 4.1: How wrong is the average?

Work out the MAE of `average_guess` on this fold.

<details markdown="1">
<summary>Hint</summary>

`mean_absolute_error(true_values, guesses)` from `sklearn.metrics`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.metrics import mean_absolute_error

print(round(mean_absolute_error(future_rows["cnt"], future_rows["average_guess"]), 1))
```

```text title="Output"
129.4
```

</details>

### Looking up values by time

For the second baseline, put the rentals into a Series that has the time as its index. Then you can ask for any moment.

```python
rentals_at = bikes.set_index("time")["cnt"]

wanted = pd.to_datetime(["2011-01-01 13:00", "2011-01-02 05:00"])
print(rentals_at.reindex(wanted))
```

```text title="Output"
2011-01-01 13:00:00    94.0
2011-01-02 05:00:00     NaN
Name: cnt, dtype: float64
```

`reindex` returns the values in the order that you ask for. Where a time does not exist, you get `NaN`. At 5 in the morning on 2 January nobody rented a bike, so that hour is missing.

This is no leak, although `rentals_at` holds all the data. You will only ask for values that are one week old, and in real use you would have those.

### Task 4.2: The same hour last week

Get the rentals from exactly seven days before each row of `future_rows`. Use `average_guess` where that hour is missing. What is the MAE?

<details markdown="1">
<summary>Hint</summary>

`future_rows["time"] - pd.Timedelta(days=7)` gives the times. Turn the result of `reindex` into an array with `.to_numpy()`, then fill the gaps with `np.where(np.isnan(values), ..., values)`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.metrics import mean_absolute_error

week_before = future_rows["time"] - pd.Timedelta(days=7)
last_week = rentals_at.reindex(week_before).to_numpy()
last_week = np.where(np.isnan(last_week), future_rows["average_guess"], last_week)

print(round(mean_absolute_error(future_rows["cnt"], last_week), 1))
```

```text title="Output"
56.9
```

The array is needed because `reindex` returns a Series with other row labels than `future_rows`, and pandas matches rows by label.

</details>

### All four folds

Now the same steps in a loop. Nothing in it is new.

```python
from sklearn.metrics import mean_absolute_error

average_errors = []
last_week_errors = []

for past, future in all_folds:
    past_rows = train.iloc[past]
    averages = past_rows.groupby(["hr", "workingday"], as_index=False)["cnt"].mean()
    averages = averages.rename(columns={"cnt": "average_guess"})
    future_rows = train.iloc[future].merge(averages, on=["hr", "workingday"], how="left")

    week_before = future_rows["time"] - pd.Timedelta(days=7)
    last_week = rentals_at.reindex(week_before).to_numpy()
    last_week = np.where(np.isnan(last_week), future_rows["average_guess"], last_week)

    average_errors.append(mean_absolute_error(future_rows["cnt"], future_rows["average_guess"]))
    last_week_errors.append(mean_absolute_error(future_rows["cnt"], last_week))

results = {
    "Average for hour and kind of day": np.mean(average_errors),
    "Same hour last week": np.mean(last_week_errors),
}
for name, error in results.items():
    print(f"{name}: {error:.1f}")
```

```text title="Output"
Average for hour and kind of day: 120.2
Same hour last week: 59.5
```

"Same hour last week" is a strong baseline, because it follows the season and the growth on its own. Many forecasting projects never compare against something this simple.

It only works if you predict at most one week ahead. Your model below does not use last week's numbers, so you could ask it about any day for which you have a weather forecast.

More in the Pocket ML time series sheet: [baselines first](https://pocket-ml.vercel.app/#/timeseries/baselines-first).

---

## Day 5: Features from the clock

For a linear model, `hr` as a plain number is a problem. It says that 23 and 0 are far apart, while they are neighbours. The same goes for December and January.

The fix is to put the hours on a circle. Each hour gets two numbers, its sine and its cosine.

```python
hours = np.arange(24)
hour_sin = np.sin(2 * np.pi * hours / 24)
hour_cos = np.cos(2 * np.pi * hours / 24)

plt.figure(figsize=(4.8, 4.8))
plt.scatter(hour_sin, hour_cos)
for hour in hours:
    plt.annotate(str(hour), (hour_sin[hour], hour_cos[hour]), xytext=(5, 5), textcoords="offset points")
plt.title("The hours on a circle")
plt.xlabel("sine")
plt.ylabel("cosine")
plt.margins(0.15)
plt.show()
```

![The 24 hours placed on a circle like a clock. 23 sits next to 0](../assets/figures/p05-clock.png)

Now 23 and 0 are next to each other.

### Task 5.1: A function for the features

Write `make_features(rows)`. It takes a table such as `train` and returns a new DataFrame with:

- `hr`, `weekday`, `workingday`, `holiday`, `mnth`, `weathersit`, `temp`, `hum`, `windspeed`
- `hour_sin`, `hour_cos`, `month_sin`, `month_cos`
- `days`, the number of days since 2011-01-01, so that a model can see the growth

<details markdown="1">
<summary>Hint</summary>

Start with `features = rows[[...]].copy()` for the first group. The month works like the hour, with 12 in place of 24. Subtracting two dates gives a length of time, and `.dt.days` turns that into a number.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
def make_features(rows):
    features = rows[["hr", "weekday", "workingday", "holiday", "mnth",
                     "weathersit", "temp", "hum", "windspeed"]].copy()
    features["hour_sin"] = np.sin(2 * np.pi * rows["hr"] / 24)
    features["hour_cos"] = np.cos(2 * np.pi * rows["hr"] / 24)
    features["month_sin"] = np.sin(2 * np.pi * rows["mnth"] / 12)
    features["month_cos"] = np.cos(2 * np.pi * rows["mnth"] / 12)
    features["days"] = (rows["dteday"] - pd.Timestamp("2011-01-01")).dt.days
    return features
```

`atemp` is left out because it is almost the same as `temp`. `season` is left out because the month already says it.

</details>

Now build the features for the training rows:

```python
X_train = make_features(train)
y_train = train["cnt"]
print(X_train.shape)
```

```text title="Output"
(15211, 14)
```

From now on, every model is scored in the same way, so put that into a function:

```python
from sklearn.model_selection import cross_val_score


def evaluate(name, model):
    scores = cross_val_score(model, X_train, y_train, cv=folds,
                             scoring="neg_mean_absolute_error")
    results[name] = -scores.mean()
    print(f"{name}: {results[name]:.1f}  folds {(-scores).round(1)}")
```

`cv=folds` hands over your folds in time order. Without it, scikit-learn would cut the data into its own folds.

### Task 5.2: Linear regression

Use `evaluate` to score `LinearRegression`. How does it do against the baselines?

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.linear_model import LinearRegression

evaluate("Linear regression", LinearRegression())
```

```text title="Output"
Linear regression: 134.1  folds [124.  135.6 135.4 141.2]
```

It loses to both baselines. One smooth wave cannot draw two sharp peaks at 8 and 17, and a linear model cannot use a different curve for working days. A more complicated tool is not automatically a better one.

</details>

---

## Day 6: Gradient boosting

A random forest trains many trees side by side and averages them. Gradient boosting trains small trees one after another, and each new tree learns to correct the errors that are left.

1. Start with a simple guess, the average.
2. Work out the error for each row.
3. Train a small tree to predict these errors.
4. Add a part of its answer to the guess. The learning rate sets how big that part is.
5. Repeat from step 2 a few hundred times.

On data in tables, this is often the strongest kind of model.

```python
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

evaluate("Random forest", RandomForestRegressor(
    n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1))
evaluate("Gradient boosting", HistGradientBoostingRegressor(
    max_iter=300, learning_rate=0.1, random_state=42))
```

```text title="Output"
Random forest: 45.8  folds [47.1 47.5 47.9 40.6]
Gradient boosting: 47.3  folds [45.2 41.6 63.7 38.8]
```

"Hist" stands for histogram. The model first sorts each feature into at most 255 bins, which makes it very fast. `max_iter` is the number of trees.

### Task 6.1: A loss for counts

Rentals are counts. They are never negative, and busy hours vary more than quiet ones. `HistGradientBoostingRegressor` has the option `loss="poisson"` for such targets. Try it. Do predictions below zero disappear?

<details markdown="1">
<summary>Hint</summary>

To check for negative predictions, train both versions on the first rows of `train` and predict the last 1,000 rows.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
poisson_model = HistGradientBoostingRegressor(
    loss="poisson", max_iter=300, learning_rate=0.1, random_state=42)
evaluate("Gradient boosting, poisson", poisson_model)

normal_model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, random_state=42)

for name, model in [("normal loss", normal_model), ("poisson loss", poisson_model)]:
    model.fit(X_train.iloc[:-1000], y_train.iloc[:-1000])
    lowest = model.predict(X_train.iloc[-1000:]).min()
    print(f"Lowest prediction with {name}: {lowest:.1f}")
```

```text title="Output"
Gradient boosting, poisson: 49.9  folds [43.  38.3 75.8 42.5]
Lowest prediction with normal loss: -7.6
Lowest prediction with poisson loss: 6.3
```

With the Poisson loss the model multiplies effects instead of adding them, so it can never go below zero. The normal loss has no such limit, and whether it slips below zero on these rows depends on the version of scikit-learn. The Poisson loss also fits the way demand behaves: rain takes away a share of the riders, not a fixed number.

The average error did not improve, though. Look at the folds. Three are fine and the third is much worse than before, so one six-week period decides the result. This is why you print the folds and not only the mean.

</details>

### Task 6.2: Tune a little

Use `GridSearchCV` with `cv=folds` to try both losses (`"squared_error"` and `"poisson"`), learning rates of 0.03 and 0.1, and `max_leaf_nodes` of 15 and 31, which limits the size of each tree. Print the best settings and the error of the best model on each fold.

Later steps use `search`.

<details markdown="1">
<summary>Hint</summary>

After the search, `search.best_index_` is the row of the best settings, and `search.cv_results_["split0_test_score"]` holds the scores of all settings on the first fold.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(
    HistGradientBoostingRegressor(max_iter=300, random_state=42),
    {
        "loss": ["squared_error", "poisson"],
        "learning_rate": [0.03, 0.1],
        "max_leaf_nodes": [15, 31],
    },
    cv=folds,
    scoring="neg_mean_absolute_error",
)
search.fit(X_train, y_train)

results["Gradient boosting, tuned"] = -search.best_score_
print(search.best_params_)

best = search.best_index_
print("Folds:", [round(float(-search.cv_results_[f"split{n}_test_score"][best]), 1) for n in range(4)])
print()
print(pd.Series(results).sort_values().round(1))
```

```text title="Output"
{'learning_rate': 0.03, 'loss': 'poisson', 'max_leaf_nodes': 15}
Folds: [42.5, 39.9, 57.5, 41.7]

Gradient boosting, tuned             45.4
Random forest                        45.8
Gradient boosting                    47.3
Gradient boosting, poisson           49.9
Same hour last week                  59.5
Average for hour and kind of day    120.2
Linear regression                   134.1
dtype: float64
```

Small steps and small trees win. The third fold got better but is still the worst of the four. The tuned model beats "same hour last week" by a clear margin, which is the comparison that counts. The random forest is practically level with it. That happens often, and then you can choose by speed or by how easy a model is to explain.

</details>

---

## Day 7: Test on the last three months

### Task 7.1: The final score

Predict the test period with `search.best_estimator_`. Print the MAE of the model and of "same hour last week". Then plot one week of true and predicted values.

Later steps use `final_model`, `predictions` and `y_test`.

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.metrics import mean_absolute_error

X_test = make_features(test)
y_test = test["cnt"]
final_model = search.best_estimator_
predictions = final_model.predict(X_test)

week_before = test["time"] - pd.Timedelta(days=7)
last_week = pd.Series(rentals_at.reindex(week_before).to_numpy())
known = last_week.notna()

print("Average rentals per hour:", round(y_test.mean(), 1))
print("Model MAE:               ", round(mean_absolute_error(y_test, predictions), 1))
print("Same hour last week MAE: ", round(mean_absolute_error(y_test[known], last_week[known]), 1))

one_week = (test["time"] >= "2012-10-08") & (test["time"] < "2012-10-15")
plt.figure(figsize=(11, 4.5))
plt.plot(test["time"][one_week], y_test[one_week], label="True")
plt.plot(test["time"][one_week], predictions[one_week], label="Predicted")
plt.title("One week in October 2012")
plt.ylabel("Rentals per hour")
plt.legend()
plt.show()
```

![True and predicted rentals over one week. The predicted line follows both daily peaks](../assets/figures/p05-week.png)

```text title="Output"
Average rentals per hour: 219.2
Model MAE:                47.8
Same hour last week MAE:  70.6
```

The model knows the double peak of working days and the single hump of the weekend. Monday 8 October was Columbus Day, a holiday on which some people work and others do not. The true line shows a bit of both shapes, and the model gets that day wrong.

</details>

### Task 7.2: When is it wrong?

Find the days with the largest average error, and compare the MAE of working days and other days.

Later steps use `errors`, a table with one row per test hour that has the columns `hr` and `absolute` (the size of the error).

<details markdown="1">
<summary>Solution</summary>

```python
errors = test[["dteday", "hr", "workingday", "holiday", "weathersit", "cnt"]].copy()
errors["error"] = predictions - y_test
errors["absolute"] = errors["error"].abs()

print(errors.groupby("workingday")["absolute"].mean().round(1))
print()
worst = errors.groupby("dteday").agg(
    absolute=("absolute", "mean"), error=("error", "mean"),
    hours=("hr", "count"), rentals=("cnt", "sum"),
)
print(worst.sort_values("absolute", ascending=False).head(6).round(1))
```

```text title="Output"
workingday
0    51.9
1    45.8
Name: absolute, dtype: float64

            absolute  error  hours  rentals
dteday
2012-11-23     109.0   69.6     24     3910
2012-10-02      97.4  -32.8     24     4639
2012-10-30      97.4   84.4     11     1096
2012-12-25      97.2   97.2     23     1013
2012-12-24      87.5   87.5     23      920
2012-12-08      86.7  -79.5     24     5582
```

Look up the dates. On 30 October 2012 the city was recovering from Hurricane Sandy, the service had been closed, and only 11 hours are in the data. 23 November is the day after Thanksgiving, and 24 and 25 December are Christmas. The model has seen such days once in training, or never. For 2 October and 8 December there is no obvious reason, and it is fine to say so.

You cannot fix this with more trees. The model needs to be told, for example with a feature for "the day after a holiday", or a person has to step in.

</details>

### Task 7.3: Errors by hour

Plot the MAE for each hour of the day. Is the model worse in the peaks?

<details markdown="1">
<summary>Solution</summary>

```python
by_hour_error = errors.groupby("hr")["absolute"].mean()

plt.figure(figsize=(9, 4))
plt.bar(by_hour_error.index, by_hour_error.values)
plt.title("Average error by hour")
plt.xlabel("Hour of the day")
plt.ylabel("MAE (rentals)")
plt.show()
```

![Bar chart of the error by hour, highest in the morning and evening peaks](../assets/figures/p05-error-hours.png)

Yes, in absolute numbers. An error of 60 bikes in an hour with 500 rentals is smaller, in relation, than an error of 5 bikes at night. Which one matters depends on what you use it for. For moving bikes around, the peaks matter.

</details>

---

## Day 8: What a random split would have told you

### Task 8.1: Do it wrong on purpose

Score the final model on the training data with ordinary shuffled 5-fold cross-validation, `KFold(5, shuffle=True, random_state=42)`. Compare it with the result from the time-ordered folds.

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score

shuffled = -cross_val_score(
    clone(final_model), X_train, y_train,
    cv=KFold(5, shuffle=True, random_state=42),
    scoring="neg_mean_absolute_error",
).mean()

print("Shuffled folds:    ", round(shuffled, 1))
print("Time-ordered folds:", round(-search.best_score_, 1))
print("Real test period:  ", round(mean_absolute_error(y_test, predictions), 1))
```

```text title="Output"
Shuffled folds:     26.3
Time-ordered folds: 45.4
Real test period:   47.8
```

The shuffled score promises an error far below what you got in the test period. If you had reported it, the company would have been disappointed in October. The time-ordered folds were much closer to the truth.

`clone` makes a fresh copy of the model with the same settings and nothing learned.

</details>

---

## Common mistakes

| Mistake | What goes wrong |
|---|---|
| Shuffling data that has a time order | The score is far too good |
| Using `casual` or `registered` | The model is handed the answer |
| Using `shift(24)` for "same hour yesterday" | Hours are missing, so 24 rows up can be another hour. Look values up by time |
| Comparing only against the overall mean | Everything looks like a success |
| Forgetting that weather must be forecast | In real use you only have a forecast, so errors will be larger |

## Check yourself

<details markdown="1">
<summary>Why does a random split give a score that is too good here?</summary>

The hours before and after a test hour are in the training data. The model fills in a gap instead of predicting the future.

</details>

<details markdown="1">
<summary>Why does the hour need two columns, sine and cosine?</summary>

With the sine alone, two different hours can have the same value, for example 3:00 and 9:00. The pair is different for each hour.

</details>

<details markdown="1">
<summary>Does gradient boosting need the sine and cosine?</summary>

Not really. Trees can cut `hr` anywhere, so the plain number is enough. The circle helps linear models, neural networks and kNN.

</details>

<details markdown="1">
<summary>What is the difference between a random forest and gradient boosting?</summary>

A forest trains its trees independently and averages them. Boosting trains them one after another, and each corrects what the earlier ones got wrong.

</details>

<details markdown="1">
<summary>Can the model predict growth beyond what it saw?</summary>

No. The leaves of a tree hold values learned from training rows, so the tree cannot continue a trend upwards. Train it again regularly with fresh data.

</details>

## Limits of this model

- It uses the true weather of the hour. A real forecast would add its own error.
- Two years contain each holiday only twice.
- It predicts the whole city. Moving bikes needs a forecast per station.
- The data counts rentals, not wishes. If a station was empty, people who wanted a bike are missing from the data.

## Checklist

- [ ] I found the columns that add up to the target
- [ ] I noticed that hours are missing
- [ ] I split by time and used `TimeSeriesSplit`
- [ ] I compared against "same hour last week"
- [ ] I put the hour on a circle and know when that helps
- [ ] I can explain gradient boosting in a few sentences
- [ ] I found the days with the largest errors and looked up what happened
- [ ] I saw how much a shuffled split flatters the model

## Try more

- Add the rentals of the same hour one week ago as a feature. Look the value up by time. How much does the error drop?
- Predict `casual` and `registered` separately and add them up. The two groups behave very differently.
- Continue with [Demand Forecasting](https://pocket-ml.vercel.app/#/forecast) in Pocket ML, which forecasts daily sales with a range around the prediction.

## Data and sources

Bike Sharing. Fanaee-T, H. (2013), UCI Machine Learning Repository, [doi.org/10.24432/C5W894](https://doi.org/10.24432/C5W894). Licence: CC BY 4.0. The trip data is from Capital Bikeshare. The copy in this repo is unchanged.

Pocket ML sheets for this project: [Time Series](https://pocket-ml.vercel.app/#/timeseries), [date and time features](https://pocket-ml.vercel.app/#/features/date-time-features), [boosting](https://pocket-ml.vercel.app/#/boosting).

Next: [Project 6, credit risk](06-credit-risk.md)

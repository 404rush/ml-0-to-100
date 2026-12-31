---
title: "Project 1: California housing"
description: Predict house values from census data and learn the full regression workflow, from loading the data to a saved model.
---

# Project 1: California housing prices

[Open in Colab](https://colab.research.google.com/github/404rush/ml-0-to-100/blob/main/notebooks/01-california-housing.ipynb) · [Starter notebook](https://github.com/404rush/ml-0-to-100/blob/main/notebooks/01-california-housing.ipynb) · [Solution notebook](https://github.com/404rush/ml-0-to-100/blob/main/solutions/01-california-housing.ipynb) · [Solution as .py](https://github.com/404rush/ml-0-to-100/blob/main/solutions/01-california-housing.py)

| | |
|---|---|
| You build | A model that predicts the median house value of a California neighbourhood |
| You learn | Regression, preprocessing, pipelines, cross-validation, tuning, saving a model |
| Data | California Housing, 20,640 areas from the 1990 US census |
| Time | 7 to 10 days, about an hour a day |
| Before this | [Project 0](00-penguins.md). If you skipped it, look at [its Days 5 and 6](00-penguins.md#day-5-numbers-in-bulk-with-numpy) |

This is a regression problem, because the answer is a number. Each row describes a census block group, which is an area of roughly 600 to 3,000 people. So the model says something about areas, and it cannot price one particular house. The data is from 1990, so the values have nothing to do with prices today.

You will follow the same order in every later project:

1. Load the data and look at it.
2. Split off a test set and leave it alone.
3. Explore the training data.
4. Set a baseline.
5. Train models and compare them with cross-validation.
6. Improve the best one.
7. Open the test set once, at the end.

---

## Day 1: Load and inspect

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing(as_frame=True)
df = housing.frame

print(df.shape)
print(df.head().round(2))
```

```text title="Output"
(20640, 9)
   MedInc  HouseAge  AveRooms  AveBedrms  Population  AveOccup  Latitude  \
0    8.33      41.0      6.98       1.02       322.0      2.56     37.88
1    8.30      21.0      6.24       0.97      2401.0      2.11     37.86
2    7.26      52.0      8.29       1.07       496.0      2.80     37.85
3    5.64      52.0      5.82       1.07       558.0      2.55     37.85
4    3.85      52.0      6.28       1.08       565.0      2.18     37.85

   Longitude  MedHouseVal
0    -122.23         4.53
1    -122.22         3.58
2    -122.24         3.52
3    -122.25         3.41
4    -122.25         3.42
```

scikit-learn downloads this dataset the first time and keeps a copy on your computer. `as_frame=True` asks for a pandas DataFrame.

If the download fails with an error such as `HTTPError 403`, load the copy from this repo and carry on:

<!-- skip -->
```python
DATA = "https://raw.githubusercontent.com/404rush/ml-0-to-100/main/data/"
df = pd.read_csv(DATA + "california_housing.csv")
```

| Column | Meaning |
|---|---|
| `MedInc` | Median income in the area, in units of about $10,000 |
| `HouseAge` | Median age of the houses, in years |
| `AveRooms` | Average rooms per household |
| `AveBedrms` | Average bedrooms per household |
| `Population` | People living in the area |
| `AveOccup` | Average number of people per household |
| `Latitude`, `Longitude` | Position on the map |
| `MedHouseVal` | Target: median house value in units of $100,000 |

A `MedHouseVal` of 2.0 means $200,000.

### Task 1.1: Know your table

Print the number of rows, the number of missing values in the whole table, the number of duplicate rows, and a summary of every column.

<details markdown="1">
<summary>Hint</summary>

`df.isna().sum().sum()` adds up the missing values of all columns. `df.duplicated().sum()` counts repeated rows. `df.describe()` gives the summary.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
print("Rows:", len(df))
print("Missing values:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print(df.describe().round(2).T[["mean", "min", "50%", "max"]])
```

```text title="Output"
Rows: 20640
Missing values: 0
Duplicate rows: 0
                mean     min      50%       max
MedInc          3.87    0.50     3.53     15.00
HouseAge       28.64    1.00    29.00     52.00
AveRooms        5.43    0.85     5.23    141.91
AveBedrms       1.10    0.33     1.05     34.07
Population   1425.48    3.00  1166.00  35682.00
AveOccup        3.07    0.69     2.82   1243.33
Latitude       35.63   32.54    34.26     41.95
Longitude    -119.57 -124.35  -118.49   -114.31
MedHouseVal     2.07    0.15     1.80      5.00
```

`.T` turns the table on its side, so each column of the data becomes a row. `50%` is the median, the middle value.

Look at `AveOccup`. The median is about 3 people per household and the maximum is more than 1,200. `AveRooms` goes up to 141. Such areas probably hold a prison, a hotel or empty holiday homes. They are strange but they are real, so leave them in and keep them in mind.

</details>

---

## Day 2: Split first, explore after

The test set stands for areas the model has never seen. If you study it while making decisions, your decisions start to fit it, and the final score comes out too good. So split before exploring.

```python
from sklearn.model_selection import train_test_split

X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training:", X_train.shape)
print("Test:", X_test.shape)
```

```text title="Output"
Training: (16512, 8)
Test: (4128, 8)
```

`X` holds the features and `y` holds the target. From now until Day 8 you only touch the training part.

Information from the test set reaching the model in any way is called data leakage. [The basics page](../theory/ml-basics.md#data-leakage) has more examples.

### Task 2.1: Plot the target

Draw a histogram of `y_train` with 50 bars. What looks odd on the right side?

<details markdown="1">
<summary>Hint</summary>

`sns.histplot(y_train, bins=50)`

</details>

<details markdown="1">
<summary>Solution</summary>

```python
plt.figure(figsize=(8, 4.5))
sns.histplot(y_train, bins=50)
plt.title("Median house value in the training areas")
plt.xlabel("Value (units of $100,000)")
plt.ylabel("Number of areas")
plt.show()

print("Highest value:", y_train.max())
print("Areas at the highest value:", (y_train == y_train.max()).sum())
```

![Histogram of house values. A tall bar stands alone at the right edge](../assets/figures/p01-target.png)

```text title="Output"
Highest value: 5.00001
Areas at the highest value: 786
```

A tall bar sits at the right edge. The census capped the value, so every area above $500,000 was recorded as 5.00001. The model cannot learn the difference between a $510,000 area and a $2 million area, because the data does not have it.

</details>

### Task 2.2: Income against value

Draw a scatter plot of `MedInc` and the house value. Use `alpha=0.2` so that overlapping dots stay visible. Describe the pattern in one sentence.

<details markdown="1">
<summary>Solution</summary>

```python
plt.figure(figsize=(8, 5))
sns.scatterplot(x=X_train["MedInc"], y=y_train, alpha=0.2, s=12)
plt.title("Income and house value")
plt.xlabel("Median income (about $10,000)")
plt.ylabel("House value ($100,000)")
plt.show()
```

![Scatter plot. House value rises with income, and a flat line of dots sits at the cap](../assets/figures/p01-income.png)

Areas with higher income tend to have higher house values. The flat line at the top is the cap again.

The two move together, which is called correlation. That does not prove that income causes the value. Rich people may simply choose expensive areas.

</details>

### Task 2.3: Draw a map

`Longitude` and `Latitude` are a position. Plot them as x and y, and colour each dot by the house value.

<details markdown="1">
<summary>Hint</summary>

`plt.scatter` takes a colour value for each dot in `c=` and a colour scale in `cmap=`. Add `plt.colorbar()` for the legend.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
plt.figure(figsize=(8, 7))
plt.scatter(X_train["Longitude"], X_train["Latitude"], c=y_train, cmap="viridis", s=5)
plt.colorbar(label="House value ($100,000)")
plt.title("House value by location")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.show()
```

![Map of California made of dots. The coast near San Francisco and Los Angeles is the most expensive](../assets/figures/p01-map.png)

The shape of California appears. The expensive areas lie along the coast, around San Francisco and Los Angeles. So location matters, but not as a straight line: going west makes prices rise in one place and does nothing in another. Remember this on Day 6.

</details>

### Correlations in one picture

```python
train = X_train.copy()
train["MedHouseVal"] = y_train

plt.figure(figsize=(9, 7))
sns.heatmap(train.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlations in the training data")
plt.show()
```

![Heatmap of correlations between all columns](../assets/figures/p01-correlation.png)

A correlation runs from -1 to 1. Close to 1 means both go up together, close to -1 means one goes up while the other goes down, and close to 0 means no straight-line relation. Income has the strongest link with the target. A value near 0 can still hide a curved relation, as the map showed for location.

More charts: [which chart to use](https://pocket-ml.vercel.app/#/plots/which-chart) and [heatmaps](https://pocket-ml.vercel.app/#/plots/heatmaps) in Pocket ML.

---

## Day 3: A baseline and the metrics

You need numbers that say how wrong a model is. This project uses three.

| Metric | What it tells you | Better |
|---|---|---|
| MAE, mean absolute error | The average size of the error | Lower |
| RMSE, root mean squared error | Like MAE, but big errors count more | Lower |
| R² (R-squared) | How much better than always guessing the mean. 1 is perfect, 0 is no better than the mean, and it can be negative | Higher |

MAE and RMSE use the unit of the target. An MAE of 0.5 is an average error of $50,000. A worked example with real numbers is on the [metrics page](../theory/metrics.md#regression).

### Cross-validation

You cannot use the test set to compare models, and a score on the training rows is too kind. Cross-validation solves this inside the training data:

1. Cut the training data into five equal parts, called folds.
2. Train on four parts and score on the fifth.
3. Repeat until each part has been the scoring part once.
4. Average the five scores.

The next function does that for any model and stores the result, so you can compare models later.

```python
from sklearn.model_selection import cross_validate

results = {}


def evaluate(name, model, features):
    scores = cross_validate(
        model,
        features,
        y_train,
        cv=5,
        scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"),
        n_jobs=-1,
    )
    results[name] = {
        "MAE": -scores["test_neg_mean_absolute_error"].mean(),
        "RMSE": -scores["test_neg_root_mean_squared_error"].mean(),
        "R2": scores["test_r2"].mean(),
    }
    row = results[name]
    print(f"{name}: MAE {row['MAE']:.3f}, RMSE {row['RMSE']:.3f}, R2 {row['R2']:.3f}")
```

- `cv=5` asks for five folds.
- The scoring names start with `neg_` because scikit-learn always treats a higher score as better, so it turns errors into negative numbers. The minus sign in front turns them back.
- `n_jobs=-1` uses all processor cores.

### Task 3.1: The baseline

`DummyRegressor(strategy="mean")` ignores the features and always predicts the average training value. Evaluate it under the name `"Baseline"`. What is its average error in dollars?

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.dummy import DummyRegressor

evaluate("Baseline", DummyRegressor(strategy="mean"), X_train)
print(f"Average error: ${results['Baseline']['MAE'] * 100_000:,.0f}")
```

```text title="Output"
Baseline: MAE 0.914, RMSE 1.156, R2 -0.000
Average error: $91,395
```

R² is about 0, as expected from a model that always guesses the mean. Every real model must do better than this.

</details>

---

## Day 4: Linear regression in a pipeline

Linear regression gives each feature a weight, multiplies, and adds everything up:

$$
\text{value} = w_1 \cdot \text{MedInc} + w_2 \cdot \text{HouseAge} + \dots + b
$$

Training finds the weights that make the squared error as small as possible.

Before the model, you usually need two preparation steps. An imputer fills missing values, and a scaler brings all features to a similar range. `StandardScaler` subtracts the mean and divides by the standard deviation, so each feature ends up around 0.

Both steps learn numbers from the data (the median, the mean, the standard deviation). They must learn them from training rows only. A pipeline takes care of that: it chains the steps and the model into one object.

```python
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

linear_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LinearRegression(),
)

evaluate("Linear regression", linear_model, X_train)
```

```text title="Output"
Linear regression: MAE 0.529, RMSE 0.721, R2 0.611
```

This dataset has no missing values, so the imputer has nothing to do today. It is there because the next batch of data may have some.

Inside cross-validation, the pipeline refits the imputer and the scaler for each fold. If you scaled the whole table first, the scoring fold would have leaked into the scaler.

### Task 4.1: Read the weights

Fit `linear_model` on the training data and print the weight of each feature, sorted. Which feature pushes the prediction up the most?

<details markdown="1">
<summary>Hint</summary>

After fitting, the model is the last step of the pipeline: `linear_model[-1]`. Its weights are in `.coef_`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
linear_model.fit(X_train, y_train)

weights = pd.Series(linear_model[-1].coef_, index=X_train.columns)
print(weights.sort_values().round(3))
```

```text title="Output"
Latitude     -0.897
Longitude    -0.870
AveRooms     -0.294
AveOccup     -0.041
Population   -0.002
HouseAge      0.123
AveBedrms     0.339
MedInc        0.854
dtype: float64
```

The features are scaled, so the weights can be compared. One step up in income (one standard deviation) raises the prediction by about 0.85, which is $85,000. Latitude and longitude have large negative weights: going north or east lowers the value.

`AveBedrms` is positive and `AveRooms` is negative, which seems backwards. The two columns carry almost the same information, and then a linear model can split the credit between them in odd ways. Do not read a story into a single weight.

</details>

---

## Day 5: How a model learns

This day is about the idea of learning. The code uses a toy example and does not change your housing model.

A loss function turns "how wrong" into one number. Linear regression uses the mean squared error:

$$
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2
$$

Here $y_i$ is a true value and $\hat{y}_i$ is the prediction for it. Training means looking for the weights with the lowest loss.

Gradient descent is one way to search. The gradient tells you which direction makes the loss grow, so you take a small step in the other direction, again and again:

$$
\text{new weight} = \text{old weight} - \text{learning rate} \times \text{gradient}
$$

```python
x_toy = np.array([1, 2, 3, 4, 5], dtype=float)
y_toy = np.array([3, 5, 7, 9, 11], dtype=float)  # exactly y = 2x + 1

weight = 0.0
bias = 0.0
learning_rate = 0.05

for step in range(1, 1001):
    error = (weight * x_toy + bias) - y_toy
    weight = weight - learning_rate * 2 * (error * x_toy).mean()
    bias = bias - learning_rate * 2 * error.mean()

    if step in (1, 10, 100, 1000):
        loss = ((weight * x_toy + bias - y_toy) ** 2).mean()
        print(f"step {step:4d}  loss {loss:9.5f}  weight {weight:.3f}  bias {bias:.3f}")
```

```text title="Output"
step    1  loss   1.94000  weight 2.500  bias 0.700
step   10  loss   0.02221  weight 2.097  bias 0.651
step  100  loss   0.00103  weight 2.021  bias 0.925
step 1000  loss   0.00000  weight 2.000  bias 1.000
```

The weight moves to 2 and the bias to 1, which is the rule that made the data. The two update lines are the gradient of the mean squared error, worked out by hand.

scikit-learn's `LinearRegression` solves the same problem with direct algebra, without steps. Neural networks cannot do that, so they use gradient descent. You will meet it again in Project 4.

### Task 5.1: Break it

Run the loop again with `learning_rate = 0.1` for 50 steps and print the weight. Explain what happens.

<details markdown="1">
<summary>Solution</summary>

```python
weight = 0.0
bias = 0.0

for step in range(50):
    error = (weight * x_toy + bias) - y_toy
    weight = weight - 0.1 * 2 * (error * x_toy).mean()
    bias = bias - 0.1 * 2 * error.mean()

print("Weight after 50 steps:", weight)
```

```text title="Output"
Weight after 50 steps: -12612994.482102353
```

The steps are too big. Each one jumps over the lowest point and lands further away than before, so the weight explodes. With a tiny learning rate such as 0.0001 the opposite happens: it moves in the right direction but needs far more steps.

</details>

The full version with several features is in [gradient descent from scratch](https://pocket-ml.vercel.app/#/math/gradient-descent-from-scratch).

---

## Day 6: Trees and forests

A decision tree splits the data with yes or no questions, like the penguin tree. For regression, each end box (a leaf) predicts the average value of its training rows. A tree can ask "is it on the coast?" and then ask something different on each side, which a straight line cannot do.

```python
from sklearn.tree import DecisionTreeRegressor

full_tree = DecisionTreeRegressor(random_state=42)
evaluate("Full tree", full_tree, X_train)

full_tree.fit(X_train, y_train)
train_rmse = np.sqrt(((full_tree.predict(X_train) - y_train) ** 2).mean())
print("RMSE on its own training rows:", round(float(train_rmse), 3))
```

```text title="Output"
Full tree: MAE 0.464, RMSE 0.724, R2 0.607
RMSE on its own training rows: 0.0
```

On its own training rows the tree makes no error at all. In cross-validation it is off by a lot. It grew until almost every area had its own leaf, so it memorised the answers, noise included. This is overfitting: much better on known rows than on new ones. The opposite, a model too simple to catch the pattern, is underfitting.

Trees do not need scaling, because a question like "is income above 3?" works the same in any unit. That is why there is no pipeline here.

### Task 6.1: Limit the tree

Evaluate a tree with `max_depth=8` under the name `"Small tree"`. Is it better than the full tree in cross-validation?

<details markdown="1">
<summary>Solution</summary>

```python
small_tree = DecisionTreeRegressor(max_depth=8, random_state=42)
evaluate("Small tree", small_tree, X_train)
```

```text title="Output"
Small tree: MAE 0.438, RMSE 0.637, R2 0.696
```

Yes. The small tree is worse on the training rows and better on new ones, which is what counts.

</details>

### Random forest

A random forest trains many trees. Each tree gets a random sample of the rows, so each makes different mistakes. The forest averages their predictions and many of the mistakes cancel out.

```python
from sklearn.ensemble import RandomForestRegressor

forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=-1)
evaluate("Random forest", forest, X_train)
```

```text title="Output"
Random forest: MAE 0.333, RMSE 0.511, R2 0.805
```

- `n_estimators=100` is the number of trees.
- `min_samples_leaf=2` stops a leaf from holding a single row.

This one can take a minute. It trains 100 trees five times.

### Task 6.2: Compare everything so far

Turn `results` into a table sorted by RMSE.

<details markdown="1">
<summary>Hint</summary>

`pd.DataFrame(results)` has models as columns. `.T` turns it around.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
print(pd.DataFrame(results).T.sort_values("RMSE").round(3))
```

```text title="Output"
                     MAE   RMSE     R2
Random forest      0.333  0.511  0.805
Small tree         0.438  0.637  0.696
Linear regression  0.529  0.721  0.611
Full tree          0.464  0.724  0.607
Baseline           0.914  1.156 -0.000
```

The forest wins clearly. Compared with linear regression it cuts the average error from about $53,000 to about $33,000.

</details>

---

## Day 7: Make it better

### New features

Feature engineering means building new columns that make the pattern easier to find. The number of bedrooms means little alone, but the share of rooms that are bedrooms hints at small flats or big houses.

```python
def add_features(table):
    table = table.copy()
    table["BedroomShare"] = table["AveBedrms"] / table["AveRooms"]
    table["RoomsPerPerson"] = table["AveRooms"] / table["AveOccup"]
    return table


X_train_more = add_features(X_train)
evaluate("Random forest, new features", forest, X_train_more)
```

```text title="Output"
Random forest, new features: MAE 0.334, RMSE 0.512, R2 0.804
```

Each new value uses only numbers from its own row, so nothing leaks between training and test.

Compare with the earlier forest. The change is tiny. A forest can already work out such ratios by itself with several questions in a row. New features help more with simpler models, and there is no promise that they help at all.

### Task 7.1: Do the new features help linear regression?

<details markdown="1">
<summary>Solution</summary>

```python
evaluate("Linear regression, new features", linear_model, X_train_more)
```

```text title="Output"
Linear regression, new features: MAE 0.485, RMSE 0.682, R2 0.651
```

Here the improvement is larger. A linear model cannot divide one column by another, so handing it the ratio gives it something new.

</details>

### Tune with a grid search

Settings that you choose before training, like `max_depth`, are called hyperparameters. A grid search tries every combination in a list and scores each one with cross-validation.

```python
from sklearn.model_selection import GridSearchCV

grid = {
    "max_depth": [6, 10, 15, None],
    "min_samples_leaf": [1, 5, 20],
}

search = GridSearchCV(
    DecisionTreeRegressor(random_state=42),
    grid,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)
search.fit(X_train, y_train)

print("Best settings:", search.best_params_)
print("Best RMSE:", round(-search.best_score_, 3))
```

```text title="Output"
Best settings: {'max_depth': 15, 'min_samples_leaf': 20}
Best RMSE: 0.607
```

The grid has 4 × 3 = 12 combinations, and five folds make 60 trainings. That is quick for one tree and slow for a forest, so grids grow expensive fast.

### Task 7.2: Tune the forest

Search over `max_features` with the values `0.4`, `0.6` and `1.0`, using the forest and `cv=3` to save time. `max_features` is the share of columns each split may look at. Store the search in `forest_search`.

<details markdown="1">
<summary>Solution</summary>

```python
forest_search = GridSearchCV(
    RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=42),
    {"max_features": [0.4, 0.6, 1.0]},
    cv=3,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)
forest_search.fit(X_train, y_train)

table = pd.DataFrame(forest_search.cv_results_)[["param_max_features", "mean_test_score"]]
table["mean_test_score"] = -table["mean_test_score"]
print(table.rename(columns={"mean_test_score": "RMSE"}).round(3))
```

```text title="Output"
   param_max_features   RMSE
0                 0.4  0.504
1                 0.6  0.504
2                 1.0  0.517
```

Letting each split see fewer columns makes the trees differ more from each other, and the average improves. After the search, `forest_search.best_estimator_` is a forest with the best setting, already trained on all training rows.

</details>

---

## Day 8: Open the test set

All decisions are made. Now, and only now, use the test set. You get one honest look. If you go back and tune after seeing this score, the test set turns into training data by the back door.

### Task 8.1: The final score

Use `forest_search.best_estimator_` to predict `X_test`. Print MAE, RMSE and R².

Later steps use `final_model` and `test_predictions`.

<details markdown="1">
<summary>Hint</summary>

The functions are `mean_absolute_error`, `root_mean_squared_error` and `r2_score` in `sklearn.metrics`. Each takes the true values first.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

final_model = forest_search.best_estimator_
test_predictions = final_model.predict(X_test)

print("MAE: ", round(mean_absolute_error(y_test, test_predictions), 3))
print("RMSE:", round(root_mean_squared_error(y_test, test_predictions), 3))
print("R2:  ", round(r2_score(y_test, test_predictions), 3))
```

```text title="Output"
MAE:  0.322
RMSE: 0.494
R2:   0.814
```

The test score is close to the cross-validation score, so the estimate from training was honest. Your numbers may differ in the last digit with another library version.

</details>

### Where is it wrong?

One number hides a lot. Plot the predictions against the true values.

```python
plt.figure(figsize=(6.5, 6))
plt.scatter(y_test, test_predictions, s=8, alpha=0.3)
plt.plot([0, 5], [0, 5], color="black", linewidth=1)
plt.title("Predicted and true values in the test set")
plt.xlabel("True value ($100,000)")
plt.ylabel("Predicted value ($100,000)")
plt.show()
```

![Predicted values against true values with a diagonal line. Expensive areas are often predicted too low](../assets/figures/p01-errors.png)

A perfect model would put every dot on the line. Below the line the prediction is too low.

### Task 8.2: Errors by price range

Split the test areas into four groups by true value and compute the MAE of each group. Where is the model worst?

<details markdown="1">
<summary>Hint</summary>

`pd.qcut(y_test, 4, labels=[...])` makes four groups of equal size.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
errors = pd.DataFrame({
    "group": pd.qcut(y_test, 4, labels=["cheapest", "low", "high", "most expensive"]),
    "true": y_test,
    "error": test_predictions - y_test,
})
errors["absolute_error"] = errors["error"].abs()

print(errors.groupby("group", observed=True)[["absolute_error", "error"]].mean().round(3))
```

```text title="Output"
                absolute_error  error
group
cheapest                 0.233  0.207
low                      0.234  0.132
high                     0.279  0.050
most expensive           0.544 -0.372
```

The model is worst on the most expensive areas, and there its mean error is negative, so it guesses too low. There are few such areas to learn from, and the cap at 5 hides how expensive some of them are.

</details>

---

## Day 9: What the model uses, and saving it

### Permutation importance

To see how much a feature matters, shuffle its values and measure how much worse the model gets. If nothing changes, the model did not need it.

```python
from sklearn.inspection import permutation_importance

importance = permutation_importance(
    final_model, X_test, y_test, n_repeats=5, random_state=42
)
ranking = pd.Series(importance.importances_mean, index=X_test.columns).sort_values()

plt.figure(figsize=(8, 4.5))
plt.barh(ranking.index, ranking.values)
plt.title("Drop in R² when a feature is shuffled")
plt.xlabel("Importance")
plt.show()
```

![Bar chart of feature importance. Latitude, longitude and income lead](../assets/figures/p01-importance.png)

Location and income carry most of the prediction. This describes the model. It does not prove that any feature causes the price.

You can also read `final_model.feature_importances_`. It is faster but is worked out on training rows, and it tends to favour columns with many different values. More in [feature importance](https://pocket-ml.vercel.app/#/sklearn/feature-importance-selection).

### Task 9.1: Save, load, predict

Save the final model with `joblib`, load it into a new variable, and predict the first test area. Print the prediction and the true value in dollars.

<details markdown="1">
<summary>Hint</summary>

`joblib.dump(model, "name.joblib")` saves and `joblib.load("name.joblib")` loads. `X_test.iloc[[0]]` keeps the first row as a table. With single brackets you get a plain list of values, and the model complains.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
import joblib

joblib.dump(final_model, "california_model.joblib", compress=3)
loaded_model = joblib.load("california_model.joblib")

first_area = X_test.iloc[[0]]
predicted = loaded_model.predict(first_area)[0]
actual = y_test.iloc[0]

print(f"Predicted: ${predicted * 100_000:,.0f}")
print(f"Actual:    ${actual * 100_000:,.0f}")
```

```text title="Output"
Predicted: $48,474
Actual:    $47,700
```

`compress=3` makes the file smaller. Load only model files that you made or that you trust. Opening a joblib file can run code hidden in it. In Colab, saved files disappear when the session ends, so download the file from the folder icon on the left.

</details>

---

## Common mistakes

| Mistake | What goes wrong |
|---|---|
| Scaling or filling gaps before the split | Test rows leak into training |
| Picking the model with the best test score | The final score is too good and you cannot trust it |
| Reporting the score on training rows | An overfitted model looks perfect |
| Comparing an MAE of 0.33 with an MAE of 33,000 | Different units. Here 0.33 means $33,000 |
| Reading weights or importances as causes | They describe the model, and the world may work differently |

## Check yourself

<details markdown="1">
<summary>Why is this regression and not classification?</summary>

The target is a number on a continuous scale. Classification predicts a category, such as a penguin species.

</details>

<details markdown="1">
<summary>Why split before exploring?</summary>

What you see while exploring shapes your choices. If test rows are part of it, the test score no longer shows how the model does on new data.

</details>

<details markdown="1">
<summary>What is the difference between MAE and RMSE?</summary>

Both measure the size of the error in the unit of the target. RMSE squares the errors first, so a few very large errors raise it much more.

</details>

<details markdown="1">
<summary>A model has RMSE 0.10 on training rows and 0.70 in cross-validation. What is happening?</summary>

Overfitting. It learned the training rows by heart. Try a simpler model, stronger limits such as `min_samples_leaf`, or more data.

</details>

<details markdown="1">
<summary>Why use a pipeline?</summary>

It learns the preparation steps from training rows only, repeats them the same way on new rows, and saves as one object.

</details>

<details markdown="1">
<summary>Does the test set need its own scaler?</summary>

No. It must use the numbers learned from the training set. New data in real use would be handled the same way.

</details>

## Limits of this model

- The data is from 1990. Do not use the predictions for anything about prices today.
- One row is an area, so the model cannot value one house.
- The cap at $500,000 hides the real value of the most expensive areas.
- Neighbours are similar, and a random split puts neighbours in both training and test. The score for a region with no training data would be worse.
- House values in 1990 carry the effects of past housing discrimination, and a model trained on them repeats those patterns.

## Checklist

- [ ] I split the data before exploring it
- [ ] I found the cap in the target
- [ ] I set a baseline and compared every model with it
- [ ] I can explain MAE, RMSE and R² in plain words
- [ ] I put preprocessing and model in one pipeline
- [ ] I saw a tree overfit and fixed it
- [ ] I compared models with cross-validation
- [ ] I tuned a model with a grid search
- [ ] I used the test set once
- [ ] I looked at where the model is wrong
- [ ] I saved the model and loaded it again

## Try more

- Remove the capped areas from the training data and see how the errors change.
- Try `HistGradientBoostingRegressor` from `sklearn.ensemble`. It is fast and often beats a forest. Project 5 explains it.
- Train without `Latitude` and `Longitude`. How much does location add?

## Data and sources

California Housing. Pace, R. Kelley and Ronald Barry, "Sparse Spatial Autoregressions", Statistics and Probability Letters, 33 (1997) 291-297. The table comes from the 1990 US census through the StatLib archive. See the [scikit-learn dataset page](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset).

Pocket ML sheets for this project: [ML Project Workflow](https://pocket-ml.vercel.app/#/workflow), [Scikit-learn](https://pocket-ml.vercel.app/#/sklearn), [Data Preprocessing](https://pocket-ml.vercel.app/#/preprocessing).

Next: [Project 2, customer churn](02-customer-churn.md)

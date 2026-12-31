---
title: "Project 8: Ames house prices"
description: Return to house prices with 80 messy columns, and learn regularisation, careful comparison and experiment notes.
---

# Project 8: Ames house prices

[Open in Colab](https://colab.research.google.com/github/404rush/ml-0-to-100/blob/main/notebooks/08-ames-houses.ipynb) · [Starter notebook](https://github.com/404rush/ml-0-to-100/blob/main/notebooks/08-ames-houses.ipynb) · [Solution notebook](https://github.com/404rush/ml-0-to-100/blob/main/solutions/08-ames-houses.ipynb) · [Solution as .py](https://github.com/404rush/ml-0-to-100/blob/main/solutions/08-ames-houses.py)

| | |
|---|---|
| You build | A model that predicts the sale price of single houses, and a written comparison of the models you tried |
| You learn | Missing values with a meaning, log targets, Ridge and Lasso, boosting with categories, residuals, experiment notes |
| Data | Ames Housing, 2,930 house sales in Ames, Iowa, from 2006 to 2010 |
| Time | 8 to 10 days, about an hour a day |
| Before this | [Project 1](01-california-housing.md), [Project 2](02-customer-churn.md) (encoding) and [Project 5](05-bike-rentals.md) (boosting) |

You did house prices in Project 1. That table was small and clean: 8 number columns and no gaps. This one is closer to what you get at work. It has 80 columns, half of them text, gaps everywhere and a few strange houses.

The bigger change is in how you work. You will try many ideas, so you need a fixed way to compare them and notes on what you did.

---

## Day 1: Load and find the gaps

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

URL = "https://jse.amstat.org/v19n3/decock/AmesHousing.txt"

houses = pd.read_csv(URL, sep="\t")
print(houses.shape)
print(houses[["Neighborhood", "Overall Qual", "Gr Liv Area", "Year Built", "SalePrice"]].head())
```

```text title="Output"
(2930, 82)
  Neighborhood  Overall Qual  Gr Liv Area  Year Built  SalePrice
0        NAmes             6         1656        1960     215000
1        NAmes             5          896        1961     105000
2        NAmes             6         1329        1958     172000
3        NAmes             7         2110        1968     244000
4      Gilbert             5         1629        1997     189900
```

The file comes straight from the journal that published it. If the download fails, open [the address](https://jse.amstat.org/v19n3/decock/AmesHousing.txt) in your browser, save the page as `AmesHousing.txt` next to your notebook, and use `URL = "AmesHousing.txt"`.

`Overall Qual` is a grade from 1 to 10 for material and finish. `Gr Liv Area` is the living area above ground in square feet. All 80 columns are explained in the [data documentation](https://jse.amstat.org/v19n3/decock/DataDocumentation.txt). Keep it open in another tab, since you will need it today.

### Task 1.1: The gaps

List the columns with missing values, sorted by how many are missing. Look up `Pool QC`, `Fireplace Qu` and `Garage Type` in the documentation. What does a missing value mean there?

<details markdown="1">
<summary>Solution</summary>

```python
missing = houses.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print(missing)
```

```text title="Output"
Pool QC           2917
Misc Feature      2824
Alley             2732
Fence             2358
Mas Vnr Type      1775
Fireplace Qu      1422
Lot Frontage       490
Garage Qual        159
Garage Cond        159
Garage Yr Blt      159
Garage Finish      159
Garage Type        157
Bsmt Exposure       83
BsmtFin Type 2      81
Bsmt Cond           80
Bsmt Qual           80
BsmtFin Type 1      80
Mas Vnr Area        23
Bsmt Full Bath       2
Bsmt Half Bath       2
BsmtFin SF 1         1
BsmtFin SF 2         1
Electrical           1
Total Bsmt SF        1
Bsmt Unf SF          1
Garage Area          1
Garage Cars          1
dtype: int64
```

The file writes `NA` for "no pool", "no fireplace" and "no garage", and pandas reads that as missing. So in most of these columns, a gap is an answer: the house does not have the thing.

If you dropped every column with many gaps, you would throw away whether a house has a fireplace. Only a few gaps are truly unknown, such as `Lot Frontage`, the length of street along the plot.

</details>

### Task 1.2: One impossible value

Look at `houses["Garage Yr Blt"].describe()`. What is wrong? Change the value to 2007.

<details markdown="1">
<summary>Solution</summary>

```python
print(houses["Garage Yr Blt"].max())
print(houses.loc[houses["Garage Yr Blt"] > 2010, ["Year Built", "Year Remod/Add", "Garage Yr Blt"]])

houses.loc[houses["Garage Yr Blt"] > 2010, "Garage Yr Blt"] = 2007
```

```text title="Output"
2207.0
      Year Built  Year Remod/Add  Garage Yr Blt
2260        2006            2007         2207.0
```

One garage was built in 2207. The house is from 2006 and was changed in 2007, so 2007 is almost certainly what was meant. `describe()` on every number column finds such typing errors in a minute.

</details>

---

## Day 2: Split, strange houses and the target

```python
from sklearn.model_selection import train_test_split

X = houses.drop(columns=["Order", "PID", "SalePrice"])
y = houses["SalePrice"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape)
```

```text title="Output"
(2344, 79) (586, 79)
```

`Order` and `PID` are only numbers for the row and the plot.

### Task 2.1: Area and price

Plot `Gr Liv Area` against the price in the training data. Which points do not fit? The documentation has a note about them.

<details markdown="1">
<summary>Solution</summary>

```python
plt.figure(figsize=(8, 5))
plt.scatter(X_train["Gr Liv Area"], y_train, s=10, alpha=0.4)
plt.axvline(4000, linestyle="--", color="grey")
plt.title("Living area and price")
plt.xlabel("Living area (square feet)")
plt.ylabel("Sale price ($)")
plt.show()

large = X_train["Gr Liv Area"] > 4000
print(X_train.loc[large, ["Gr Liv Area", "Sale Condition"]].assign(price=y_train[large]))
```

![Scatter plot. Price grows with area, and the two largest houses are far too cheap](../assets/figures/p08-area.png)

```text title="Output"
      Gr Liv Area Sale Condition   price
1498         5642        Partial  160000
1760         4476        Abnorml  745000
1767         4316         Normal  755000
2180         5095        Partial  183850
```

Four training houses are larger than 4,000 square feet. Two cost about $750,000 and fit the trend. The other two are the biggest of all and sold for very little. Their sale condition is "Partial". The documentation explains that such a home was not completed when it was last assessed, and that this mostly concerns new homes. So the recorded price probably does not stand for the finished house. The author of the data recommends removing all houses above 4,000 square feet.

</details>

Remove them from the training data. State this in your notes: from now on, the model is for houses up to 4,000 square feet. To be consistent, the test set gets the same rule. It is a rule about which houses the model is for, and it uses only the area, never the price or the error.

```python
X_train, y_train = X_train[X_train["Gr Liv Area"] <= 4000], y_train[X_train["Gr Liv Area"] <= 4000]
X_test, y_test = X_test[X_test["Gr Liv Area"] <= 4000], y_test[X_test["Gr Liv Area"] <= 4000]
print(X_train.shape, X_test.shape)

raw_train = X_train.copy()
raw_test = X_test.copy()
```

```text title="Output"
(2340, 79) (585, 79)
```

`raw_train` and `raw_test` are copies that nobody changes. With them you can run the next steps again without doing something twice to the same table.

Never remove a row just because your model gets it wrong. The score would improve, but only because you took the hard cases out.

### Task 2.2: The shape of the target

Draw the histogram of the price and of its logarithm next to each other.

<details markdown="1">
<summary>Solution</summary>

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(y_train, bins=50)
axes[0].set_title("Price")
axes[1].hist(np.log(y_train), bins=50)
axes[1].set_title("Logarithm of the price")
plt.show()
```

![Two histograms. Prices have a long tail to the right, the logarithm is nearly symmetric](../assets/figures/p08-target.png)

Prices have a long tail to the right. The logarithm pulls it in, and the shape becomes nearly symmetric.

</details>

The logarithm helps for a second reason. An error of $20,000 is large for a $60,000 house and small for a $600,000 one. In logarithms, being off by 10% counts the same for both. So train on `log(price)` and measure the RMSE there. For small values you can read it as a percentage: an RMSE of 0.12 is an error of about 12%.

---

## Day 3: One preparation for everything

There are three kinds of columns:

| Kind | Example | Treatment |
|---|---|---|
| Numbers | `Gr Liv Area` | Fill gaps with the median, scale |
| Grades with an order | `Kitchen Qual`: Po, Fa, TA, Gd, Ex | Turn into 1 to 5, and 0 for "does not have one" |
| Categories without an order | `Neighborhood` | Fill gaps with "None", one-hot encode |

### Task 3.1: Turn grades into numbers

These columns use the grades Po, Fa, TA, Gd, Ex (poor, fair, typical, good, excellent): `Exter Qual`, `Exter Cond`, `Bsmt Qual`, `Bsmt Cond`, `Heating QC`, `Kitchen Qual`, `Fireplace Qu`, `Garage Qual`, `Garage Cond`, `Pool QC`. Write a function `clean(table)` that returns a copy with these as numbers from 0 to 5. Also turn `MS SubClass` into text, since its numbers are codes for house types.

Then make the cleaned tables from the raw ones: `X_train = clean(raw_train)` and `X_test = clean(raw_test)`.

<details markdown="1">
<summary>Hint</summary>

A Series has `.map(dictionary)`. Values that are not in the dictionary become `NaN`, and then `.fillna(0)` turns them into 0.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
grades = {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
grade_columns = ["Exter Qual", "Exter Cond", "Bsmt Qual", "Bsmt Cond", "Heating QC",
                 "Kitchen Qual", "Fireplace Qu", "Garage Qual", "Garage Cond", "Pool QC"]


def clean(table):
    table = table.copy()
    for column in grade_columns:
        table[column] = table[column].map(grades).fillna(0).astype(int)
    table["MS SubClass"] = table["MS SubClass"].astype(str)
    return table


X_train = clean(raw_train)
X_test = clean(raw_test)
print(X_train["Kitchen Qual"].value_counts().sort_index())
```

```text title="Output"
Kitchen Qual
2      59
3    1224
4     911
5     146
Name: count, dtype: int64
```

This step learns nothing from the data, because the dictionary is fixed. So it can run before cross-validation without leaking.

</details>

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

number_columns = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
text_columns = [c for c in X_train.columns if c not in number_columns]


def make_prepare(numbers, texts):
    return ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
        ("texts", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="None"),
            OneHotEncoder(handle_unknown="ignore", min_frequency=10),
        ), texts),
    ])


prepare = make_prepare(number_columns, text_columns)
print(len(number_columns), "number columns,", len(text_columns), "text columns")
print("Columns after preparing:", prepare.fit_transform(X_train).shape[1])
```

```text title="Output"
45 number columns, 34 text columns
Columns after preparing: 249
```

`min_frequency=10` puts all categories with fewer than 10 houses into one shared column. A category with two houses teaches the model nothing reliable.

`SimpleImputer(strategy="constant", fill_value="None")` writes the word "None" into the gaps, which is right for "no garage" and "no fence".

---

## Day 4: A fixed way to compare

You will try about ten models. For a fair comparison, every one of them gets the same folds, the same metric and a line in the notes.

```python
from sklearn.model_selection import KFold, cross_val_score

folds = KFold(n_splits=5, shuffle=True, random_state=42)
notes = []


def try_model(name, model, features=None, comment=""):
    features = X_train if features is None else features
    scores = -cross_val_score(
        model, features, np.log(y_train), cv=folds,
        scoring="neg_root_mean_squared_error", n_jobs=-1,
    )
    notes.append({"name": name, "rmse": scores.mean(), "spread": scores.std(), "comment": comment})
    print(f"{name}: {scores.mean():.4f}  (folds {scores.min():.4f} to {scores.max():.4f})")
```

`KFold` with a fixed `random_state` cuts the data in the same way every time. The spread between the folds shows how much of a difference may be luck.

### Task 4.1: Three starting points

Try these and write a comment for each:

1. `DummyRegressor(strategy="mean")`
2. Linear regression with `Gr Liv Area` and `Overall Qual` only
3. Linear regression with all columns

<details markdown="1">
<summary>Hint</summary>

For the second one, build a new preparation: `make_prepare(["Gr Liv Area", "Overall Qual"], [])`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

try_model("Mean", DummyRegressor(strategy="mean"), comment="baseline")
try_model(
    "Linear, 2 columns",
    make_pipeline(make_prepare(["Gr Liv Area", "Overall Qual"], []), LinearRegression()),
    comment="area and quality only",
)
try_model("Linear, all columns", make_pipeline(prepare, LinearRegression()), comment="no limits on weights")
```

```text title="Output"
Mean: 0.3990  (folds 0.3841 to 0.4272)
Linear, 2 columns: 0.1966  (folds 0.1800 to 0.2298)
Linear, all columns: 0.1225  (folds 0.1099 to 0.1521)
```

Two columns already halve the error. All columns together do better again, with well over 200 weights to learn from about 1,900 houses per fold.

</details>

---

## Day 5: Ridge and Lasso

With many columns, linear regression can give huge weights to small groups of houses, just to fit their prices exactly. Regularisation stops that. It adds a price for large weights to the loss:

$$
\text{loss} = \text{squared errors} + \alpha \times \text{size of the weights}
$$

- Ridge uses the squared weights. It makes all of them smaller.
- Lasso uses the absolute weights. It pushes many of them to exactly 0, so it also chooses columns.

`alpha` sets how strict the rule is. With 0 you get plain linear regression, and with a huge value all weights go to 0. Scaling matters now, because the penalty compares weights of different columns.

### Task 5.1: Find a good alpha

Try Ridge with `alpha` of 0.1, 1, 10, 100 and 1000 in a loop. Collect the RMSE and draw it with a logarithmic x axis.

Later steps use the lists `alphas` and `errors`.

<details markdown="1">
<summary>Hint</summary>

`plt.xscale("log")`

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.linear_model import Ridge

alphas = [0.1, 1, 10, 100, 1000]
errors = []
for alpha in alphas:
    model = make_pipeline(prepare, Ridge(alpha=alpha))
    rmse = -cross_val_score(model, X_train, np.log(y_train), cv=folds,
                            scoring="neg_root_mean_squared_error").mean()
    errors.append(rmse)
    print(f"alpha {alpha:6}: {rmse:.4f}")

plt.figure(figsize=(7, 4))
plt.plot(alphas, errors, marker="o")
plt.xscale("log")
plt.title("Ridge: too free on the left, too strict on the right")
plt.xlabel("alpha")
plt.ylabel("RMSE of log price")
plt.show()
```

![A curve with its lowest point in the middle](../assets/figures/p08-ridge.png)

```text title="Output"
alpha    0.1: 0.1219
alpha      1: 0.1204
alpha     10: 0.1182
alpha    100: 0.1198
alpha   1000: 0.1334
```

The curve is a U. On the left the model overfits, on the right it underfits. You will see this shape whenever you tune how free a model is.

</details>

### Task 5.2: Lasso and the columns it keeps

Try the best Ridge and `Lasso(alpha=0.0005, max_iter=10000)` with `try_model`. Then fit the Lasso on the training data. How many weights are not 0, and which ones are largest?

Later steps use `best_alpha`.

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.linear_model import Lasso, Ridge

best_alpha = alphas[int(np.argmin(errors))]
ridge = make_pipeline(prepare, Ridge(alpha=best_alpha))
lasso = make_pipeline(prepare, Lasso(alpha=0.0005, max_iter=10000))

try_model("Ridge", ridge, comment=f"alpha={best_alpha}")
try_model("Lasso", lasso, comment="alpha=0.0005")

lasso.fit(X_train, np.log(y_train))
weights = pd.Series(lasso[-1].coef_, index=lasso[0].get_feature_names_out())
print("Weights kept:", (weights != 0).sum(), "of", len(weights))
print(weights[weights.abs().nlargest(8).index].round(3))
```

```text title="Output"
Ridge: 0.1182  (folds 0.1036 to 0.1489)
Lasso: 0.1181  (folds 0.1042 to 0.1508)
Weights kept: 105 of 249
texts__Functional_infrequent_sklearn   -0.150
numbers__Gr Liv Area                    0.124
texts__Sale Condition_Abnorml          -0.096
texts__MS Zoning_C (all)               -0.094
numbers__Overall Qual                   0.085
texts__Neighborhood_Crawfor             0.084
texts__Exterior 1st_AsbShng            -0.064
texts__Heating_infrequent_sklearn      -0.059
dtype: float64
```

Lasso sets more than half of the weights to 0 and is about as good as Ridge. A model with fewer columns is easier to explain and to look after.

Since the target is a logarithm, a weight is a relative change. A weight of 0.10 means about 10% more. For a number column that is the effect of one standard deviation, and for a category it is the effect of having it or not. Keep the two kinds apart when you compare weights.

</details>

---

## Day 6: Boosting and better features

`HistGradientBoostingRegressor` can use gaps and categories directly. It needs pandas columns of the type `category`.

```python
from sklearn.ensemble import HistGradientBoostingRegressor

train_categories = {}


def for_trees(table, learn=False):
    table = table.copy()
    for column in text_columns:
        filled = table[column].astype(object).where(table[column].notna(), "None")
        if learn:
            train_categories[column] = sorted(filled.unique())
        known = filled.where(filled.isin(train_categories[column]))
        table[column] = pd.Categorical(known, categories=train_categories[column])
    return table


X_train_trees = for_trees(X_train, learn=True)

boosting = HistGradientBoostingRegressor(
    max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
    categorical_features="from_dtype", random_state=42,
)
try_model("Boosting", boosting, X_train_trees, comment="categories direct")
```

```text title="Output"
Boosting: 0.1223  (folds 0.1052 to 0.1576)
```

You do not have to follow every line. The function remembers the categories of the training data. A category that only appears in the test data becomes a gap, which this model can handle.

### Task 6.1: Think like a buyer

Add these columns in a function `add_features(table)`:

- `Total SF`: basement area plus first and second floor
- `Bathrooms`: full baths, plus half of the half baths, including the basement
- `Age`: `Yr Sold` minus `Year Built`
- `Since Remodel`: `Yr Sold` minus `Year Remod/Add`

Try Ridge and boosting with the new columns.

Later steps use `ridge_more`, the pipeline with Ridge and the new columns.

<details markdown="1">
<summary>Hint</summary>

One house has gaps in the basement columns. Use `.fillna(0)` there. Ridge needs a new preparation, because the list of number columns has grown.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.linear_model import Ridge

new_columns = ["Total SF", "Bathrooms", "Age", "Since Remodel"]


def add_features(table):
    table = table.copy()
    table["Total SF"] = table["Total Bsmt SF"].fillna(0) + table["1st Flr SF"] + table["2nd Flr SF"]
    table["Bathrooms"] = (
        table["Full Bath"] + 0.5 * table["Half Bath"]
        + table["Bsmt Full Bath"].fillna(0) + 0.5 * table["Bsmt Half Bath"].fillna(0)
    )
    table["Age"] = table["Yr Sold"] - table["Year Built"]
    table["Since Remodel"] = table["Yr Sold"] - table["Year Remod/Add"]
    return table


prepare_more = make_prepare(number_columns + new_columns, text_columns)
ridge_more = make_pipeline(prepare_more, Ridge(alpha=best_alpha))

try_model("Ridge, new features", ridge_more, add_features(X_train), comment="4 new columns")
try_model("Boosting, new features", boosting, add_features(X_train_trees), comment="4 new columns")
```

```text title="Output"
Ridge, new features: 0.1182  (folds 0.1036 to 0.1488)
Boosting, new features: 0.1228  (folds 0.1051 to 0.1581)
```

No gain at all. For Ridge that makes sense: each new column is a sum or difference of columns it already had, and adding is exactly what a linear model does. Boosting could have gained, because a tree asks about one column at a time and a ready-made total saves it questions. With 400 trees it had already worked that out by itself.

A failed idea goes into the notes like any other. Otherwise you will try it again in a month.

</details>

### Task 6.2: Two models are better than one

Ridge and boosting make different mistakes. Average their predictions, using `cross_val_predict` with the same folds, and compute the RMSE.

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.model_selection import cross_val_predict

ridge_guess = cross_val_predict(ridge_more, add_features(X_train), np.log(y_train), cv=folds)
boosting_guess = cross_val_predict(boosting, add_features(X_train_trees), np.log(y_train), cv=folds)

for name, guess in [("Ridge", ridge_guess), ("Boosting", boosting_guess),
                    ("Average", (ridge_guess + boosting_guess) / 2)]:
    rmse = np.sqrt(((guess - np.log(y_train)) ** 2).mean())
    print(f"{name}: {rmse:.4f}")

average_rmse = np.sqrt((((ridge_guess + boosting_guess) / 2 - np.log(y_train)) ** 2).mean())
notes.append({"name": "Average of both", "rmse": average_rmse, "spread": np.nan,
              "comment": "ridge + boosting, new features"})
```

```text title="Output"
Ridge: 0.1192
Boosting: 0.1241
Average: 0.1164
```

The average beats both. This is called an ensemble, and a random forest works for the same reason: independent mistakes partly cancel out.

The numbers for the single models are a little higher than before because the RMSE is now computed once over all houses. Earlier it was computed for each fold and then averaged.

</details>

---

## Day 7: Read your notes and decide

### Task 7.1: The comparison

Print the notes sorted by RMSE. Choose a final model and give your reason in two or three sentences.

<details markdown="1">
<summary>Solution</summary>

```python
print(pd.DataFrame(notes).sort_values("rmse").round(4).to_string(index=False))
```

```text title="Output"
                  name   rmse  spread                        comment
       Average of both 0.1164     NaN ridge + boosting, new features
                 Lasso 0.1181  0.0171                   alpha=0.0005
   Ridge, new features 0.1182  0.0159                  4 new columns
                 Ridge 0.1182  0.0160                       alpha=10
              Boosting 0.1223  0.0183              categories direct
   Linear, all columns 0.1225  0.0153           no limits on weights
Boosting, new features 0.1228  0.0184                  4 new columns
     Linear, 2 columns 0.1966  0.0175          area and quality only
                  Mean 0.3990  0.0150                       baseline
```

A reasonable choice is the average of both. It has the lowest error, and running two models is no problem for a few thousand houses.

Ridge alone is just as defensible. Compare the differences with the spread between folds: the best models are closer to each other than the folds are. If somebody has to explain a price to a seller, a list of weights is worth more than the last bit of accuracy. Whatever you choose, write the reason next to it.

</details>

### What belongs in experiment notes

- What you changed, one thing at a time
- The score and its spread
- The version of the data and the rule for removed rows
- Library versions, because results can shift with them

```python
import sklearn

print("scikit-learn", sklearn.__version__)
print("Removed: houses above 4,000 square feet")
print("Folds: 5, shuffled, random_state=42")
```

```text title="Output"
scikit-learn 1.9.1
Removed: houses above 4,000 square feet
Folds: 5, shuffled, random_state=42
```

Once you have dozens of runs, a tool such as MLflow keeps these notes for you. See [experiment tracking](https://pocket-ml.vercel.app/#/mlops/experiment-tracking-with-mlflow).

---

## Day 8: Test and residuals

### Task 8.1: The final test

Train both models on the full training data and average them. Report the RMSE of the log price, and the average error in dollars and in percent. `np.exp` turns a log price back into dollars.

Later steps use `test_log` and `test_price`.

<details markdown="1">
<summary>Solution</summary>

```python
X_test_trees = for_trees(X_test)

ridge_more.fit(add_features(X_train), np.log(y_train))
boosting.fit(add_features(X_train_trees), np.log(y_train))

test_log = (ridge_more.predict(add_features(X_test)) + boosting.predict(add_features(X_test_trees))) / 2
test_price = np.exp(test_log)
off = (test_price - y_test).abs()

print("RMSE of log price: ", round(float(np.sqrt(((test_log - np.log(y_test)) ** 2).mean())), 4))
print("Average error:     ", f"${off.mean():,.0f}")
print("Median error in %: ", f"{(off / y_test).median():.1%}")
print("Within 10% of price:", f"{((off / y_test) < 0.10).mean():.0%}")
```

```text title="Output"
RMSE of log price:  0.093
Average error:      $12,202
Median error in %:  4.9%
Within 10% of price: 80%
```

For a person, "half of the predictions are within x percent" says much more than an RMSE of a logarithm. Keep both: one for comparing, one for explaining.

</details>

### Task 8.2: Residuals

A residual is the true value minus the prediction. Plot the residuals of the log price against the predicted price. Then print the five worst houses with their sale condition.

<details markdown="1">
<summary>Solution</summary>

```python
residuals = np.log(y_test) - test_log

plt.figure(figsize=(8, 4.5))
plt.scatter(test_price, residuals, s=10, alpha=0.5)
plt.axhline(0, color="black", linewidth=1)
plt.title("Residuals in the test set")
plt.xlabel("Predicted price ($)")
plt.ylabel("True minus predicted (log)")
plt.show()

worst = residuals.abs().nlargest(5).index
print(pd.DataFrame({
    "price": y_test[worst],
    "predicted": pd.Series(test_price, index=y_test.index)[worst].round(-2),
    "condition": X_test.loc[worst, "Sale Condition"],
    "year": X_test.loc[worst, "Year Built"],
}))
```

![Residuals scattered around zero, with a few far away from it on both sides](../assets/figures/p08-residuals.png)

```text title="Output"
       price  predicted condition  year
2620  135000    80000.0   Abnorml  1949
790    60000    96500.0   Abnorml  1958
942    85000    57400.0   Abnorml  1915
742    60000    41800.0    Normal  1936
695    66500    93700.0   Abnorml  1941
```

Good residuals look like a shapeless cloud around 0. A curve or a funnel would mean that the model misses a pattern. Look at the right end here: above $450,000 every point lies over the line, so the model guesses too low for the most expensive houses.

All five of the worst houses are cheap, and four were sold under the condition "Abnorml". The documentation explains it as a trade, a foreclosure or a sale under pressure. Such prices depend on the seller's situation, which is not in the data.

</details>

---

## Common mistakes

| Mistake | What goes wrong |
|---|---|
| Dropping every column with many gaps | "No garage" and "no fireplace" are information |
| Treating codes such as `MS SubClass` as numbers | House type 60 is not three times type 20 |
| Regularisation without scaling | Columns with small numbers are punished more |
| Removing rows the model gets wrong | The score improves and the model does not |
| Forgetting `np.exp` | A predicted price of 12 dollars |
| Choosing the winner by the fourth decimal | The difference is smaller than the luck of the folds |

## Check yourself

<details markdown="1">
<summary>What is the difference between Ridge and Lasso?</summary>

Ridge makes all weights smaller. Lasso sets some of them to exactly 0, so it also picks columns.

</details>

<details markdown="1">
<summary>What does a very large alpha do?</summary>

It forces the weights towards 0, and the model predicts nearly the same price for every house. That is underfitting.

</details>

<details markdown="1">
<summary>Why train on the logarithm of the price?</summary>

So that errors count in relation to the price, and a few very expensive houses do not dominate the training.

</details>

<details markdown="1">
<summary>When is it fine to remove rows?</summary>

When there is a reason that has nothing to do with your model, such as an error in the data or a case the model is not meant for. Write the rule down and apply it to the test data as well.

</details>

## Limits of this model

- One small university town in Iowa, from 2006 to 2010, across a financial crisis. It says nothing about other places or today.
- It is not for houses above 4,000 square feet.
- Neighbourhood names can stand in for income and origin. A model that sets prices or taxes with them would need a fairness check like the one in Project 6.

## Checklist

- [ ] I found out what the gaps mean before filling them
- [ ] I found the garage from the future
- [ ] I removed strange houses with a rule I can explain
- [ ] I trained on the logarithm and turned it back
- [ ] I can explain Ridge, Lasso and alpha
- [ ] I compared all models on the same folds
- [ ] I kept notes and gave a reason for my final choice
- [ ] I looked at the residuals and the worst cases

## Try more

- Try `alpha` for Lasso with `LassoCV`, which finds it by itself.
- Install LightGBM or XGBoost and compare with the scikit-learn boosting on the same folds. The [boosting sheet](https://pocket-ml.vercel.app/#/boosting) has the code.
- Remove `Neighborhood`. How much worse does it get?

## Data and sources

Ames Housing. De Cock, D. (2011), Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project, Journal of Statistics Education, 19(3), [article](https://jse.amstat.org/v19n3/decock.pdf). The page gives no licence for the data, so this repo does not include a copy and downloads it from the journal.

Pocket ML sheets for this project: [Feature Engineering](https://pocket-ml.vercel.app/#/features), [missing values](https://pocket-ml.vercel.app/#/preprocessing/missing-values), [comparing models](https://pocket-ml.vercel.app/#/evaluation/comparing-models).

Next: [Project 9, a small app](09-churn-app.md)

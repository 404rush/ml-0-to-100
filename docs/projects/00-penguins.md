---
title: "Project 0: Penguins"
description: Learn the Python and pandas this workbook uses, then train a first model on the Palmer Penguins data.
---

# Project 0: Python warm-up and your first model

[Open in Colab](https://colab.research.google.com/github/404rush/ml-0-to-100/blob/main/notebooks/00-penguins.ipynb) · [Starter notebook](https://github.com/404rush/ml-0-to-100/blob/main/notebooks/00-penguins.ipynb) · [Solution notebook](https://github.com/404rush/ml-0-to-100/blob/main/solutions/00-penguins.ipynb) · [Solution as .py](https://github.com/404rush/ml-0-to-100/blob/main/solutions/00-penguins.py)

| | |
|---|---|
| You build | A model that names a penguin's species from its measurements |
| You learn | The Python used in this workbook, pandas and NumPy basics, a first chart, a first model |
| Data | Palmer Penguins, 344 penguins from three islands |
| Time | 5 to 7 days, about an hour a day |
| Before this | Nothing. Only a working setup ([Colab](../start/setup-colab.md) or [your own computer](../start/setup-local.md)) |

This project covers the part of Python that the other projects need. It starts at zero. If you already know Python, do the tasks of Days 1, 5 and 6 and read only what you get wrong.

Type the code yourself instead of copying it. You will make typing mistakes, read the errors, and get used to fixing them.

---

## Day 1: The Python you need

### Variables and printing

A variable is a name for a value. The `=` sign stores the value on the right under the name on the left.

```python
island = "Biscoe"
penguin_count = 3
body_mass_kg = 4.2
is_adult = True

print(island)
print(penguin_count, body_mass_kg, is_adult)  # several values at once
```

```text title="Output"
Biscoe
3 4.2 True
```

Python ignores everything after a `#`. Such a comment is a note for people.

These are the four basic types. `"Biscoe"` is a string (text, always in quotes), `3` is an integer (whole number), `4.2` is a float (decimal number) and `True` is a boolean, which is either `True` or `False`.

To mix text and values, put an `f` before the quotes and write variable names in curly brackets. This is called an f-string.

```python
print(f"{penguin_count} penguins on {island}")
print(f"Body mass: {body_mass_kg * 1000:.0f} grams")
```

```text title="Output"
3 penguins on Biscoe
Body mass: 4200 grams
```

The part after the colon controls the format. `.0f` means no decimal places, `.2f` means two.

### Lists and dictionaries

A list holds several values in order. A dictionary holds pairs of a key and a value.

```python
masses = [3750, 3800, 3250, 3450]

print(masses[0])
print(masses[-1])
print(len(masses))
print(sum(masses) / len(masses))

penguin = {"species": "Adelie", "island": "Torgersen", "mass": 3750}
print(penguin["species"])
```

```text title="Output"
3750
3450
4
3562.5
Adelie
```

Python counts from 0, so `masses[0]` is the first item and `masses[-1]` is the last. You read a dictionary value with its key.

### Loops and conditions

A `for` loop repeats the indented lines once for each item. An `if` runs its indented lines only when the condition is true.

```python
for mass in masses:
    if mass >= 3700:
        print(mass, "heavy")
    else:
        print(mass, "light")
```

```text title="Output"
3750 heavy
3800 heavy
3250 light
3450 light
```

| Comparison | Meaning |
|---|---|
| `a == b` | Is equal to |
| `a != b` | Is different from |
| `a > b`, `a < b` | Greater, smaller |
| `a >= b`, `a <= b` | Greater or equal, smaller or equal |

One `=` stores a value. Two of them, `==`, ask a question. Mixing them up is a very common mistake.

The indentation is part of the language. Python uses it to know which lines belong to the loop. Use four spaces.

### Functions

A function is a named piece of code that you can run many times with different inputs. `return` sends a value back.

```python
def grams_to_kg(grams):
    return grams / 1000


print(grams_to_kg(3750))
```

```text title="Output"
3.75
```

The values in the brackets are called arguments. You can give them in order, or by name. Some also have a value that is used when you leave them out:

```python
def describe(mass, unit="g"):
    return f"{mass} {unit}"


print(describe(3750))
print(describe(3.75, unit="kg"))
```

```text title="Output"
3750 g
3.75 kg
```

Library functions have many arguments of this kind. When you see `figsize=(8, 5)` later, it is the argument `figsize` with the value `(8, 5)`. Round brackets around several values make a tuple, which is a list that cannot be changed.

### Functions, methods and attributes

You will see three forms of code all the time, and they are easy to mix up.

| Form | Example | Meaning |
|---|---|---|
| Function | `len(masses)` | Runs on its own and takes the value in brackets |
| Method | `masses.append(4000)` | A function that belongs to a value, written after a dot |
| Attribute | `df.shape` | A stored fact about a value, written with no brackets |

### Task 1.1: Average mass in kilograms

Write a function `average_kg` that takes a list of masses in grams and returns the average in kilograms. Test it on `masses`.

<details markdown="1">
<summary>Hint</summary>

Add the values with `sum()`, divide by `len()`, then divide by 1000.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
def average_kg(grams_list):
    average_grams = sum(grams_list) / len(grams_list)
    return average_grams / 1000


print(average_kg(masses))
```

```text title="Output"
3.5625
```

The name `grams_list` only exists inside the function. It takes whatever value you pass in the brackets when you call the function.

</details>

### Task 1.2: Count the heavy ones

Use a loop to count how many values in `masses` are 3700 or more. Print a sentence with the answer.

<details markdown="1">
<summary>Hint</summary>

Start with `heavy_count = 0` before the loop. Inside the `if`, add one with `heavy_count = heavy_count + 1`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
heavy_count = 0

for mass in masses:
    if mass >= 3700:
        heavy_count = heavy_count + 1

print(f"{heavy_count} of {len(masses)} penguins weigh 3700 g or more")
```

```text title="Output"
2 of 4 penguins weigh 3700 g or more
```

</details>

### Reading an error

Errors look scary because they are long. Read the last line first. It has the type of the error and a message.

| Error | What it usually means |
|---|---|
| `NameError: name 'x' is not defined` | A typo, or you did not run the cell that creates `x` |
| `SyntaxError` | A missing bracket, quote or colon |
| `IndentationError` | The spaces at the start of a line do not match |
| `KeyError: 'mass'` | A dictionary key or a table column with that name does not exist |
| `ModuleNotFoundError` | The library is not installed. See [the fix-it page](../start/fix-it.md) |

### Task 1.3: Find three mistakes

Each line has one mistake. Say what it is and which error Python will show. Then type the lines and check.

<!-- skip -->
```python
print(peguin_count)
print("Biscoe)
print(penguin["mas"])
```

<details markdown="1">
<summary>Answer</summary>

1. `peguin_count` has a letter missing, so Python does not know the name: `NameError`.
2. The closing quotation mark is missing: `SyntaxError`.
3. The key is called `"mass"`: `KeyError: 'mas'`.

A `SyntaxError` stops the whole cell before the first line runs, so run the lines one at a time.

</details>

For more practice with the language itself, use the [Python Fundamentals sheet](https://pocket-ml.vercel.app/#/python) in Pocket ML. Its sections on [functions](https://pocket-ml.vercel.app/#/python/functions) and [loops](https://pocket-ml.vercel.app/#/python/loops) match this day.

---

## Day 2: Tables with pandas

A library is code that somebody else wrote. You have to import it before you can use it, and there are two ways:

- `import pandas as pd` loads the library under a short name. You then write `pd.` in front of everything that comes from it.
- `from sklearn.tree import plot_tree` picks out one thing, and you use it without anything in front.

`pandas` works with tables, and by habit everybody calls it `pd`.

```python
import pandas as pd

DATA = "https://raw.githubusercontent.com/404rush/ml-0-to-100/main/data/"

penguins = pd.read_csv(DATA + "penguins.csv")

print(penguins.shape)
print(penguins.head())
```

```text title="Output"
(344, 8)
  species     island  bill_length_mm  bill_depth_mm  flipper_length_mm  \
0  Adelie  Torgersen            39.1           18.7              181.0
1  Adelie  Torgersen            39.5           17.4              186.0
2  Adelie  Torgersen            40.3           18.0              195.0
3  Adelie  Torgersen             NaN            NaN                NaN
4  Adelie  Torgersen            36.7           19.3              193.0

   body_mass_g     sex  year
0       3750.0    male  2007
1       3800.0  female  2007
2       3250.0  female  2007
3          NaN     NaN  2007
4       3450.0  female  2007
```

`read_csv` loads a CSV file, which is a plain text table with commas between the values. The result is a DataFrame, the pandas name for a table. `shape` gives the number of rows and columns. `head()` shows the first five rows. A wide table does not fit on one line, so pandas prints it in two parts. The `\` at the end of the first header line means the columns continue below. In a plain `.py` file you may see `...` in place of the middle columns instead.

| Column | Meaning |
|---|---|
| `species` | Adelie, Chinstrap or Gentoo |
| `island` | Biscoe, Dream or Torgersen |
| `bill_length_mm`, `bill_depth_mm` | Size of the beak |
| `flipper_length_mm` | Length of the flipper |
| `body_mass_g` | Weight in grams |
| `sex` | female or male |
| `year` | Year of the study |

`NaN` means "not a number". pandas uses it for a missing value.

### Selecting columns and rows

```python
print(penguins["species"].value_counts())

heavy = penguins[penguins["body_mass_g"] > 5000]
print(len(heavy), "penguins weigh more than 5000 g")
print(heavy["species"].value_counts())
```

```text title="Output"
species
Adelie       152
Gentoo       124
Chinstrap     68
Name: count, dtype: int64
61 penguins weigh more than 5000 g
species
Gentoo    61
Name: count, dtype: int64
```

`penguins["species"]` picks one column. `value_counts()` counts each different value in it.

The second part is a filter. `penguins["body_mass_g"] > 5000` gives `True` or `False` for each row, and putting that inside `penguins[...]` keeps the rows marked `True`.

### Task 2.1: Find the missing values

Count the missing values in each column. Then make a new table called `clean` without the rows that have any missing value, and print how many rows are left.

<details markdown="1">
<summary>Hint</summary>

`penguins.isna()` marks each missing cell as `True`. Adding `.sum()` counts them per column. `dropna()` returns a copy without incomplete rows.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
print(penguins.isna().sum())

clean = penguins.dropna()
print("Rows before:", len(penguins))
print("Rows after:", len(clean))
```

```text title="Output"
species               0
island                0
bill_length_mm        2
bill_depth_mm         2
flipper_length_mm     2
body_mass_g           2
sex                  11
year                  0
dtype: int64
Rows before: 344
Rows after: 333
```

Dropping rows is fine here because only a few are incomplete. When many rows have gaps, you lose too much data this way. Project 1 shows how to fill gaps instead.

</details>

### Task 2.2: Compare the species

Find the average flipper length and body mass for each species in `clean`.

<details markdown="1">
<summary>Hint</summary>

`groupby("species")` splits the table into one group per species. Pick columns with a list inside the brackets, then call `.mean()`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
averages = clean.groupby("species")[["flipper_length_mm", "body_mass_g"]].mean()
print(averages.round(1))
```

```text title="Output"
           flipper_length_mm  body_mass_g
species
Adelie                 190.1       3706.2
Chinstrap              195.8       3733.1
Gentoo                 217.2       5092.4
```

Gentoo penguins are clearly bigger. Adelie and Chinstrap are close to each other, so size alone will not separate those two.

</details>

More on these steps: [filtering](https://pocket-ml.vercel.app/#/pandas/filtering), [groupby](https://pocket-ml.vercel.app/#/pandas/groupby) and [missing values](https://pocket-ml.vercel.app/#/pandas/missing-values) in the Pocket ML pandas sheet.

---

## Day 3: Look at the data

Tables are hard to read. A chart shows the same data at a glance. `matplotlib` draws charts, and `seaborn` sits on top of it and makes common charts shorter to write.

```python
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8, 5))
sns.scatterplot(data=clean, x="flipper_length_mm", y="body_mass_g", hue="species")
plt.title("Flipper length and body mass")
plt.xlabel("Flipper length (mm)")
plt.ylabel("Body mass (g)")
plt.show()
```

![Scatter plot of flipper length and body mass, coloured by species. Gentoo forms its own group](../assets/figures/p00-size.png)

Each dot is one penguin. `hue` picks the column that sets the colour. `figsize` is the width and height in inches. `plt.show()` displays the finished chart. In a plain `.py` file nothing appears without it.

### Task 3.1: Find a pair of columns that separates all three species

Flipper length and mass do not separate Adelie from Chinstrap. Try other pairs of columns until the three colours form three groups.

<details markdown="1">
<summary>Hint</summary>

The two bill columns are worth a try.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
plt.figure(figsize=(8, 5))
sns.scatterplot(data=clean, x="bill_length_mm", y="bill_depth_mm", hue="species")
plt.title("Bill length and bill depth")
plt.xlabel("Bill length (mm)")
plt.ylabel("Bill depth (mm)")
plt.show()
```

![Scatter plot of bill length and depth. The three species form three groups with a little overlap](../assets/figures/p00-bill.png)

Three groups, with a few dots in the wrong place. If you can draw lines between the groups by eye, a model can learn those lines too.

</details>

---

## Day 4: Your first model

Until now you wrote the rules, like "heavy means 3700 or more". In machine learning you give the computer examples with known answers, and it finds the rules.

Some words you will see in every project:

| Word | Meaning | Here |
|---|---|---|
| Feature | An input column. All features together are called `X` | Bill length, bill depth |
| Label or target | The answer to predict, called `y` | Species |
| Training | Finding rules from examples with known answers | `model.fit(...)` |
| Prediction | Using the rules on new examples | `model.predict(...)` |

### Keep some data back

If you test a model on the same penguins it learned from, it can score well by remembering them. So you hide some rows, train on the rest, and check the model on the hidden rows.

```python
from sklearn.model_selection import train_test_split

X = clean[["bill_length_mm", "bill_depth_mm"]]
y = clean["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print("Training rows:", len(X_train))
print("Test rows:", len(X_test))
```

```text title="Output"
Training rows: 249
Test rows: 84
```

- `test_size=0.25` hides a quarter of the rows.
- `random_state=42` makes the random split the same each time you run it. The number itself has no meaning.
- `stratify=y` keeps the same share of each species in both parts.

### Train and test

A decision tree asks yes or no questions about the features, such as "is the bill longer than 43 mm?", and follows the answers down to a species.

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X_train, y_train)

predictions = tree.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, predictions), 3))
```

```text title="Output"
Accuracy: 0.905
```

Accuracy is the share of correct answers. `max_depth=3` allows at most three questions in a row, so the tree stays simple.

To judge that number, you need something to compare it with. The laziest possible model always answers with the most common species.

```python
most_common = y_train.value_counts().idxmax()  # the name with the highest count
lazy_accuracy = (y_test == most_common).mean()
print(f"Always answering {most_common}: {lazy_accuracy:.3f}")
```

```text title="Output"
Always answering Adelie: 0.440
```

`y_test == most_common` gives `True` or `False` for each penguin. Python counts `True` as 1 and `False` as 0, so the mean is the share of `True`. You will see this trick often.

This is a baseline. Every project in this workbook has one. A model that cannot beat the baseline has learned nothing useful.

### Look inside the tree

```python
from sklearn.tree import plot_tree

plt.figure(figsize=(13, 6))
plot_tree(tree, feature_names=list(X.columns), class_names=list(tree.classes_),
          filled=True, impurity=False, fontsize=9)
plt.show()
```

![The decision tree drawn as boxes. The first question is about bill length](../assets/figures/p00-tree.png)

Start at the top box. If the condition is true, go left. If not, go right. `value` shows how many training penguins of each species reached that box.

### Task 4.1: Predict one new penguin

You meet a penguin with a bill that is 47 mm long and 15 mm deep. Which species is it?

<details markdown="1">
<summary>Hint</summary>

Make a DataFrame with one row and the same column names as `X`, then call `tree.predict` on it.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
new_penguin = pd.DataFrame({"bill_length_mm": [47.0], "bill_depth_mm": [15.0]})
print(tree.predict(new_penguin))
```

```text title="Output"
['Gentoo']
```

Compare with your chart from Day 3. A long and shallow bill sits in the Gentoo group.

</details>

### Task 4.2: Use more features

Add `flipper_length_mm` and `body_mass_g` to the features. Split again with the same settings, train a new tree and compare the accuracy. Name the new variables `X_more`, `X_train_more` and so on, so you do not overwrite the old ones.

<details markdown="1">
<summary>Solution</summary>

```python
X_more = clean[["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]]

X_train_more, X_test_more, y_train_more, y_test_more = train_test_split(
    X_more, y, test_size=0.25, random_state=42, stratify=y
)

tree_more = DecisionTreeClassifier(max_depth=3, random_state=42)
tree_more.fit(X_train_more, y_train_more)

predictions_more = tree_more.predict(X_test_more)
print("Accuracy with 2 features:", round(accuracy_score(y_test, predictions), 3))
print("Accuracy with 4 features:", round(accuracy_score(y_test_more, predictions_more), 3))
```

```text title="Output"
Accuracy with 2 features: 0.905
Accuracy with 4 features: 0.952
```

The test set has only 84 penguins, so one penguin more or less changes the accuracy by about 0.012. Do not read much into a small difference on a small test set.

</details>

---

## Day 5: Numbers in bulk with NumPy

The last two days are the rest of the Python that the projects use. You do not have to know it by heart. Come back when you meet one of these lines.

### Arrays

`numpy`, short `np`, calculates with many numbers at once. Its table of numbers is called an array. With an array you do not need a loop: the calculation is done for each value.

```python
import numpy as np

grams = np.array([3750, 3800, 3250, 3450, 5700])

print(grams / 1000)
print(grams > 3700)
print((grams > 3700).sum(), "penguins above 3700 g")
print("Mean:", grams.mean())
print("Position of the largest:", grams.argmax())
```

```text title="Output"
[3.75 3.8  3.25 3.45 5.7 ]
[ True  True False False  True]
3 penguins above 3700 g
Mean: 3990.0
Position of the largest: 4
```

A pandas column works in the same way. Two more functions come up often:

```python
print(np.where(grams > 3700, "heavy", "light"))
print(np.arange(0, 1, 0.25))
```

```text title="Output"
['heavy' 'heavy' 'light' 'light' 'heavy']
[0.   0.25 0.5  0.75]
```

`np.where(condition, a, b)` takes `a` where the condition is true and `b` where it is not. `np.arange(start, stop, step)` counts upwards and leaves out the end.

### Spread

The mean alone does not say how different the values are. The standard deviation does. It is, roughly, how far a typical value lies from the mean. Many projects use it to bring columns to the same scale.

```python
print("Standard deviation:", round(grams.std(), 1))

plt.figure(figsize=(7, 3.5))
plt.hist(clean["body_mass_g"], bins=20)
plt.axvline(clean["body_mass_g"].mean(), color="black")
plt.title("Body mass")
plt.xlabel("Grams")
plt.ylabel("Penguins")
plt.show()
```

![Histogram of body mass with a line at the mean](../assets/figures/p00-mass.png)

```text title="Output"
Standard deviation: 878.3
```

If you try `.std()` on a pandas column with the same five numbers, you get 982.0. pandas divides by one less than the number of values, which is the usual choice when your data is only a sample. With hundreds of rows you cannot see the difference.

This chart is a histogram. It cuts the range into parts of equal width, called bins, and counts the values in each. The black line is the mean.

### Task 5.1: Without a loop

Make an array of `clean["flipper_length_mm"]`. Print how many flippers are longer than 210 mm, and their share as a percentage with one decimal.

<details markdown="1">
<summary>Hint</summary>

A comparison gives an array of `True` and `False`. `.sum()` counts the `True` values and `.mean()` gives their share.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
flippers = np.array(clean["flipper_length_mm"])
long_flippers = flippers > 210

print(long_flippers.sum())
print(f"{long_flippers.mean():.1%}")
```

```text title="Output"
96
28.8%
```

</details>

### Task 5.2: Standard scores

Subtract the mean from `grams` and divide by the standard deviation. What are the mean and the standard deviation of the result?

<details markdown="1">
<summary>Solution</summary>

```python
scores = (grams - grams.mean()) / grams.std()

print(scores.round(2))
print("Mean:", abs(scores.mean().round(2)), " Standard deviation:", scores.std().round(2))
```

```text title="Output"
[-0.27 -0.22 -0.84 -0.61  1.95]
Mean: 0.0  Standard deviation: 1.0
```

The mean is 0 and the standard deviation is 1. A score of 1.95 means "almost two standard deviations above the mean". In Project 1 a tool called `StandardScaler` does exactly this.

</details>

---

## Day 6: Shortcuts you will meet

### Several conditions, and picking cells

```python
big_gentoo = clean[(clean["species"] == "Gentoo") & (clean["body_mass_g"] > 5500)]
print(len(big_gentoo))

print(clean.loc[clean["body_mass_g"] > 6000, ["species", "body_mass_g"]])
print(clean["species"].iloc[0])
```

```text title="Output"
28
    species  body_mass_g
169  Gentoo       6300.0
185  Gentoo       6050.0
Adelie
```

- `&` means "and", `|` means "or". Each condition needs its own brackets.
- `.loc[rows, columns]` picks by condition or by name.
- `.iloc[0]` picks by position, here the first row.

### Shorter loops

You can build a list or a dictionary in one line. This is called a comprehension. Read it from the word `for`.

```python
kilos = [mass / 1000 for mass in masses]
print(kilos)

labels = {mass: "heavy" for mass in masses if mass >= 3700}
print(labels)

names = ["Ada", "Bo"]
for position, name in enumerate(names):
    print(position, name)
for name, mass in zip(names, masses):
    print(name, mass)
for key, value in penguin.items():
    print(key, "is", value)
```

```text title="Output"
[3.75, 3.8, 3.25, 3.45]
{3750: 'heavy', 3800: 'heavy'}
0 Ada
1 Bo
Ada 3750
Bo 3800
species is Adelie
island is Torgersen
mass is 3750
```

`enumerate` gives you the position with each item. `zip` walks through two lists side by side and stops with the shorter one. `.items()` gives the key and the value of each entry in a dictionary.

### Small things that look strange at first

```python
first, second = [10, 20]
print(first, second)

print(3**2)
price = 1_250_000
print(f"{price:,.0f} and {0.256:.1%}")
```

```text title="Output"
10 20
9
1,250,000 and 25.6%
```

- A list on the right and several names on the left spread the values over the names. A name that is only `_` means "I do not need this one".
- `**` is "to the power of".
- `1_250_000` is the number 1250000. The underscores only help you read it.
- `,.0f` writes a comma every three digits, and `.1%` writes a share as a percentage.

### Task 6.1: A comprehension

Make a list of the island names in `clean["island"].unique()` in capital letters. `"abc".upper()` gives `"ABC"`.

<details markdown="1">
<summary>Solution</summary>

```python
print([name.upper() for name in clean["island"].unique()])
```

```text title="Output"
['TORGERSEN', 'BISCOE', 'DREAM']
```

</details>

### Task 6.2: Pick and print

Print the species and island of all penguins with a bill longer than 55 mm. Then use a loop with `.items()` to print each species and how many penguins it has in `clean`.

<details markdown="1">
<summary>Hint</summary>

`clean.loc[condition, ["species", "island"]]` does the first part. `clean["species"].value_counts()` also has `.items()`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
print(clean.loc[clean["bill_length_mm"] > 55, ["species", "island"]])

for species, count in clean["species"].value_counts().items():
    print(species, count)
```

```text title="Output"
       species  island
185     Gentoo  Biscoe
253     Gentoo  Biscoe
267     Gentoo  Biscoe
293  Chinstrap   Dream
339  Chinstrap   Dream
Adelie 146
Gentoo 119
Chinstrap 68
```

</details>

---

## Check yourself

Answer first, then open.

<details markdown="1">
<summary>Why do we hide some rows from the model?</summary>

To see how it does on penguins it has never met. A score on the training rows can be high only because the model remembers them.

</details>

<details markdown="1">
<summary>What is a baseline for?</summary>

It tells you what score you get with no learning at all. A model has to beat it to be worth anything.

</details>

<details markdown="1">
<summary>What is the difference between <code>fit</code> and <code>predict</code>?</summary>

`fit` learns from examples with known answers. `predict` uses what was learned to answer for new rows.

</details>

<details markdown="1">
<summary>This model names species well. Could you use it for a fourth species?</summary>

No. It can only answer with one of the three names it saw in training. A penguin of another species would still get one of those three names.

</details>

## Checklist

- [ ] I can make a variable, a list and a dictionary
- [ ] I can write a loop and a small function
- [ ] I read the last line of an error first
- [ ] I loaded a CSV file and filtered its rows
- [ ] I counted and removed missing values
- [ ] I made a scatter plot with colours
- [ ] I split the data, trained a tree and checked it on hidden rows
- [ ] I compared the model with a baseline
- [ ] I calculated with a NumPy array without a loop
- [ ] I can say what a standard deviation tells me

## Try more

- Change `max_depth` to 1, 2 and 10. Print the accuracy on the training rows as well as the test rows. What happens to the gap between them? (This is only for looking around. Project 1 shows how to choose such a setting without using the test rows.)
- Predict `sex` instead of `species`. Is it easier or harder?

## Data and sources

Palmer Penguins, collected by Dr. Kristen Gorman and the Palmer Station Antarctica LTER. Licence: CC0. Citation: Horst AM, Hill AP, Gorman KB (2020), [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/). The code uses [pandas](https://pandas.pydata.org/docs/), [seaborn](https://seaborn.pydata.org/) and [scikit-learn](https://scikit-learn.org/stable/).

Next: [Project 1, California housing prices](01-california-housing.md)

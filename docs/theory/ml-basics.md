---
title: The basics
description: What machine learning is, how a model learns, and the ideas that every project uses.
---

# The basics

You can start with [Project 0](../projects/00-penguins.md) and come back here when a word is unclear. Each section stands on its own.

## What machine learning is

In normal programming you write the rules. In machine learning you give examples with the answers, and a training method finds the rules.

To tell spam from normal messages, you could write "contains the word *prize*" and then a hundred more rules like it. Or you collect 5,000 messages, mark the spam, and let a model find out which words matter. The second way is better when the rules are hard to write down, or when they change.

It is the wrong tool when a simple rule does the job, when you have no examples, or when nobody can accept mistakes. A model is always wrong sometimes.

## Kinds of problems

| Kind | The answer is | Example here |
|---|---|---|
| Regression | A number | House value (Project 1), bikes per hour (Project 5) |
| Binary classification | Yes or no | Will the customer leave? (Project 2) |
| Multiclass classification | One of several categories | Which digit? (Project 4) |
| Recommendation | A ranked list | Which movies? (Project 7) |
| Clustering | Groups that nobody named before | An optional part of Project 2, and [what comes next](../next.md) |

The first three need examples with known answers. That is supervised learning. Clustering works without answers, which is unsupervised learning.

## Features and target

A dataset is a table. Each row is one example. The columns that you know at the time of the prediction are the features, together called `X`. The column that you want to predict is the target, called `y`. For categories people also say "label".

Always ask what one row stands for. In Project 1 it is an area with about a thousand people, and not a house. Everything the model says is about that kind of thing.

## How a model learns

1. The model starts with some settings, called parameters. For a linear model these are the weights.
2. It makes predictions for the training rows.
3. A loss function turns the errors into one number.
4. The parameters are changed so that the loss gets smaller.
5. Steps 2 to 4 repeat until the loss hardly changes.

Gradient descent is the most common way to do step 4. Think of standing on a hill in fog. You feel which way the ground goes down, take a step, and check again. The learning rate is the size of the step. [Day 5 of Project 1](../projects/01-california-housing.md#day-5-how-a-model-learns) does this in ten lines of code.

Not every model learns this way. A decision tree looks for the best question to split the data and repeats that in each part. k-nearest neighbours only stores the examples.

Parameters are learned. Hyperparameters are chosen by you before training, such as the depth of a tree or the learning rate.

More: [gradients](https://pocket-ml.vercel.app/#/math/derivatives-gradients) and [loss functions](https://pocket-ml.vercel.app/#/math/activation-loss-functions) in Pocket ML.

## Overfitting and underfitting

![Three charts with the same dots. A straight line misses the pattern, a gentle curve fits it, and a wild curve runs through every dot](../assets/figures/theory-fitting.png)

On the left the model is too simple. It misses the pattern and does badly everywhere. That is underfitting. On the right the model runs through every dot, including the noise, and will be wrong on the next dot. That is overfitting.

| | Training score | Score on new data |
|---|---|---|
| Underfitting | Bad | Bad |
| Good fit | Good | Nearly as good |
| Overfitting | Very good | Clearly worse |

Against overfitting you can use a simpler model, more data, or limits such as `max_depth`, regularisation or early stopping. Against underfitting you can use better features or a more flexible model.

## Training, validation and test

You need to know how the model does on data it has never seen, so you hide some.

- The training set is for learning.
- The validation set is for choosing between models and settings.
- The test set is for one final check.

You need two hidden sets because choosing also uses up data. If you try 50 models and keep the one with the best score, a part of that score is luck. The test set has seen none of these choices.

Cross-validation takes the place of a fixed validation set. It cuts the training data into, say, five parts, and each part is used once for scoring while the model trains on the other four. You get five scores and use their average.

If the rows have a time order, train on the past and validate on what comes after. See [Project 5](../projects/05-bike-rentals.md#split-in-time-order).

## Data leakage

Leakage means that the model gets information in training that it will not have in real use. The score looks great and the model fails later. It has several forms:

- **The answer in a column.** `casual` + `registered` is exactly the target in Project 5.
- **A column filled in later.** "Reminder letter sent" exists only because somebody did not pay.
- **Preparing before splitting.** A scaler that saw the test rows knows their average.
- **Copies.** The same message is in training and in test, as in Project 3.
- **The future.** A random split of data in time order.

Two habits prevent most of it. Split first, and put every step that learns something into a pipeline. And if a result looks too good, search for a leak before you celebrate.

The Pocket ML workflow sheet has a [leakage checklist](https://pocket-ml.vercel.app/#/workflow/leakage-checklist).

## Baselines

A baseline is the simplest thing that could work: always the average, always the most common class, the same hour last week. It costs two minutes and tells you whether your model is worth having. A good project also has a second baseline, a simple rule that somebody would use without any ML.

## Preparing data

| Step | Why | When |
|---|---|---|
| Fill gaps (imputation) | Most models cannot handle missing values | Median for numbers, a word such as "None" for categories. First find out why the value is missing |
| Scale | Columns with large numbers would dominate | Linear models, neural networks, k-nearest neighbours. Trees do not need it |
| One-hot encode | Models need numbers | Categories without an order |
| Turn grades into numbers | Keeps the order | Poor, fair, good |
| TF-IDF | Turns text into columns | Text |

A pipeline chains these steps with the model:

```python
model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge())
model.fit(X_train, y_train)
model.predict(X_new)
```

`fit` learns the median, the mean and the weights from the training rows. `predict` applies all three to new rows.

Details for every step: [Data Preprocessing](https://pocket-ml.vercel.app/#/preprocessing).

## The order of work

1. Say what a row is, what the target is and who uses the prediction.
2. Load the data and look for gaps, duplicates and impossible values.
3. Split off the test set.
4. Explore the training data.
5. Choose a metric that fits the use.
6. Set a baseline.
7. Train a simple model, then a stronger one, and compare them on the same folds.
8. Look at the errors and improve.
9. Use the test set once.
10. Write down the limits, save the model, and watch it once it is in use.

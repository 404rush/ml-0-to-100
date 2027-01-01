---
title: Models
description: How each model in the projects works, when to use it, and the settings that matter.
---

# Models

Seven kinds of models appear in the projects. Here they are on the same small dataset. The colour shows what each model would answer at that spot, and a pale colour means that it is unsure.

![Eight panels. The data, then the areas that seven models assign to each class](../assets/figures/theory-models.png)

Logistic regression can only draw a straight line. The tree draws boxes. The forest and boosting add up many boxes. k-nearest neighbours and the neural network draw free curves.

| Model | Good at | Needs scaling | Project |
|---|---|---|---|
| Linear and logistic regression | A first model, easy to explain | Yes, with regularisation | 1, 2, 3, 5, 6, 8, 9, 10 |
| Decision tree | Showing its reasons | No | 0, 1, 2 |
| Random forest | Strong results with little tuning | No | 1, 2, 5, 6, 10 |
| Gradient boosting | Often the best on tables | No | 5, 6, 8, 10 |
| Naive Bayes | Text, small data, speed | No | 3 |
| k-nearest neighbours | Small data, similarity | Yes | 4 |
| Neural network | Images, sound, text | Yes | 4 |

## Linear regression

Each feature has a weight. The prediction is the sum of feature × weight, plus a constant. It can only learn straight-line effects, and it cannot combine features by itself.

Ridge and Lasso add a price for large weights, which prevents overfitting when there are many columns. `alpha` sets how strict they are. Lasso also sets weights to 0. ([Project 8](../projects/08-ames-houses.md#day-5-ridge-and-lasso))

## Logistic regression

The same sum, squeezed into a number between 0 and 1:

$$
p = \frac{1}{1 + e^{-(w_1 x_1 + w_2 x_2 + \dots + b)}}
$$

A sum of 0 gives 0.5. In scikit-learn the setting is `C`, which works the other way round from `alpha`: a small `C` is strict. Version 1.10 replaces it with `alpha`, which is 1 divided by `C`. Its probabilities are usually close to calibrated.

## Decision tree

The tree asks yes or no questions. For each question, training tries many splits and keeps the one that leaves the purest groups. Then it repeats this inside each group.

Without limits it goes on until it has memorised the data. The settings that hold it back are `max_depth` (questions in a row) and `min_samples_leaf` (fewest rows in an end box).

## Random forest

Many trees, each trained on a random sample of the rows and looking at a random part of the columns at each split. The forest averages them. One tree makes odd mistakes, but different trees make different ones, and these partly cancel out.

| Setting | Effect |
|---|---|
| `n_estimators` | Number of trees. More is never worse, only slower |
| `min_samples_leaf` | Higher is smoother |
| `max_features` | Lower makes the trees more different |

## Gradient boosting

Small trees, one after another. Each new tree predicts the error that is left, and a part of its answer is added.

| Setting | Effect |
|---|---|
| `learning_rate` | How much of each tree is added. Lower needs more trees |
| `max_iter` | Number of trees. Too many overfit, unlike in a forest |
| `max_leaf_nodes` | Size of each tree |

`HistGradientBoosting` in scikit-learn is fast and accepts missing values. XGBoost, LightGBM and CatBoost are separate libraries built on the same idea. See the [boosting sheet](https://pocket-ml.vercel.app/#/boosting).

## Naive Bayes

It counts how common each feature is in each class and multiplies these chances for a new example. It pretends that the features have nothing to do with each other. That is rarely true, but the decision is often right anyway. Do not rely on its probabilities, which tend to be too extreme.

## k-nearest neighbours

It keeps all training rows. For a new row it finds the `k` closest and takes a vote or an average. A small `k` follows every odd point, a large `k` blurs everything. It gets slow with many rows and weak with many columns, where everything is about equally far away.

## Neural network

Layers of small units. Each unit adds up its weighted inputs and passes the result through a simple function such as ReLU. Training uses gradient descent in small batches.

It shines when the raw data is images, sound or text, and when there is a lot of it. On tables with a few thousand rows, boosting is usually as good and much less work.

More: [Keras](https://pocket-ml.vercel.app/#/keras), [PyTorch](https://pocket-ml.vercel.app/#/pytorch).

## Which one first?

1. A baseline without learning.
2. Linear or logistic regression. It is quick, and you can read it.
3. A random forest or gradient boosting. If it is hardly better than step 2, stay with step 2.
4. A neural network only for images, sound, text or very large data.

The [model guide](https://pocket-ml.vercel.app/#/sklearn/which-model-when) in Pocket ML covers more models.

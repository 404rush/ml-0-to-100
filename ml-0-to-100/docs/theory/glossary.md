---
title: Glossary
description: Short explanations of the terms used in the projects.
---

# Glossary

**Accuracy.** Share of right answers. Misleading when one class is rare. [More](metrics.md#classification)

**Average precision.** Area under the precision-recall curve. Guessing scores the share of the positive class. [More](metrics.md#average-precision)

**Backpropagation.** The way of working out the gradient through all layers of a neural network. The library does it.

**Bag of words.** A text as a list of word counts. The order is lost. [Project 3](../projects/03-spam-messages.md#day-2-from-text-to-a-table)

**Baseline.** The simplest prediction that could work. A model has to beat it.

**Batch.** A small group of rows used for one update of a neural network.

**Bias.** In a formula, the constant that is added at the end. In a dataset or a decision, an unfair or one-sided pattern.

**Boosting.** Many small trees one after another, each correcting what is left. [More](models.md#gradient-boosting)

**Brier score.** The average of (probability - outcome)². Lower is better. [More](metrics.md#calibration-and-the-brier-score)

**Calibration.** Whether predicted probabilities come true. [Project 6](../projects/06-credit-risk.md#day-4-can-you-trust-the-probability)

**Class imbalance.** One class is much more common than the other.

**Classification.** Predicting a category.

**Clustering.** Putting similar rows into groups without known answers. [Optional part of Project 2](../projects/02-customer-churn.md#day-8-final-test)

**Cold start.** A recommender knows nothing about a new user or item.

**Collaborative filtering.** Recommending from what similar people liked. [Project 7](../projects/07-movie-recommendations.md#day-6-personal-recommendations)

**Confusion matrix.** A table of true answers against predicted answers.

**Correlation.** How closely two columns follow a straight line together, from -1 to 1. It says nothing about cause.

**Cosine similarity.** How far two rows of numbers point in the same direction. 1 is the same direction, 0 is nothing in common.

**Cross-validation.** Each part of the training data is used once for scoring while the rest trains.

**Data leakage.** The model gets information it will not have in real use. [More](ml-basics.md#data-leakage)

**DataFrame.** A table in pandas.

**Drift.** The world changes after training, and the model gets worse.

**Early stopping.** Ending the training when the validation score no longer improves.

**Ensemble.** Several models whose answers are combined.

**Epoch.** One pass over all training rows.

**F1.** A mean of precision and recall that is only high when both are.

**False positive, false negative.** A false alarm, and a miss.

**Feature.** An input column.

**Feature engineering.** Building new columns that make the pattern easier to find.

**Fold.** One part of the data in cross-validation.

**Gradient descent.** Lowering the loss step by step, always going downhill.

**Grid search.** Trying all combinations of the settings in a list.

**Hyperparameter.** A setting that you choose before training.

**Imputation.** Filling missing values.

**Interaction.** The effect of one feature depends on another, like hour and working day in Project 5.

**Label.** The known answer of an example. Also called the target.

**Layer.** A group of neurons that work side by side. The output of one layer is the input of the next.

**Learning rate.** Size of a step in gradient descent, or the share of each tree that is added in boosting.

**Loss.** A number for how wrong the model is. Training makes it small.

**MAE.** Average size of the error, in the unit of the target.

**Neuron.** The smallest part of a neural network. It adds up weighted inputs and passes the sum through a simple function.

**One-hot encoding.** One column per category, with a 1 in the column that applies.

**Outlier.** A value far away from the others.

**Overfitting.** Good on the training rows, clearly worse on new ones. [More](ml-basics.md#overfitting-and-underfitting)

**Parameter.** A number that the model learns, such as a weight.

**Partial dependence.** How the average prediction changes when one feature changes. [Project 6](../projects/06-credit-risk.md#task-63-in-which-direction)

**Permutation importance.** How much worse a model gets when one column is shuffled. [Project 1](../projects/01-california-housing.md#permutation-importance)

**Pipeline.** Preparation steps and model as one object.

**Precision.** Of the cases that the model marked, how many were right.

**R².** How much better a model is than always guessing the mean. 1 is perfect, 0 is no better. [More](metrics.md#regression)

**Recall.** Of the cases that exist, how many the model found.

**Regression.** Predicting a number.

**Regularisation.** A price for large weights that keeps a model simple. [Project 8](../projects/08-ames-houses.md#day-5-ridge-and-lasso)

**Residual.** True value minus prediction.

**RMSE.** Like MAE, but large errors count more.

**ROC-AUC.** The chance that a random positive case scores higher than a random negative one.

**Scaling.** Bringing columns to a similar range.

**Sparse matrix.** A table that stores only the cells that are not zero.

**Standard deviation.** How far a typical value lies from the mean. [Project 0](../projects/00-penguins.md#spread)

**Supervised learning.** Learning from examples with known answers.

**Target.** The column to predict, called `y`.

**Test set.** Rows kept back for one final check.

**TF-IDF.** Word counts in which common words count less.

**Threshold.** The probability from which the answer is yes.

**Token.** A piece of text, usually a word.

**Underfitting.** Too simple to catch the pattern, and bad everywhere.

**Validation set.** Rows used to compare models and settings.

**Weight.** How strongly a feature counts in a linear model or a neuron.

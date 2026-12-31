---
title: Metrics
description: Every metric used in the projects, each with a small example worked out by hand.
---

# Metrics

A metric turns "how good is it?" into a number. Choose it before you train, and choose it by asking what a mistake costs.

## Regression

Take four houses, in thousands of dollars:

| True | Predicted | Error | Error squared |
|---:|---:|---:|---:|
| 200 | 210 | 10 | 100 |
| 300 | 290 | -10 | 100 |
| 250 | 255 | 5 | 25 |
| 400 | 340 | -60 | 3600 |

**MAE**, mean absolute error, is the average size of the error: (10 + 10 + 5 + 60) / 4 = 21.25, so $21,250.

**RMSE**, root mean squared error, squares the errors, averages and takes the root: √((100 + 100 + 25 + 3600) / 4) = √956.25 ≈ 30.9, so about $30,900. The one bad house pulls it well above the MAE.

**R²** compares with always guessing the mean, which is 287.5 here. The squared errors of that guess add up to 21,875. The model's add up to 3,825. R² = 1 - 3825 / 21875 ≈ 0.825. A value of 1 is perfect, 0 is no better than the mean, and below 0 is worse than the mean.

| Use | When |
|---|---|
| MAE | Every dollar of error counts the same, and people have to understand it |
| RMSE | Large errors are especially bad |
| RMSE on logarithms | Being off by 10% should count the same for cheap and expensive things (Project 8) |
| R² | A quick feeling for how much is explained. Never alone |

## Classification

Everything starts with four counts. "Positive" means the class you are looking for, not something good.

| | Model says no | Model says yes |
|---|---|---|
| **Really no** | TN, true negative | FP, false positive |
| **Really yes** | FN, false negative | TP, true positive |

Take 1,000 messages with 100 spam. The filter marks 90 messages, and 80 of these are really spam. So TP = 80, FP = 10, FN = 20 and TN = 890.

| Metric | Formula | Here | In words |
|---|---|---:|---|
| Accuracy | (TP + TN) / all | 0.97 | Share of right answers |
| Precision | TP / (TP + FP) | 0.89 | When it says spam, how often is it right? |
| Recall | TP / (TP + FN) | 0.80 | How much of the spam does it find? |
| F1 | 2 × P × R / (P + R) | 0.84 | High only if both are high |

A filter that never marks anything has an accuracy of 0.90 on the same messages, and it is useless. With a rare class, look at precision and recall.

### Precision or recall?

- Precision matters more when a false alarm is expensive: a real message in the spam folder.
- Recall matters more when a miss is expensive: a customer who leaves without anybody noticing.

If you know the costs, you do not have to choose by feeling. With calibrated probabilities, the best threshold is

$$
\frac{\text{cost of a false alarm}}{\text{cost of a false alarm} + \text{cost of a miss}}
$$

[Project 6](../projects/06-credit-risk.md#day-5-from-probability-to-decision) shows it in use.

### Thresholds

![Two overlapping histograms of predicted probabilities with a line at 0.5](../assets/figures/theory-threshold.png)

A model gives a probability, and the threshold turns it into yes or no. Orange on the left of the line is missed. Blue on the right of the line is a false alarm. Moving the line left finds more and raises more false alarms. No line separates the two groups cleanly, because they overlap. Only a better model can pull them apart.

### ROC-AUC

ROC-AUC looks at all thresholds at once. It is the chance that a random positive case gets a higher probability than a random negative one. 0.5 is guessing and 1.0 is perfect.

It is good for comparing how well models sort. With a very rare class it can look too friendly, because a huge number of easy negatives keeps the false alarm rate low.

### Average precision

Average precision is the area under the precision-recall curve. It asks how clean the top of the list is. The value for guessing is the share of the positive class, so 0.30 is weak if half of the cases are positive and very good if 1% are. Always say what guessing would score.

### Calibration and the Brier score

If a model says 30% for many cases, about 30% of them should come true. Then it is calibrated. The Brier score is the average of (probability - outcome)², and lower is better. Check it whenever you use the probability itself and not only the order.

### More than two classes

Accuracy works if the classes are about equally common, as with the digits. Otherwise compute precision and recall per class. The macro average gives each class the same weight, however rare it is.

## Ranking

For a list of suggestions, only the top counts.

- **Precision@10**: the share of the ten suggestions that were right.
- **Recall@10**: the share of all right items that made it into the ten.
- **Hit rate@10**: the share of users with at least one right item in the ten.

See [Project 7](../projects/07-movie-recommendations.md#day-3-how-to-score-a-list).

## Which one?

| Situation | Start with |
|---|---|
| Predict a number | MAE, and look at RMSE |
| Yes or no, both about equally common | Accuracy and the confusion matrix |
| Yes or no, one is rare | Average precision, then precision and recall at your threshold |
| You act on the probability | Brier score and a calibration curve |
| You can only handle the top k | Precision@k |

More with code: [Model Evaluation](https://pocket-ml.vercel.app/#/evaluation) and its table [which metric when](https://pocket-ml.vercel.app/#/evaluation/which-metric-when).

---
title: "Project 3: Spam messages"
description: Turn text into numbers and build a spam filter for text messages.
---

# Project 3: Spam messages

[Open in Colab](https://colab.research.google.com/github/404rush/ml-0-to-100/blob/main/notebooks/03-spam-messages.ipynb) · [Starter notebook](https://github.com/404rush/ml-0-to-100/blob/main/notebooks/03-spam-messages.ipynb) · [Solution notebook](https://github.com/404rush/ml-0-to-100/blob/main/solutions/03-spam-messages.ipynb) · [Solution as .py](https://github.com/404rush/ml-0-to-100/blob/main/solutions/03-spam-messages.py)

| | |
|---|---|
| You build | A function that takes a message and says how likely it is to be spam |
| You learn | Tokens, bag of words, TF-IDF, Naive Bayes, choosing a threshold for precision |
| Data | SMS Spam Collection, 5,574 text messages |
| Time | 5 to 7 days, about an hour a day |
| Before this | [Project 2](02-customer-churn.md). You need precision, recall and thresholds |

Until now each row was a set of numbers and categories. A text message is neither. This project is about the missing step, which is turning text into columns. After that you can use the same classifiers as before. Work with text is called natural language processing, or NLP.

The messages are real. Most are from Britain and Singapore in the 2000s, and some are rude or sexual, because spam often is.

---

## Day 1: Load and look

```python
import csv

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA = "https://raw.githubusercontent.com/404rush/ml-0-to-100/main/data/"

messages = pd.read_csv(
    DATA + "sms_spam.tsv",
    sep="\t",
    header=None,
    names=["label", "text"],
    quoting=csv.QUOTE_NONE,
)

print(messages.shape)
print(messages["label"].value_counts())
print(messages["text"].iloc[0])
```

```text title="Output"
(5574, 2)
label
ham     4827
spam     747
Name: count, dtype: int64
Go until jurong point, crazy.. Available only in bugis n great world la e buffet... Cine there got amore wat...
```

"Ham" means a normal message.

- `sep="\t"` says that a tab separates the two columns.
- `header=None` and `names` are needed because the file has no header line.
- `quoting=csv.QUOTE_NONE` tells pandas to treat quotation marks as normal characters.

The last setting is easy to miss. Without it, pandas thinks a `"` opens a quoted cell and glues several messages into one. You would get 5,572 rows and no error.

### Task 1.1: Look for duplicates

Count the duplicate rows. Think about what they do to a train and test split, then remove them.

<details markdown="1">
<summary>Solution</summary>

```python
print("Duplicates:", messages.duplicated().sum())

messages = messages.drop_duplicates().reset_index(drop=True)
print("Left:", len(messages))
print("Spam share:", round((messages["label"] == "spam").mean(), 3))
```

```text title="Output"
Duplicates: 403
Left: 5171
Spam share: 0.126
```

If the same message is in training and in test, the model has already seen the answer. That is leakage. So remove duplicates before you split.

`reset_index(drop=True)` numbers the rows from 0 again.

</details>

### Task 1.2: Split

Make `X_train`, `X_test`, `y_train` and `y_test`. `X` is the text column and `y` is 1 for spam. Use `test_size=0.2`, `random_state=42` and `stratify`.

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.model_selection import train_test_split

X = messages["text"]
y = (messages["label"] == "spam").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(len(X_train), "training messages,", len(X_test), "test messages")
```

```text title="Output"
4136 training messages, 1035 test messages
```

Here `X` is a single column of text, without the double brackets you used before. The text tools of scikit-learn expect it that way.

</details>

### Task 1.3: How do spam messages differ?

For the training messages, compare the average length and the share that contains a digit, for spam and ham.

<details markdown="1">
<summary>Hint</summary>

`X_train.str.len()` gives the length of each text. `X_train.str.contains(r"\d")` checks for a digit. `\d` is a regular expression that means "any digit".

</details>

<details markdown="1">
<summary>Solution</summary>

```python
look = pd.DataFrame({
    "spam": y_train,
    "length": X_train.str.len(),
    "has_digit": X_train.str.contains(r"\d"),
})
print(look.groupby("spam").mean().round(2))

plt.figure(figsize=(8, 4))
sns.histplot(data=look[look["length"] < 300], x="length", hue="spam", bins=40,
             stat="density", common_norm=False)
plt.title("Message length, ham (0) and spam (1)")
plt.xlabel("Characters")
plt.show()
```

![Histogram of message length. Spam piles up near 160 characters](../assets/figures/p03-length.png)

```text title="Output"
      length  has_digit
spam
0      70.97       0.16
1     137.74       0.94
```

Almost every spam message has a digit (a phone number or a prize amount), and spam is often close to 160 characters, the limit of one text message. Spammers use all the space they pay for.

`stat="density"` with `common_norm=False` scales both groups to the same area, so you can compare the shapes even though there is much less spam.

Regular expressions are worth learning for text work. See the [regex sheet](https://pocket-ml.vercel.app/#/regex/core-syntax).

</details>

---

## Day 2: From text to a table

A model needs numbers. The simplest way is to count words.

1. Split each message into words. The pieces are called tokens.
2. Collect all different tokens. This is the vocabulary, and each one becomes a column.
3. For each message, write down how often each token occurs.

```python
from sklearn.feature_extraction.text import CountVectorizer

small = ["Free prize, call now", "call me now now", "are you free today"]

counter = CountVectorizer()
counts = counter.fit_transform(small)

print(pd.DataFrame(counts.toarray(), columns=counter.get_feature_names_out()))
```

```text title="Output"
   are  call  free  me  now  prize  today  you
0    0     1     1   0    1      1      0    0
1    0     1     0   1    2      0      0    0
2    1     0     1   0    0      0      1    1
```

This is called a bag of words, because the order of the words is lost. "dog bites man" and "man bites dog" get the same row. For spam that hardly matters, since the words themselves give it away.

`CountVectorizer` also turned everything into lower case and dropped the comma. By default it drops words with a single letter too.

### Task 2.1: Words the vectorizer has never seen

Use the fitted `counter` to transform the message `"Win a free holiday"`. What happens to "win" and "holiday"?

<details markdown="1">
<summary>Hint</summary>

Use `transform`, not `fit_transform`. `fit_transform` would build a new vocabulary.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
new_counts = counter.transform(["Win a free holiday"])
print(pd.DataFrame(new_counts.toarray(), columns=counter.get_feature_names_out()))
```

```text title="Output"
   are  call  free  me  now  prize  today  you
0    0     0     1   0    0      0      0    0
```

They are ignored. The columns were fixed when you called `fit`, so only "free" is counted. That is also why the vectorizer must learn from training messages only.

</details>

### Task 2.2: The real vocabulary

Fit a new `CountVectorizer` on `X_train`. How many columns do you get, and what share of the table is not zero?

<details markdown="1">
<summary>Hint</summary>

The result has a `.shape`, and `.nnz` is the number of cells that are not zero.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
real_counter = CountVectorizer()
real_counts = real_counter.fit_transform(X_train)

rows, columns = real_counts.shape
print("Columns:", columns)
print(f"Cells that are not zero: {real_counts.nnz / (rows * columns):.3%}")
```

```text title="Output"
Columns: 7669
Cells that are not zero: 0.172%
```

Thousands of columns, nearly all zeros, because one message uses about a dozen words. scikit-learn stores only the cells that are not zero. That is called a sparse matrix, and it is why this fits in memory. Avoid `toarray()` on real data, since it writes out every zero.

</details>

---

## Day 3: Naive Bayes

Naive Bayes asks two questions: how common is each word in spam, and how common is it in ham? "Prize" appears often in spam and hardly ever in ham, so it pushes the answer towards spam. The model multiplies these hints for all words in a message, together with the overall share of spam.

It is called naive because it treats every word as independent of the others. That is not true ("prize" and "win" go together), but it works well for text and is very fast.

First, a baseline and an evaluation function. As in Project 2, all comparing happens inside the training data.

```python
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

results = {}


def evaluate(name, model):
    scores = cross_validate(
        model, X_train, y_train, cv=5, n_jobs=-1,
        scoring=("accuracy", "precision", "recall", "average_precision"),
    )
    results[name] = {
        "accuracy": scores["test_accuracy"].mean(),
        "precision": scores["test_precision"].mean(),
        "recall": scores["test_recall"].mean(),
        "avg_precision": scores["test_average_precision"].mean(),
    }
    print(name, {metric: round(float(value), 3) for metric, value in results[name].items()})


evaluate("Random guesses", make_pipeline(
    CountVectorizer(), DummyClassifier(strategy="stratified", random_state=42)))
evaluate("Naive Bayes, counts", make_pipeline(CountVectorizer(), MultinomialNB()))
```

```text title="Output"
Random guesses {'accuracy': 0.772, 'precision': 0.13, 'recall': 0.142, 'avg_precision': 0.127}
Naive Bayes, counts {'accuracy': 0.984, 'precision': 0.967, 'recall': 0.904, 'avg_precision': 0.955}
```

The baseline here guesses at random with the right share of spam. Look at its accuracy. More than three quarters of the answers are right, with no skill at all.

Average precision is the area under the precision-recall curve. Like ROC-AUC it covers all thresholds, but it only looks at how well the rare class is found. Guessing scores the share of spam, about 0.13, and not 0.5. More on the [metrics page](../theory/metrics.md#average-precision).

### Task 3.1: The words that shout spam

Train the pipeline and list the 15 words with the strongest push towards spam.

<details markdown="1">
<summary>Hint</summary>

`feature_log_prob_` has one row per class, with the logarithm of how common each word is in that class. Row 1 minus row 0 is large for words that are much more common in spam.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
word_model = make_pipeline(CountVectorizer(), MultinomialNB())
word_model.fit(X_train, y_train)

words = word_model[0].get_feature_names_out()
push = word_model[1].feature_log_prob_[1] - word_model[1].feature_log_prob_[0]

strongest = pd.Series(push, index=words).sort_values(ascending=False)
print(strongest.head(15).round(1))
```

```text title="Output"
claim         5.3
prize         5.2
150p          4.8
nokia         4.8
co            4.6
tone          4.6
www           4.6
18            4.6
500           4.5
guaranteed    4.5
1000          4.4
cs            4.3
uk            4.3
awarded       4.2
150ppm        4.2
dtype: float64
```

"claim" and "prize" are no surprise. `150p` and `18` come from the small print about prices and age limits, and "nokia" and "tone" from offers for phones and ringtones. The list says more about British spam in the 2000s than about spam in general, which you should remember when you read the limits at the end.

</details>

---

## Day 4: TF-IDF and logistic regression

Counting treats every word alike. "you" appears in more than a quarter of all messages and says little, while "claim" is rare and says a lot. TF-IDF corrects this:

- TF, term frequency: how often the word occurs in this message.
- IDF, inverse document frequency: a weight that is large for words found in few messages.

The value is TF × IDF. Common words shrink, rare ones grow.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

tfidf = TfidfVectorizer()
values = tfidf.fit_transform(small)
print(pd.DataFrame(values.toarray(), columns=tfidf.get_feature_names_out()).round(2))
```

```text title="Output"
    are  call  free    me   now  prize  today   you
0  0.00  0.46  0.46  0.00  0.46    0.6   0.00  0.00
1  0.00  0.39  0.00  0.51  0.77    0.0   0.00  0.00
2  0.53  0.00  0.40  0.00  0.00    0.0   0.53  0.53
```

In the first message, "prize" now has a higher value than "free", "call" and "now", because it appears in only one of the three messages.

### Task 4.1: Compare

Evaluate these three and print a table with all results. Each one changes a single thing, so that you can see what helped:

1. TF-IDF with `LogisticRegression(max_iter=1000)`
2. The same with `C=30`
3. The same with `C=30`, and pairs of words as well: `TfidfVectorizer(ngram_range=(1, 2))`

<details markdown="1">
<summary>Hint</summary>

`C` controls how freely the model may use large weights. A small `C` keeps weights small (more regularisation), a large `C` lets the model follow the training data more closely.

From scikit-learn 1.10 on, this setting is called `alpha`, and it is the other way round: `alpha` is 1 divided by `C`. If you see a `FutureWarning` about `C`, write `alpha=1/30` in place of `C=30`. The results are the same.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
evaluate("Logistic, TF-IDF", make_pipeline(
    TfidfVectorizer(), LogisticRegression(max_iter=1000)))
evaluate("Logistic, C=30", make_pipeline(
    TfidfVectorizer(), LogisticRegression(C=30, max_iter=1000)))
evaluate("Logistic, pairs, C=30", make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=30, max_iter=1000)))

print()
print(pd.DataFrame(results).T.round(3))
```

```text title="Output"
Logistic, TF-IDF {'accuracy': 0.965, 'precision': 0.992, 'recall': 0.73, 'avg_precision': 0.967}
Logistic, C=30 {'accuracy': 0.983, 'precision': 0.975, 'recall': 0.887, 'avg_precision': 0.972}
Logistic, pairs, C=30 {'accuracy': 0.984, 'precision': 0.968, 'recall': 0.9, 'avg_precision': 0.976}

                       accuracy  precision  recall  avg_precision
Random guesses            0.772      0.130   0.142          0.127
Naive Bayes, counts       0.984      0.967   0.904          0.955
Logistic, TF-IDF          0.965      0.992   0.730          0.967
Logistic, C=30            0.983      0.975   0.887          0.972
Logistic, pairs, C=30     0.984      0.968   0.900          0.976
```

With the default `C=1` the model holds back so much that it misses more than a quarter of the spam. `C=30` brings most of the gain. The pairs add a little more, because a pair such as "call now" keeps some of the word order that a bag of words throws away.

All the real models have an accuracy above 0.96. The differences show in precision and recall.

</details>

---

## Day 5: Choose the threshold

In a spam filter the two errors are very different. A spam message in the inbox is a small annoyance. A real message in the spam folder can mean a missed job interview. So this filter must have high precision, and you accept that some spam gets through.

### Task 5.1: Find the threshold

The goal is a precision of at least 0.99 on the training messages. Use the logistic model with pairs. Get honest probabilities with `cross_val_predict`, then find the lowest threshold that reaches the goal.

Later steps use `spam_model` (the pipeline) and `threshold`.

<details markdown="1">
<summary>Hint</summary>

`precision_recall_curve(y_train, probabilities)` returns three arrays: precision, recall and thresholds. The first two have one extra value at the end, so use `precision[:-1]`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import cross_val_predict

spam_model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=30, max_iter=1000)
)
probabilities = cross_val_predict(
    spam_model, X_train, y_train, cv=5, method="predict_proba"
)[:, 1]

precision, recall, thresholds = precision_recall_curve(y_train, probabilities)
good_enough = precision[:-1] >= 0.99
position = good_enough.argmax()
threshold = float(thresholds[position])

print(f"Threshold: {threshold:.2f}")
print(f"Precision: {precision[position]:.3f}")
print(f"Recall:    {recall[position]:.3f}")

plt.figure(figsize=(7, 5))
plt.plot(recall, precision)
plt.scatter(recall[position], precision[position], color="black", zorder=3, label="Chosen point")
plt.title("Precision and recall at every threshold")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.show()
```

![Precision-recall curve with the chosen point near the upper right corner](../assets/figures/p03-threshold.png)

```text title="Output"
Threshold: 0.77
Precision: 0.991
Recall:    0.837
```

`argmax()` on a list of `True` and `False` returns the position of the first `True`. The thresholds are sorted from low to high, so that is the lowest one that is good enough.

At this threshold about 1 in 100 messages in the spam folder is a real one, and the filter still catches most of the spam.

</details>

---

## Day 6: Final test and a usable function

### Task 6.1: Test once

Train `spam_model` on all training messages, apply `threshold` to the test messages, and print precision, recall and the confusion matrix.

Later steps use `test_spam`, with 1 for each test message that the filter calls spam and 0 for the others.

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.metrics import confusion_matrix, precision_score, recall_score

spam_model.fit(X_train, y_train)
test_probabilities = spam_model.predict_proba(X_test)[:, 1]
test_spam = (test_probabilities >= threshold).astype(int)

print("Precision:", round(precision_score(y_test, test_spam), 3))
print("Recall:   ", round(recall_score(y_test, test_spam), 3))
print(confusion_matrix(y_test, test_spam))
```

```text title="Output"
Precision: 1.0
Recall:    0.817
[[904   0]
 [ 24 107]]
```

Rows are the truth and columns are the answer, ham first. The number in the upper right is what you care about most: real messages that landed in the spam folder.

The test set has only about 130 spam messages, so one message changes precision by almost one point. Read 0.98 or 1.00 as "very high".

</details>

### Task 6.2: Read the misses

Print a few of the spam messages that the filter let through, shortened to 100 characters. What do they have in common?

<details markdown="1">
<summary>Solution</summary>

```python
missed = X_test[(y_test == 1) & (test_spam == 0)]
print(len(missed), "spam messages got through")

for text in missed.iloc[2:7]:
    print("-", text[:100])
```

```text title="Output"
24 spam messages got through
- You will recieve your tone within the next 24hrs. For Terms and conditions please see Channel U Tele
- Burger King - Wanna play footy at a top stadium? Get 2 Burger King before 1st Sept and go Large or S
- Xmas & New Years Eve tickets are now on sale from the club, during the day from 10am till 8pm, and o
- RECPT 1/3. You have ordered a Ringtone. Your order is being processed...
- ringtoneking 84484
```

These read like an order confirmation or an advert from a real shop, without the usual "claim your prize". Go through the whole list and you will also find messages where the label itself is doubtful. Someone complaining about ringtone costs was marked as spam, for example.

Reading the errors tells you more than any score. It shows you what to try next, such as a feature for phone numbers.

`iloc[2:7]` picks rows by position, from the third to the seventh.

</details>

### Task 6.3: Wrap it in a function

Write `check_message(text)` that returns `"spam"` or `"ham"` and the probability. Try it on four messages you make up.

<details markdown="1">
<summary>Hint</summary>

The pipeline expects a list of texts, even for one message: `spam_model.predict_proba([text])`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
def check_message(text):
    probability = float(spam_model.predict_proba([text])[0, 1])
    label = "spam" if probability >= threshold else "ham"
    return label, round(probability, 3)


examples = [
    "Congratulations! You have won a free prize. Call 09061234567 now to claim",
    "Are we still on for lunch tomorrow?",
    "Your parcel is held. Pay the customs fee here: bit.ly/x9z",
    "Free tonight? Call me when you get home",
]

for text in examples:
    print(check_message(text), text)
```

```text title="Output"
('spam', 1.0) Congratulations! You have won a free prize. Call 09061234567 now to claim
('ham', 0.006) Are we still on for lunch tomorrow?
('ham', 0.026) Your parcel is held. Pay the customs fee here: bit.ly/x9z
('ham', 0.023) Free tonight? Call me when you get home
```

The parcel message is a very common scam today and the filter lets it pass. Nobody sent such messages when this data was collected, so "parcel" and "customs" mean nothing to the model. The world changed after training. This is called drift, and it is why real spam filters are trained again all the time.

</details>

---

<details markdown="1">
<summary>Optional: characters instead of words</summary>

Spammers write "fr33" or "w1n" to fool word lists. You can cut text into short runs of characters instead of words.

```python
evaluate("Logistic, characters", make_pipeline(
    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2),
    LogisticRegression(C=30, max_iter=1000),
))
```

```text title="Output"
Logistic, characters {'accuracy': 0.989, 'precision': 0.996, 'recall': 0.916, 'avg_precision': 0.985}
```

`char_wb` makes pieces of 2 to 5 characters inside word boundaries, and `min_df=2` drops pieces found in one message only. Compare the average precision with your table. The characters do at least as well as the words here, because pieces such as digits and currency signs count too. The cost is many more columns and slower training.

</details>

---

## Common mistakes

| Mistake | What goes wrong |
|---|---|
| Fitting the vectorizer on all messages | The vocabulary leaks from the test set |
| Calling `fit_transform` on new text | The columns change and the model breaks or gives nonsense |
| Keeping duplicates | The same message is in training and test |
| Removing all digits and symbols as "cleaning" | You throw away the best spam signals. Clean only what a score tells you to |
| Using 0.5 as threshold without thinking | Too many real messages in the spam folder |

## Check yourself

<details markdown="1">
<summary>What does a bag of words lose?</summary>

The order of the words. Pairs of words (`ngram_range=(1, 2)`) bring a small part of it back.

</details>

<details markdown="1">
<summary>What does IDF do?</summary>

It lowers the weight of words that appear in many messages and raises the weight of rare ones.

</details>

<details markdown="1">
<summary>Why did we pick the threshold for precision, when Project 2 went for recall?</summary>

The costs are the other way round. Here a false positive (a real message in the spam folder) hurts more. In Project 2 a false negative (a missed leaver) did.

</details>

<details markdown="1">
<summary>What happens with a message in Hindi?</summary>

Almost no word is in the vocabulary, so the row is nearly all zeros and the model falls back on its starting value. It learned from English messages and knows nothing about other languages.

</details>

## Limits of this model

- The messages are more than ten years old, mostly in English, and from a few countries.
- Spam that avoids the usual words gets through.
- You removed exact copies, but near-copies are still there. The same advert with another phone number can be in training and in the test, so the score is a little too good.
- Private messages are personal data. The people who collected this set asked volunteers or used public sources. Do the same: never train on private messages without permission.

## Checklist

- [ ] I loaded all 5,574 messages, not 5,572
- [ ] I removed duplicates before splitting
- [ ] I can explain a bag of words and TF-IDF with a small example
- [ ] I trained Naive Bayes and logistic regression on text
- [ ] I looked at the words that drive the model
- [ ] I chose a threshold for a precision goal
- [ ] I read the messages the filter got wrong
- [ ] I wrote a function that checks a new message

## Try more

- Before you look for duplicates, turn the text into lower case and every digit into `0`. How many more copies do you find, and what happens to the recall?
- Add a feature for the length of the message, or whether it has a digit, next to the TF-IDF columns. `FeatureUnion` in scikit-learn can join them.
- Collect 20 spam messages from your own phone. How many does the filter catch?
- Continue with the [Support Ticket Router](https://pocket-ml.vercel.app/#/tickets) in Pocket ML, a text project with several classes.

## Data and sources

SMS Spam Collection. Almeida, T. and Hidalgo, J. (2011), UCI Machine Learning Repository, [doi.org/10.24432/C5CC84](https://doi.org/10.24432/C5CC84). Licence: CC BY 4.0. The copy in this repo is unchanged.

Pocket ML sheets for this project: [NLP & Text](https://pocket-ml.vercel.app/#/nlp), [bag of words and TF-IDF](https://pocket-ml.vercel.app/#/nlp/bag-of-words-tf-idf).

Next: [Project 4, handwritten digits](04-handwritten-digits.md)

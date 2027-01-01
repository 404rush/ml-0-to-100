---
title: "Project 4: Handwritten digits"
description: Read handwritten digits from images, first with nearest neighbours and then with your first neural network.
---

# Project 4: Handwritten digits

[Open in Colab](https://colab.research.google.com/github/404rush/ml-0-to-100/blob/main/notebooks/04-handwritten-digits.ipynb) · [Starter notebook](https://github.com/404rush/ml-0-to-100/blob/main/notebooks/04-handwritten-digits.ipynb) · [Solution notebook](https://github.com/404rush/ml-0-to-100/blob/main/solutions/04-handwritten-digits.ipynb) · [Solution as .py](https://github.com/404rush/ml-0-to-100/blob/main/solutions/04-handwritten-digits.py)

| | |
|---|---|
| You build | A model that reads a handwritten digit from an image |
| You learn | Images as numbers, ten classes at once, k-nearest neighbours, neural networks, epochs, learning curves |
| Data | A small 8 × 8 set to start with, then MNIST with 28 × 28 pixels |
| Time | 7 to 9 days, about an hour a day |
| Before this | [Project 2](02-customer-churn.md). [Day 5 of Project 1](01-california-housing.md#day-5-how-a-model-learns) helps too |

Post offices and banks have used programs like this one for decades to read postcodes and cheques. For you it is the first step into computer vision and the first time you train a neural network.

The main path needs only scikit-learn. A version with Keras is at the end as an extra.

---

## Day 1: An image is a table of numbers

scikit-learn comes with a small set of digits, so nothing has to be downloaded.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

digits = load_digits()

print("Images:", digits.images.shape)
print("Label of the first image:", digits.target[0])
print(digits.images[0].astype(int))
```

```text title="Output"
Images: (1797, 8, 8)
Label of the first image: 0
[[ 0  0  5 13  9  1  0  0]
 [ 0  0 13 15 10 15  5  0]
 [ 0  3 15  2  0 11  8  0]
 [ 0  4 12  0  0  8  8  0]
 [ 0  5  8  0  0  9  8  0]
 [ 0  4 11  0  1 12  7  0]
 [ 0  2 14  5 10 12  0  0]
 [ 0  0  6 13 10  0  0  0]]
```

There are 1,797 images of 8 by 8 pixels. Each pixel is a number from 0 (empty) to 16 (full ink). Squint at the numbers and you can see a zero, a ring of large values around an empty middle.

### Task 1.1: Draw some digits

Show the first ten images in one row, with the label above each.

<details markdown="1">
<summary>Hint</summary>

`plt.subplots(1, 10)` gives a list of ten small charts, called axes. `axis.imshow(image, cmap="gray_r")` draws a table of numbers as a picture.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
fig, axes = plt.subplots(1, 10, figsize=(12, 1.8))

for axis, image, label in zip(axes, digits.images, digits.target):
    axis.imshow(image, cmap="gray_r")
    axis.set_title(label)
    axis.axis("off")

plt.show()
```

![Ten small pixelated digits from 0 to 9](../assets/figures/p04-small-digits.png)

`zip` walks through several lists side by side and stops when the shortest one ends. `gray_r` is a grey scale in reverse, so ink is dark.

</details>

### From image to row

The models you know want one row per example. So you flatten each image: write its 8 rows of 8 pixels one after another as a single row of 64 numbers. `digits.data` already holds the flat version.

```python
print(digits.data.shape)
print((digits.data[0] == digits.images[0].reshape(64)).all())
```

```text title="Output"
(1797, 64)
True
```

Flattening throws away which pixels are neighbours above and below each other. Models still do well on digits. The extra at the end uses a network that keeps the shape.

---

## Day 2: Nearest neighbours

k-nearest neighbours, or kNN, is a very simple idea. To read a new image, find the `k` training images that look most like it and take a vote. "Looks like" means the distance between the two rows of pixels: subtract them, square, add up, take the root.

There is no real training. The model only stores the images and does all the work when you ask.

### Task 2.1: Your first image classifier

Split `digits.data` and `digits.target` (test size 0.2, `random_state=42`, stratified) into `X_small_train`, `X_small_test`, `y_small_train` and `y_small_test`. Score a `KNeighborsClassifier` with `n_neighbors` of 1, 3, 5 and 15, using 5-fold cross-validation.

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier

X_small_train, X_small_test, y_small_train, y_small_test = train_test_split(
    digits.data, digits.target, test_size=0.2, random_state=42, stratify=digits.target
)

for k in [1, 3, 5, 15]:
    accuracy = cross_val_score(
        KNeighborsClassifier(n_neighbors=k), X_small_train, y_small_train, cv=5
    ).mean()
    print(f"k = {k:2d}  accuracy {accuracy:.3f}")
```

```text title="Output"
k =  1  accuracy 0.990
k =  3  accuracy 0.988
k =  5  accuracy 0.987
k = 15  accuracy 0.976
```

With `k=1` a single odd neighbour decides. With a large `k`, neighbours that are not very similar get a vote as well. Small values work best here.

Accuracy is a fair metric this time, because all ten digits are about equally common. Guessing would be right 10% of the time.

</details>

---

## Day 3: MNIST

These images are easy. MNIST is the classic set: 70,000 digits written by American high school students and office workers, in 28 × 28 pixels, with values from 0 to 255.

```python
from sklearn.datasets import fetch_openml

mnist = fetch_openml("mnist_784", version=1, as_frame=False,
                     parser="pandas", read_csv_kwargs={"dtype": "int64"})

pixels = mnist.data
labels = mnist.target

print(pixels.shape, labels.shape)
print("Pixel values from", pixels.min(), "to", pixels.max())
```

```text title="Output"
(70000, 784) (70000,)
Pixel values from 0 to 255
```

The download takes from a few seconds to a few minutes. scikit-learn keeps a copy for next time. `read_csv_kwargs` tells pandas that every value in the file is a whole number. Without it, some versions read the labels as text such as `"5"`, and others stop with an error.

### Three parts

Until now you used cross-validation. With this much data and slower models, one fixed validation set is enough. You split into three parts:

- the training set, to fit the model
- the validation set, to compare models and settings
- the test set, for the very end

MNIST has an official split. The first 60,000 images are for training and the last 10,000 are the test set, written by other people. To keep the waiting short, take 12,000 training images and 5,000 for validation.

```python
from sklearn.model_selection import train_test_split

official_train = pixels[:60000] / 255
official_labels = labels[:60000]

X_test = pixels[60000:] / 255
y_test = labels[60000:]

X_train, X_val, y_train, y_val = train_test_split(
    official_train, official_labels,
    train_size=12000, test_size=5000, random_state=42, stratify=official_labels,
)

print("Training:  ", X_train.shape)
print("Validation:", X_val.shape)
print("Test:      ", X_test.shape)
```

```text title="Output"
Training:   (12000, 784)
Validation: (5000, 784)
Test:       (10000, 784)
```

Dividing by 255 brings all pixels between 0 and 1. Neural networks learn badly from large inputs. This is not leakage, because 255 is the highest value a pixel can have in any image and was not learned from the data.

### Task 3.1: Look at the variety

Draw 20 training images of the digit 7 in two rows.

<details markdown="1">
<summary>Hint</summary>

`X_train[y_train == 7][:20]` picks them. Each has to be turned back into a square with `.reshape(28, 28)`. `axes.ravel()` turns the two rows of charts into one list.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
sevens = X_train[y_train == 7][:20]

fig, axes = plt.subplots(2, 10, figsize=(12, 2.8))
for axis, image in zip(axes.ravel(), sevens):
    axis.imshow(image.reshape(28, 28), cmap="gray_r")
    axis.axis("off")
plt.show()
```

![Twenty handwritten sevens in different styles, some with a bar through the middle](../assets/figures/p04-sevens.png)

Some lean, some have a bar through the middle, some could be a 1. You could not write rules for all of them by hand.

</details>

### Task 3.2: Two baselines

1. What accuracy do you get by always answering with the most common digit?
2. What does kNN with `n_neighbors=3` score on the validation set?

<details markdown="1">
<summary>Solution</summary>

```python
import time

from sklearn.neighbors import KNeighborsClassifier

most_common = np.bincount(y_train).argmax()
print(f"Always {most_common}: {(y_val == most_common).mean():.3f}")

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

start = time.perf_counter()
knn_accuracy = knn.score(X_val, y_val)
seconds = time.perf_counter() - start
print(f"kNN: {knn_accuracy:.3f}")
```

```text title="Output"
Always 1: 0.112
kNN: 0.951
```

`np.bincount` counts how often each number occurs, and `argmax` gives the position of the largest count.

kNN is very good and has a real weakness. For each new image it compares against all 12,000 stored ones, so it is slow to answer and needs all the training data in memory. Print `seconds` to see how long 5,000 images take on your computer.

</details>

---

## Day 4: What a neural network is

You already know its smallest part. In logistic regression, each input is multiplied by a weight, everything is added up, and the sum is squeezed. That unit is called a neuron.

A neural network puts many neurons next to each other in a layer and passes their outputs to the next layer:

1. The input layer holds the 784 pixels.
2. The hidden layer has, say, 100 neurons. Each looks at all pixels with its own weights, so each can react to a different stroke or shape.
3. The output layer has 10 neurons, one per digit. Their values become ten probabilities that add up to 1. The highest one is the answer.

Between the layers sits a small function called ReLU, which replaces negative numbers by 0. It looks like nothing, but it matters. Without it, two layers of adding and multiplying collapse into one, and the network could only draw straight lines.

Training is the gradient descent from [Project 1, Day 5](01-california-housing.md#day-5-how-a-model-learns), with two practical changes:

| Word | Meaning |
|---|---|
| Batch | A small group of images, for example 200. The weights change after each batch, so one pass over the data brings many small steps |
| Batch size | How many images are in a batch |
| Epoch | One full pass over all training images |

The way of working out the gradient through several layers is called backpropagation. The library does it for you.

### Task 4.1: Count the weights

A network has 784 inputs, one hidden layer of 100 neurons and 10 outputs. Each neuron has one weight per input plus one bias. How many numbers does training have to find?

<details markdown="1">
<summary>Solution</summary>

- Hidden layer: 784 × 100 weights + 100 biases = 78,500
- Output layer: 100 × 10 weights + 10 biases = 1,010
- Together: 79,510

There are more weights than training images. So the network could memorise the training set, and you have to watch for overfitting.

</details>

---

## Day 5: Train it and watch it learn

`MLPClassifier` is the neural network in scikit-learn. MLP stands for multi-layer perceptron, an old name for this kind of network. Usually you call `fit` and wait. Here you go one epoch at a time with `partial_fit`, to see what happens.

```python
from sklearn.neural_network import MLPClassifier

network = MLPClassifier(
    hidden_layer_sizes=(100,),
    batch_size=200,
    learning_rate_init=0.001,
    random_state=42,
)

train_scores = []
val_scores = []

for epoch in range(1, 31):
    network.partial_fit(X_train, y_train, classes=np.arange(10))
    train_scores.append(network.score(X_train, y_train))
    val_scores.append(network.score(X_val, y_val))

    if epoch in (1, 5, 10, 20, 30):
        print(f"epoch {epoch:2d}  training {train_scores[-1]:.3f}  validation {val_scores[-1]:.3f}")
```

```text title="Output"
epoch  1  training 0.879  validation 0.872
epoch  5  training 0.942  validation 0.928
epoch 10  training 0.964  validation 0.938
epoch 20  training 0.988  validation 0.949
epoch 30  training 0.997  validation 0.949
```

- `hidden_layer_sizes=(100,)` is one hidden layer with 100 neurons. `(100, 50)` would be two layers.
- `learning_rate_init` is the size of the steps.
- `classes` lists all possible answers. `partial_fit` needs it because one batch may not contain every digit.

### Task 5.1: The learning curve

Draw both lists of scores against the epoch. From which epoch on does more training stop helping?

<details markdown="1">
<summary>Solution</summary>

```python
epochs = range(1, len(train_scores) + 1)

plt.figure(figsize=(8, 4.5))
plt.plot(epochs, train_scores, label="Training")
plt.plot(epochs, val_scores, label="Validation")
plt.title("Learning curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()
```

![Learning curve. Training accuracy goes to 1 while validation accuracy flattens out](../assets/figures/p04-curve.png)

Both lines rise fast. Around epoch 20 the validation line goes flat, while the training line climbs on towards 1.0. After that point the network mostly memorises.

</details>

### Early stopping

You can let the model stop by itself. With `early_stopping=True` it keeps 10% of the training images aside, checks them after each epoch, and stops when they have not improved for ten epochs.

```python
stopping_network = MLPClassifier(
    hidden_layer_sizes=(100,), batch_size=200, early_stopping=True,
    max_iter=100, random_state=42,
)
stopping_network.fit(X_train, y_train)

print("Stopped after", stopping_network.n_iter_, "epochs")
print("Validation accuracy:", round(stopping_network.score(X_val, y_val), 3))
```

```text title="Output"
Stopped after 69 epochs
Validation accuracy: 0.951
```

For networks, `max_iter` is the largest number of epochs.

### Task 5.2: Change the network

Train networks with one hidden layer of 20, 100 and 300 neurons, with early stopping. Compare their validation accuracy. Keep the best one as `best_network`.

<details markdown="1">
<summary>Solution</summary>

```python
best_network = None
best_accuracy = 0

for neurons in [20, 100, 300]:
    candidate = MLPClassifier(
        hidden_layer_sizes=(neurons,), batch_size=200, early_stopping=True,
        max_iter=100, random_state=42,
    )
    candidate.fit(X_train, y_train)
    accuracy = candidate.score(X_val, y_val)
    print(f"{neurons:3d} neurons: {accuracy:.3f}")

    if accuracy > best_accuracy:
        best_network = candidate
        best_accuracy = accuracy
```

```text title="Output"
 20 neurons: 0.929
100 neurons: 0.951
300 neurons: 0.959
```

20 neurons are too few to describe ten digits well. Going from 100 to 300 brings less than going from 20 to 100, and training takes longer.

</details>

---

## Day 6: Final test and mistakes

### Task 6.1: Test and confusion matrix

Score `best_network` on the test set. Then draw the confusion matrix. Which two digits are mixed up most often?

Later steps use `predictions`, the answers for the test set.

<details markdown="1">
<summary>Hint</summary>

To find the largest mistake, compute `confusion_matrix(y_test, predictions)`, set the diagonal to 0 with `np.fill_diagonal(matrix, 0)`, and look for the maximum.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

predictions = best_network.predict(X_test)
print("Test accuracy:", round((predictions == y_test).mean(), 4))
print("Wrong:", (predictions != y_test).sum(), "of", len(y_test))

fig, axis = plt.subplots(figsize=(7, 6.5))
ConfusionMatrixDisplay.from_predictions(y_test, predictions, cmap="Blues", colorbar=False, ax=axis)
plt.title("Digits in the test set")
plt.show()

mistakes = confusion_matrix(y_test, predictions)
np.fill_diagonal(mistakes, 0)
true_digit, read_as = np.unravel_index(mistakes.argmax(), mistakes.shape)
print(f"Most common mistake: a {true_digit} read as {read_as}, {mistakes.max()} times")
```

![Confusion matrix with ten rows and columns. Almost everything is on the diagonal](../assets/figures/p04-confusion.png)

```text title="Output"
Test accuracy: 0.9629
Wrong: 371 of 10000
Most common mistake: a 2 read as 8, 18 times
```

The matrix now has ten rows instead of two, and you read it the same way. Rows are the truth, columns are the answer, and everything off the diagonal is a mistake. `np.unravel_index` turns a position in the flattened table back into a row and a column.

</details>

### Task 6.2: Look at the mistakes

Show ten test images that the network got wrong. Put the true digit and the answer above each. Would you have read them correctly?

<details markdown="1">
<summary>Solution</summary>

```python
wrong = np.flatnonzero(predictions != y_test)[:10]

fig, axes = plt.subplots(1, 10, figsize=(13, 2.2))
for axis, position in zip(axes, wrong):
    axis.imshow(X_test[position].reshape(28, 28), cmap="gray_r")
    axis.set_title(f"is {y_test[position]}\nread {predictions[position]}", fontsize=9)
    axis.axis("off")
plt.show()
```

![Ten digits the network got wrong, most of them messy](../assets/figures/p04-mistakes.png)

Some are hard for people too. Others are clear to you and still wrong for the network, which knows nothing about strokes and only compares which pixels are dark.

</details>

### Task 6.3: How sure is it?

`predict_proba` gives ten probabilities per image. Compare the average highest probability for right and wrong answers. If a person checked every image where the network is less than 90% sure, how many images would that be, and how accurate would the rest be?

<details markdown="1">
<summary>Solution</summary>

```python
certainty = best_network.predict_proba(X_test).max(axis=1)
correct = predictions == y_test

print("Average certainty when right:", round(certainty[correct].mean(), 3))
print("Average certainty when wrong:", round(certainty[~correct].mean(), 3))

sure = certainty >= 0.9
print("Sent to a person:", (~sure).sum())
print("Accuracy on the rest:", round(correct[sure].mean(), 4))
```

```text title="Output"
Average certainty when right: 0.985
Average certainty when wrong: 0.765
Sent to a person: 658
Accuracy on the rest: 0.9859
```

`~` turns `True` into `False` and the other way round. `max(axis=1)` takes the highest value in each row.

Passing doubtful cases to a person is how many real systems work. Notice that the network is often quite sure even when it is wrong.

</details>

### Task 6.4: A picture that is not a digit

Give the network random noise, a 28 × 28 image of random pixels. What does it say?

<details markdown="1">
<summary>Solution</summary>

```python
noise = np.random.default_rng(0).random((1, 784))
print("Answer:", best_network.predict(noise)[0])
print("Certainty:", round(float(best_network.predict_proba(noise).max()), 3))
```

```text title="Output"
Answer: 2
Certainty: 1.0
```

It must choose one of ten digits, because "this is no digit" is not on the list. The penguin model had the same problem with a fourth species.

</details>

---

## Optional: a convolutional network in Keras

A convolutional neural network, or CNN, keeps the image square and slides small filters over it. One filter may react to a vertical edge wherever it appears. That fits images much better than a flat row of pixels.

Keras is a library for neural networks. Colab has it installed. On your own computer, run `pip install tensorflow` first. The download is large. Check [the TensorFlow install page](https://www.tensorflow.org/install/pip) for the Python versions it supports.

<details markdown="1">
<summary>Show the CNN</summary>

<!-- skip -->
```python
import keras
from keras import layers

keras.utils.set_random_seed(42)

cnn = keras.Sequential([
    keras.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, kernel_size=3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, kernel_size=3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(10, activation="softmax"),
])

cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

history = cnn.fit(
    X_train.reshape(-1, 28, 28, 1), y_train,
    validation_data=(X_val.reshape(-1, 28, 28, 1), y_val),
    batch_size=128, epochs=10,
)

loss, accuracy = cnn.evaluate(X_test.reshape(-1, 28, 28, 1), y_test, verbose=0)
print("Test accuracy:", round(accuracy, 4))
```

- `Conv2D(32, kernel_size=3)` slides 32 filters of 3 × 3 pixels over the image.
- `MaxPooling2D()` halves the width and height and keeps the strongest reaction in each 2 × 2 block.
- `Flatten()` makes one row out of the result, as you did by hand.
- `Dropout(0.5)` switches off a random half of the values during training, which makes memorising harder.
- `Dense(10, activation="softmax")` gives the ten probabilities.
- `sparse_categorical_crossentropy` is the usual loss when the labels are whole numbers.
- `reshape(-1, 28, 28, 1)` turns the rows back into squares. `-1` means "work this number out yourself", and the last 1 stands for one colour channel, grey.

In our run with the same 12,000 training images, this network got 98.1% of the test images right (Keras 3.16 with TensorFlow 2.22). Yours will differ a little.

</details>

The same project in PyTorch, with more on training loops, is the [Handwritten Digit Classifier](https://pocket-ml.vercel.app/#/digits) in Pocket ML. The [Keras sheet](https://pocket-ml.vercel.app/#/keras) and the [Computer Vision sheet](https://pocket-ml.vercel.app/#/vision) go further.

---

## Common mistakes

| Mistake | What goes wrong |
|---|---|
| Feeding raw pixels from 0 to 255 into a network | Training is unstable or slow |
| Judging by training accuracy | It goes to 1.0 while the model stops improving |
| Forgetting `.reshape(28, 28)` before drawing | `imshow` complains about the shape |
| Trying many networks and picking by test score | The test set turned into a validation set |
| Drawing your own digit in black on white and testing it | MNIST is light on dark, centred and scaled. Your picture must be prepared the same way |

## Check yourself

<details markdown="1">
<summary>What is an epoch, and what is a batch?</summary>

An epoch is one pass over all training images. A batch is the small group of images used for one update of the weights. With 12,000 images and batches of 200, one epoch has 60 updates.

</details>

<details markdown="1">
<summary>What does a gap between the training and validation curves mean?</summary>

Overfitting. The network keeps getting better on images it knows and no longer on new ones.

</details>

<details markdown="1">
<summary>Why have a validation set and a test set?</summary>

You use the validation set many times to choose settings, so its score becomes a bit too good. The test set is used once and stays honest.

</details>

<details markdown="1">
<summary>kNN and the network score about the same here. Why use the network?</summary>

It answers fast and stores only its weights, not all the training images. With more training data and a CNN, networks also pull ahead.

</details>

## Limits of this model

- MNIST digits are cut out, centred and clean. Finding the digits on a real form is a separate and harder problem.
- The writers were from the United States. In other places people write 1, 4 and 7 differently.
- The model always answers, even for noise. A real system needs a check before it and a person for doubtful cases.

## Checklist

- [ ] I can explain how an image becomes a row of numbers
- [ ] I trained kNN and know why it is slow to answer
- [ ] I used separate training, validation and test sets
- [ ] I can explain neuron, layer, batch and epoch
- [ ] I drew a learning curve and found where overfitting starts
- [ ] I used early stopping
- [ ] I read a confusion matrix with ten classes
- [ ] I looked at the images the network got wrong

## Try more

- Train the best network on all 60,000 images. How much does more data help? It takes a few minutes.
- Shift all test images two pixels to the right with `np.roll` and test again. What does the drop tell you?

## Data and sources

- Optical Recognition of Handwritten Digits, 8 × 8, from the UCI repository, included in [scikit-learn](https://scikit-learn.org/stable/datasets/toy_dataset.html#digits-dataset).
- MNIST by Yann LeCun, Corinna Cortes and Christopher J.C. Burges, loaded from [OpenML](https://www.openml.org/d/554). It is downloaded when you run the code and is not stored in this repo.

Next: [Project 5, bike rentals](05-bike-rentals.md)

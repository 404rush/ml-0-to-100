---
title: "Setup 1: Google Colab"
description: Run the notebooks in your browser with nothing to install.
---

# Setup, way 1: Google Colab

There are two ways to run the code. Choose one. You can switch at any time.

| | Google Colab | [Your own computer](setup-local.md) |
|---|---|---|
| Install anything | No | Yes, once |
| Time until the first line runs | About 2 minutes | About 30 minutes |
| Needs internet | Always | Only to install and to load data |
| Files | Disappear when the session ends, unless you save them | Stay where you put them |
| Works for | Projects 0 to 8 and 10, and the first half of 9 | All projects |

If you are new to all this, start with Colab.

## Open a project

You need a Google account.

1. Open a project page, for example [Project 0](../projects/00-penguins.md).
2. Click **Open in Colab** at the top.
3. Choose **File > Save a copy in Drive**. Now it is your own notebook. Without this step your changes are lost.
4. Click into the first code cell and press **Shift + Enter**.

The first time, Colab may warn that the notebook was not written by Google. That is true, it comes from this project on GitHub. Click "Run anyway".

## The few things to know

A notebook is a list of cells. Text cells explain and code cells run.

| To do this | Press or click |
|---|---|
| Run a cell and go to the next | `Shift + Enter` |
| Add a code cell | **+ Code** |
| Run everything from the top | **Runtime > Run all** |
| Start fresh | **Runtime > Restart session** |
| Stop a cell that takes too long | The square button left of the cell |

Cells share their memory. If you define `df` in one cell, the next one can use it. So the order counts. If you skip a cell, a later one may stop with `NameError`.

## Libraries

pandas, NumPy, Matplotlib, seaborn and scikit-learn are already there, and so is Keras. You do not have to install anything. To see the versions:

```python
import pandas, sklearn
print(pandas.__version__, sklearn.__version__)
```

If you ever need another library, put `%pip install name` in a cell.

## Saving files

Files that your code creates, such as a saved model, live on a borrowed computer and disappear after a while. Open the folder icon on the left, find the file, and download it from its menu.

To keep files in Google Drive, run this and allow the access:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Your Drive then appears as the folder `/content/drive/MyDrive`.

## Limits

The free version disconnects when you are away for a while, and after some hours in any case. Your saved notebook stays, but the variables are gone. Run all cells again and go on. None of the projects needs a paid plan or a GPU.

Next: [Project 0](../projects/00-penguins.md)

---
title: Fix common problems
description: The errors that come up most often with the setup and the notebooks, and what to do.
---

# Fix common problems

Read the last line of the error first. Then look for it here.

## Setup

| You see | What to do |
|---|---|
| `python` or `py` is not recognized | Close the terminal and open a new one. On Windows, check that the install manager is installed. On macOS and Linux, use `python3` |
| `ModuleNotFoundError: No module named 'pandas'` | The environment is not active, or your editor uses another Python. Activate `.venv`, or select it as the kernel. In a notebook, run `%pip install pandas` |
| It works in the terminal but not in VS Code | Wrong kernel or interpreter. Select `.venv` as in [the setup](setup-local.md#vs-code) |
| `running scripts is disabled on this system` | See [step 3 of the setup](setup-local.md#3-make-a-virtual-environment) |
| `error: externally-managed-environment` | You are installing into the Python of your system. Create and activate the virtual environment first |
| pip starts to compile something and fails | Your Python is too new or too old for that library. Use Python 3.13 |

## Notebooks

| You see | What to do |
|---|---|
| `NameError: name 'df' is not defined` | You skipped a cell, or the session was restarted. Run all cells from the top |
| Results that make no sense after many changes | Restart and run all. Old variables may still be in memory |
| A cell that found duplicates or a wrong value now finds none | You ran it a second time. The first run already cleaned the table, so all is well |
| A cell runs and runs | Stop it. Look for `n_jobs=-1` or a large grid. Use fewer values |
| The session crashed because of memory | Restart. Look for `.toarray()` on a large text table |

## Data

| You see | What to do |
|---|---|
| `HTTPError 403` from `fetch_california_housing` | The server refuses the download now and then. Use the copy in this repo, as shown on [Day 1](../projects/01-california-housing.md#day-1-load-and-inspect) |
| `expected string or bytes-like object, got 'int'` from `fetch_openml` | Your pandas is newer than your scikit-learn expects. Load the data as shown on [Day 3](../projects/04-handwritten-digits.md#day-3-mnist), with `read_csv_kwargs` |
| `URLError` or `ConnectionError` | No internet, or a firewall. All data files except MNIST and Ames are in the `data/` folder. Replace the address with the path, such as `../data/penguins.csv` |
| `CERTIFICATE_VERIFY_FAILED` on macOS | Open the Python folder in Applications and double-click `Install Certificates.command` |
| `KeyError: 'some column'` | A typing mistake in the name. Print `df.columns` and compare |

## Models

| You see | What to do |
|---|---|
| `could not convert string to float` | A text column went into the model. Encode it first |
| `Input X contains NaN` | Fill the gaps in the pipeline |
| `Reshape your data` | The model wants a table. Use `X[["column"]]` with double brackets, or `X.iloc[[0]]` for one row |
| `FutureWarning` or `DeprecationWarning` | Your code works. A later version of the library will change something, and the message says what to write instead |
| `ConvergenceWarning` | Scale the features, or raise `max_iter` |
| `Found unknown categories` | A new category appeared. Use `handle_unknown="ignore"` in the encoder |
| A score of 0.99 on the first try | Search for leakage. Look for the target, or something made from it, among the features |

## Still stuck?

1. Copy the last line of the error into a search engine, without your own file names.
2. Compare your code with the solution, line by line.
3. Run the solution notebook. If that works, the difference between the two is your answer.
4. If the solution itself fails, open an [issue on GitHub](https://github.com/404rush/ml-0-to-100/issues) with the project, the error, and your versions of Python and scikit-learn.

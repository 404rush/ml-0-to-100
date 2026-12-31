---
title: "Setup 2: your own computer"
description: Install Python and run the projects in VS Code, PyCharm, JupyterLab or IDLE.
---

# Setup, way 2: your own computer

This takes about half an hour, once. Do steps 1 to 4 in order, then choose your editor in step 5.

## 1. Install Python

Use Python 3.13. Versions from 3.11 to 3.14 also work. A version that came out in the last few months can cause trouble, because some libraries need time to catch up.

**Windows**

1. Get the Python install manager from [python.org/downloads](https://www.python.org/downloads/) or from the Microsoft Store.
2. Open a new terminal: press the Windows key, type `powershell` and press Enter.
3. Run `py install 3.13`.

**macOS**

1. Download the 3.13 installer for macOS from [python.org/downloads](https://www.python.org/downloads/) and run it.
2. Open the folder `Python 3.13` in Applications and double-click `Install Certificates.command`. Without this, Python cannot load data from https addresses.
3. Open the Terminal app.

**Linux**

Python is usually there already. On Ubuntu or Debian also run `sudo apt install python3-venv python3-pip`.

Check that it works:

| System | Command |
|---|---|
| Windows | `py -V:3.13 --version` |
| macOS | `python3.13 --version` |
| Linux | `python3 --version` |

You should see `Python 3.13` and another number. On Linux it can be another version, and anything from 3.11 to 3.14 is fine. If yours is older, install a newer one first. On Ubuntu, a newer Ubuntu release or [uv](https://docs.astral.sh/uv/guides/install-python/) is the easiest way to get it.

## 2. Get the files

With Git:

```bash
git clone https://github.com/404rush/ml-0-to-100.git
cd ml-0-to-100
```

Without Git, open [the repo](https://github.com/404rush/ml-0-to-100), click **Code > Download ZIP**, unpack it, and go to the folder in your terminal with `cd`. On Windows you can also open the folder in the Explorer, right-click, and choose "Open in Terminal".

## 3. Make a virtual environment

A virtual environment is a folder with its own set of libraries. What you install for this project cannot break another one.

| System | Create | Activate |
|---|---|---|
| Windows (PowerShell) | `py -V:3.13 -m venv .venv` | `.venv\Scripts\Activate.ps1` |
| macOS | `python3.13 -m venv .venv` | `source .venv/bin/activate` |
| Linux | `python3 -m venv .venv` | `source .venv/bin/activate` |

If you installed a second Python on Linux, use its full name, such as `python3.13 -m venv .venv`.

When it is active, `(.venv)` stands at the start of the line. You create it once and activate it in each new terminal.

If PowerShell says that running scripts is disabled, run this and try again. It allows scripts for the current window only, so you need it again in each new window.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 4. Install the libraries

```bash
python -m pip install -r requirements.txt
```

| Library | What for |
|---|---|
| pandas, NumPy | Tables and numbers |
| Matplotlib, seaborn | Charts |
| scikit-learn, SciPy | Models |
| joblib | Saving models |
| JupyterLab, ipykernel | Notebooks |

Test it:

```bash
python -c "import pandas, sklearn, seaborn; print('ready')"
```

If it prints `ready`, the hard part is over.

## 5. Choose your editor

VS Code is a good choice if you have no favourite. It opens both notebooks and normal files.

### VS Code

1. Install [VS Code](https://code.visualstudio.com/).
2. Open the Extensions panel on the left and install **Python** and **Jupyter**, both by Microsoft.
3. Choose **File > Open Folder** and open the `ml-0-to-100` folder.
4. Open `notebooks/00-penguins.ipynb`.
5. Click **Select Kernel** at the top right, then **Python Environments**, then `.venv`.
6. Click into a cell and press `Shift + Enter`.

For a `.py` file, press `Ctrl + Shift + P`, choose **Python: Select Interpreter**, pick `.venv`, and use the run button at the top right.

### PyCharm

1. Install [PyCharm](https://www.jetbrains.com/pycharm/download/). There is one version now. It starts with a trial of the paid features, and you can keep using the basic ones for free afterwards, including notebooks.
2. Choose **Open** and select the `ml-0-to-100` folder.
3. If PyCharm does not find the environment by itself, open **Settings > Python > Interpreter**, add a local interpreter, choose an existing one, and select the Python inside `.venv`.
4. Open a notebook from `notebooks/` and press `Shift + Enter` in a cell.

In older versions, the interpreter setting is under **Settings > Project**.

### JupyterLab

It runs in your browser but on your own computer. With the environment active:

```bash
jupyter lab
```

Open the `notebooks` folder on the left. Close the program with `Ctrl + C` in the terminal.

### IDLE, or any other editor

IDLE is the simple editor that comes with Python. It cannot open notebooks, but it runs plain `.py` files, and that is enough for this workbook.

1. Start IDLE from the environment, so that it finds the libraries: `python -m idlelib`
2. Choose **File > New File** and save it, for example as `penguins.py`. Never name a file after a library, such as `pandas.py` or `csv.py`. Python would load your file in place of the library.
3. Read the project on this website and type the code into the file.
4. Press `F5` to run it.

Three things differ from a notebook:

- Only what you `print` is shown. The code in the projects always uses `print`, so it works in both.
- A chart opens in its own window, and the program waits until you close it.
- The whole file runs each time. When a slow part is done, save its result, or comment the part out with `#`.

The folder `solutions/` has a `.py` file for each project.

If IDLE does not start on macOS or Linux, the window library Tk is missing. On Ubuntu, `sudo apt install python3-tk` fixes it. You can also use another editor.

## 6. Next time

1. Open a terminal in the folder.
2. Activate the environment. In PowerShell you may have to allow scripts first, as in step 3.
3. Start your editor.

VS Code and PyCharm remember the environment, so with them you can skip the first two steps.

Something does not work? See [the fix-it page](fix-it.md). Otherwise go on to [Project 0](../projects/00-penguins.md).

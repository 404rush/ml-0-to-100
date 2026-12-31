"""Draw the three charts used on the theory pages.

    python scripts/theory_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FIGURES = Path(__file__).resolve().parent.parent / "docs" / "assets" / "figures"


def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=130)
    plt.close()


def fitting():
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0, 1, 18))
    y = np.sin(2 * np.pi * x) + rng.normal(0, 0.25, len(x))
    line = np.linspace(x.min(), x.max(), 300)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for axis, degree, title in zip(axes, [1, 3, 14], ["Too simple", "About right", "Too flexible"]):
        curve = np.polynomial.Polynomial.fit(x, y, degree)
        axis.scatter(x, y, color="#1f77b4", zorder=3)
        axis.plot(line, curve(line), color="#ff7f0e")
        axis.set_ylim(-2, 2)
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
    save("theory-fitting.png")


def threshold():
    rng = np.random.default_rng(0)
    negative = rng.beta(2.2, 5.5, 4000)
    positive = rng.beta(4.5, 2.6, 1500)
    fig, axis = plt.subplots(figsize=(9, 4))
    bins = np.linspace(0, 1, 41)
    axis.hist(negative, bins=bins, alpha=0.6, label="Really no", color="#1f77b4")
    axis.hist(positive, bins=bins, alpha=0.6, label="Really yes", color="#ff7f0e")
    axis.axvline(0.5, color="black", linewidth=1.5)
    top = axis.get_ylim()[1]
    axis.text(0.49, top * 0.95, "model says no", ha="right", va="top")
    axis.text(0.51, top * 0.95, "model says yes", ha="left", va="top")
    axis.set_xlabel("Predicted probability")
    axis.set_ylabel("Number of cases")
    axis.legend(loc="center right")
    save("theory-threshold.png")


def boundaries():
    X, y = make_moons(200, noise=0.27, random_state=4)
    models = {
        "Logistic regression": LogisticRegression(),
        "Naive Bayes": GaussianNB(),
        "k-nearest neighbours": KNeighborsClassifier(5),
        "Decision tree": DecisionTreeClassifier(max_depth=4, random_state=0),
        "Random forest": RandomForestClassifier(200, min_samples_leaf=2, random_state=0),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=60, min_samples_leaf=8, random_state=0),
        "Neural network": make_pipeline(StandardScaler(), MLPClassifier((30,), max_iter=3000, random_state=0)),
    }
    xs, ys = np.meshgrid(np.linspace(-1.9, 2.9, 260), np.linspace(-1.5, 2.0, 220))
    grid = np.c_[xs.ravel(), ys.ravel()]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
    axes = axes.ravel()
    axes[0].set_title("The data")
    for axis, (name, model) in zip(axes[1:], models.items()):
        chance = model.fit(X, y).predict_proba(grid)[:, 1].reshape(xs.shape)
        axis.contourf(xs, ys, chance, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.75)
        axis.set_title(name)
    for axis in axes:
        axis.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu_r", s=12, edgecolor="white", linewidth=0.4)
        axis.set_xlim(-1.9, 2.9)
        axis.set_ylim(-1.5, 2.0)
        axis.set_xticks([])
        axis.set_yticks([])
    save("theory-models.png")


if __name__ == "__main__":
    fitting()
    threshold()
    boundaries()

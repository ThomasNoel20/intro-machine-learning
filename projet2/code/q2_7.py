"""Question 2.7: mean expected misclassification error vs complexity (kNN, tree), compared with the squared error.

Classifier: predict 1 when f_LS(x) > 0.5. Since P(y=1|x) = p(x) is known, the
expected misclassification error at x for one learning sample is computed exactly:
    P(y != y_hat | x) = y_hat * (1 - p(x)) + (1 - y_hat) * p(x),
then averaged over the learning samples and over the grid.
Bayes classifier: y_B(x) = 1[p(x) > 0.5], with error min(p(x), 1 - p(x)).
Exact decomposition of the excess error at x:
    error(x) - bayes_error(x) = |2 p(x) - 1| * P_LS(y_hat(x) != y_B(x)).
The learning samples are the same as in 2.4 (same seeds), so the squared-error
curves reproduce those of 2.4.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bias_variance import _fit_and_predict
from data import bayes_probability, make_centered_grid
from models import get_factory

N_SAMPLES = 100
POINTS_PER_AXIS = 40
N_TRAIN = 250
BETA = 5.0

COMPLEXITY_VALUES = {
    "knn": [1, 3, 5, 9, 15, 25, 35, 45, 60, 75, 100, 125, 160, 200],
    "tree": [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15],
}
TITLES = {"knn": "kNN", "tree": "Decision tree"}
COMPLEXITY_LABELS = {"knn": "k", "tree": "Maximum depth"}
LOG_X = {"knn": True, "tree": False}      # k spans two orders of magnitude, the depth does not

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"


def evaluate(method, complexity, X_test):
    """Mean (over the grid) of the squared-error and misclassification quantities."""
    seeds = np.random.RandomState(0).randint(0, 2**31 - 1, size=N_SAMPLES)    # same LS as bias_variance.py
    make_model = get_factory(method, complexity)
    predictions = np.array([_fit_and_predict(make_model, X_test, N_TRAIN, BETA, int(s)) for s in seeds])

    p = bayes_probability(X_test, BETA)

    # Squared error (as in 2.4).
    residual_error = p * (1 - p)
    squared_bias = (predictions.mean(axis=0) - p) ** 2
    variance = predictions.var(axis=0)
    squared_error = residual_error + squared_bias + variance

    # Misclassification error.
    predicted_classes = (predictions > 0.5).astype(float)                    # (n_samples, n_test)
    misclassification = (predicted_classes * (1 - p) + (1 - predicted_classes) * p).mean(axis=0)
    bayes_error = np.minimum(p, 1 - p)
    bayes_classes = (p > 0.5).astype(float)
    disagreement = (predicted_classes != bayes_classes).mean(axis=0)          # P_LS(y_hat != y_B)

    return {
        "complexity": complexity,
        "squared_error": float(squared_error.mean()),
        "residual_error": float(residual_error.mean()),
        "squared_bias": float(squared_bias.mean()),
        "variance": float(variance.mean()),
        "misclassification": float(misclassification.mean()),
        "bayes_error": float(bayes_error.mean()),
        "disagreement_with_bayes": float(disagreement.mean()),
    }


def run(method, X_test):
    RESULTS_DIR.mkdir(exist_ok=True)
    cache_path = RESULTS_DIR / f"q2_7_{method}_s{N_SAMPLES}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())

    rows = []
    for complexity in COMPLEXITY_VALUES[method]:
        row = evaluate(method, complexity, X_test)
        rows.append(row)
        print(f"  {method} c={complexity}: 0-1 error={row['misclassification']:.4f}"
              f" squared error={row['squared_error']:.4f}", flush=True)
    cache_path.write_text(json.dumps(rows, indent=1))
    return rows


def plot_loss(axis, rows, error_key, floor_key, error_label, floor_label, color):
    x_values = [row["complexity"] for row in rows]
    errors = [row[error_key] for row in rows]
    best = int(np.argmin(errors))

    axis.plot(x_values, errors, "o-", color=color, markersize=3, label=error_label)
    axis.axhline(rows[0][floor_key], color="gray", linestyle="--", label=floor_label)
    axis.axvline(x_values[best], color=color, linestyle=":", label=f"optimum = {x_values[best]}")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    return x_values[best]


def main():
    FIGURES_DIR.mkdir(exist_ok=True)
    X_test = make_centered_grid(POINTS_PER_AXIS)

    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    for column, method in enumerate(["knn", "tree"]):
        print(f"=== {method} ===")
        rows = run(method, X_test)

        best_01 = plot_loss(axes[0, column], rows, "misclassification", "bayes_error",
                            "Expected misclassification error", "Bayes error", "tab:purple")
        best_squared = plot_loss(axes[1, column], rows, "squared_error", "residual_error",
                                 "Expected squared error", "Residual error", "black")
        axes[0, column].set_title(TITLES[method])
        axes[1, column].set_xlabel(COMPLEXITY_LABELS[method])
        if LOG_X[method]:
            axes[0, column].set_xscale("log")
            axes[1, column].set_xscale("log")

        print(f"{'c':>5s} {'0-1 err':>8s} {'excess':>7s} {'P(!=yB)':>8s} | {'sq err':>7s} {'bias2':>7s} {'var':>7s}")
        for row in rows:
            print(f"{str(row['complexity']):>5s} {row['misclassification']:8.4f}"
                  f" {row['misclassification'] - row['bayes_error']:7.4f} {row['disagreement_with_bayes']:8.4f} |"
                  f" {row['squared_error']:7.4f} {row['squared_bias']:7.4f} {row['variance']:7.4f}")
        print(f"Bayes error = {rows[0]['bayes_error']:.4f} | optimum 0-1 loss: {best_01}"
              f" | optimum squared loss: {best_squared}\n")

    axes[0, 0].set_ylabel("Mean over $[-1,1]^2$ (0-1 loss)")
    axes[1, 0].set_ylabel("Mean over $[-1,1]^2$ (squared loss)")
    figure.suptitle(f"Misclassification vs squared error (N = {N_TRAIN}, $\\beta$ = {BETA})")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "q2_7.pdf")
    plt.close(figure)


if __name__ == "__main__":
    main()

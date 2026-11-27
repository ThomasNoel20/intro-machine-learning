"""Question 2.6: bagging, squared bias and variance as a function of the number B of averaged models.

For each learning sample LS (same seeds as in bias_variance.py, so the reference
models are exactly those of 2.3/2.4):
  * one model is trained on LS itself (reference, no bagging);
  * B_MAX models are trained on bootstrap samples of LS, and the bagged
    prediction for B models is the average of the first B of them.
This is exactly what BaggingClassifier does (average of predict_proba over
bootstrap models), but all values of B are obtained from the same B_MAX models
(nested ensembles): cost = B_MAX fits per LS instead of sum(B_VALUES).
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from sklearn.exceptions import ConvergenceWarning

from data import bayes_probability, make_centered_grid, make_dataset
from models import get_factory

N_SAMPLES = 100           # number of learning samples
POINTS_PER_AXIS = 40
N_TRAIN = 250
BETA = 5.0
B_VALUES = [1, 2, 3, 5, 10, 20, 30, 50]
B_MAX = max(B_VALUES)
N_JOBS = -1               # learning samples processed in parallel

# Two base complexities per method: the one of 2.3 and a high-variance one.
BASE_COMPLEXITIES = {
    "tree": [6, None],    # depth 6 / fully grown
    "knn": [15, 1],       # k = 15 / k = 1
    "mlp": [10, 50],      # 10 / 50 hidden neurons
}
TITLES = {"mlp": "Neural network", "knn": "kNN", "tree": "Decision tree"}
PARAMETER_LABELS = {"mlp": "neurons", "knn": "k", "tree": "max depth"}

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"


def predict_class_1(model, X_test):
    """P(y=1|x) predicted by a fitted model (handles a sample with a single class)."""
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(X_test))
    return model.predict_proba(X_test)[:, classes.index(1)]


def bagging_predictions(make_model, X_test, seed):
    """Reference prediction and bagged predictions for every B, on one learning sample."""
    # The workers do not inherit the warning filters of the main process.
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    X_train, y_train = make_dataset(N_TRAIN, BETA, random_state=seed)

    reference_model = make_model(seed)
    reference_model.fit(X_train, y_train)
    reference_prediction = predict_class_1(reference_model, X_test)

    rng = np.random.RandomState(seed)
    running_sum = np.zeros(len(X_test))
    bagged_predictions = []
    for b in range(1, B_MAX + 1):
        bootstrap_indices = rng.randint(0, N_TRAIN, size=N_TRAIN)
        model = make_model(rng.randint(0, 2**31 - 1))   # own initialization for each MLP
        model.fit(X_train[bootstrap_indices], y_train[bootstrap_indices])
        running_sum += predict_class_1(model, X_test)
        if b in B_VALUES:
            bagged_predictions.append(running_sum / b)

    return reference_prediction, np.array(bagged_predictions)      # (n_test,), (len(B_VALUES), n_test)


def decompose(predictions, bayes_model):
    """Means over the grid of squared bias and variance; predictions has shape (n_samples, n_test)."""
    mean_prediction = predictions.mean(axis=0)
    squared_bias = float(((mean_prediction - bayes_model) ** 2).mean())
    variance = float(predictions.var(axis=0).mean())
    return squared_bias, variance


def run(method, complexity, X_test):
    RESULTS_DIR.mkdir(exist_ok=True)
    cache_path = RESULTS_DIR / f"q2_6_bagging_{method}_{complexity}_s{N_SAMPLES}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())

    seeds = np.random.RandomState(0).randint(0, 2**31 - 1, size=N_SAMPLES)   # same LS as bias_variance.py
    make_model = get_factory(method, complexity)
    outputs = Parallel(n_jobs=N_JOBS)(
        delayed(bagging_predictions)(make_model, X_test, int(s)) for s in seeds)

    reference = np.array([out[0] for out in outputs])                # (n_samples, n_test)
    bagged = np.array([out[1] for out in outputs])                   # (n_samples, n_B, n_test)

    bayes_model = bayes_probability(X_test, BETA)
    residual_error = float((bayes_model * (1 - bayes_model)).mean())

    reference_bias, reference_variance = decompose(reference, bayes_model)
    result = {"method": method, "complexity": complexity, "residual_error": residual_error,
              "reference": {"squared_bias": reference_bias, "variance": reference_variance},
              "B": B_VALUES, "squared_bias": [], "variance": []}
    for i in range(len(B_VALUES)):
        squared_bias, variance = decompose(bagged[:, i, :], bayes_model)
        result["squared_bias"].append(squared_bias)
        result["variance"].append(variance)

    cache_path.write_text(json.dumps(result, indent=1))
    return result


def fit_variance_curve(b_values, variances):
    """Fit variance(B) = v_inf + (v_1 - v_inf) / B, i.e. a straight line in 1/B."""
    slope, v_inf = np.polyfit(1.0 / np.array(b_values), variances, 1)
    return v_inf, slope


def plot_panel(axis, result, title):
    b_values = np.array(result["B"])
    squared_bias = np.array(result["squared_bias"])
    variance = np.array(result["variance"])
    reference = result["reference"]

    axis.plot(b_values, squared_bias + variance, "o-", color="black", markersize=3, label="Bias$^2$ + variance")
    axis.plot(b_values, squared_bias, "o-", color="tab:blue", markersize=3, label="Squared bias")
    axis.plot(b_values, variance, "o-", color="tab:red", markersize=3, label="Variance")

    # Single model trained on the whole LS (no bagging).
    axis.axhline(reference["squared_bias"] + reference["variance"], color="black", linestyle="--", linewidth=0.8,
                 label="No bagging (model on the whole LS)")
    axis.axhline(reference["squared_bias"], color="tab:blue", linestyle="--", linewidth=0.8)
    axis.axhline(reference["variance"], color="tab:red", linestyle="--", linewidth=0.8)

    v_inf, slope = fit_variance_curve(b_values, variance)
    dense_b = np.geomspace(1, b_values.max(), 200)
    axis.plot(dense_b, v_inf + slope / dense_b, ":", color="tab:red", linewidth=1,
              label="Fit $v_\\infty + (v_1 - v_\\infty)/B$")

    axis.set_title(title, fontsize=10)
    axis.set_xlabel("Number of bagged models B")
    axis.set_xscale("log")                       # B values are geometric: the drop happens for B <= 10
    axis.xaxis.set_major_locator(FixedLocator(B_VALUES))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.set_ylim(bottom=0)
    axis.grid(alpha=0.3)
    return v_inf


def main():
    FIGURES_DIR.mkdir(exist_ok=True)
    X_test = make_centered_grid(POINTS_PER_AXIS)

    print(f"{'model':22s} {'ref bias2':>9s} {'ref var':>8s} | {'B=1 bias2':>9s} {'B=1 var':>8s}"
          f" | {'B=50 bias2':>10s} {'B=50 var':>8s} | {'v_inf':>7s} {'rho':>5s} | ref error -> B=50 error")

    # One file per method, as in 2.4: left = complexity of 2.3, right = high-variance model.
    for method in ["tree", "knn", "mlp"]:
        figure, axes = plt.subplots(1, 2, figsize=(10, 4))

        for column, complexity in enumerate(BASE_COMPLEXITIES[method]):
            print(f"... {method} ({PARAMETER_LABELS[method]} = {complexity})", flush=True)
            result = run(method, complexity, X_test)
            title = f"{PARAMETER_LABELS[method]} = {complexity if complexity else 'none'}"
            v_inf = plot_panel(axes[column], result, title)

            reference = result["reference"]
            noise = result["residual_error"]
            rho = v_inf / result["variance"][0]          # correlation between two bootstrap models
            print(f"{method + ' ' + str(complexity):22s} {reference['squared_bias']:9.4f} {reference['variance']:8.4f} |"
                  f" {result['squared_bias'][0]:9.4f} {result['variance'][0]:8.4f} |"
                  f" {result['squared_bias'][-1]:10.4f} {result['variance'][-1]:8.4f} |"
                  f" {v_inf:7.4f} {rho:5.2f} |"
                  f" {noise + reference['squared_bias'] + reference['variance']:.4f} ->"
                  f" {noise + result['squared_bias'][-1] + result['variance'][-1]:.4f}")

        axes[0].set_ylabel("Mean value over $[-1,1]^2$")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", ncol=5, fontsize=8)     # below the panels, hides no curve
        figure.suptitle(f"Bagged {TITLES[method]} (N = {N_TRAIN}, $\\beta$ = {BETA})")
        figure.tight_layout(rect=(0, 0.07, 1, 1))
        figure.savefig(FIGURES_DIR / f"q2_6_{method}.pdf")
        plt.close(figure)


if __name__ == "__main__":
    main()

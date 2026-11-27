"""Question 2.5: optimal complexity (k* of the kNN) as a function of N and beta."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from data import make_centered_grid
from experiments import run_sweep

N_SAMPLES = 100
POINTS_PER_AXIS = 40
DEFAULT_N_TRAIN = 250
DEFAULT_BETA = 5.0
K_VALUES = [1, 2, 3, 5, 8, 12, 18, 27, 40, 60, 90, 135, 200, 300, 450]   # geometric grid, filtered by k <= N
N_TRAIN_VALUES = [50, 100, 250, 500, 1000, 2000]
BETA_VALUES = [1.0, 2.0, 5.0, 10.0, 20.0]

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"


def plain_log_ticks(axis):
    """Log axes with readable ticks (1, 2, 5, 10, 20, ...) instead of 10^x notation."""
    for ticks in (axis.xaxis, axis.yaxis):
        ticks.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ticks.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ticks.set_minor_formatter(NullFormatter())


def plot_loglog_with_slope(axis, x_values, y_values, x_label, y_label):
    """Plot y against x in log-log scale and print the slope of the fitted line."""
    log_x = np.log(x_values)
    log_y = np.log(y_values)
    coefficients = np.polyfit(log_x, log_y, 1)
    slope = coefficients[0]

    axis.loglog(x_values, y_values, "o-", label=f"log-log slope = {slope:.2f}")
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.legend()
    axis.grid(alpha=0.3, which="both")
    plain_log_ticks(axis)

    print(f"{y_label} as a function of {x_label}: log-log slope = {slope:.3f}")


def analyse(rows, group_key, group_values, group_label, file_name):
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    optimal_k = []
    optimal_excess = []

    for group_value in group_values:
        # Rows matching this value of N (or beta).
        group_rows = []
        for row in rows:
            if row[group_key] == group_value:
                group_rows.append(row)

        # Excess error = squared bias + variance, for each k.
        k_values = []
        excess_values = []
        for row in group_rows:
            k_values.append(row["complexity"])
            excess_values.append(row["squared_bias"] + row["variance"])

        axes[0].plot(k_values, excess_values, marker="o", markersize=3, label=f"{group_label} = {group_value}")

        # k* = the k that minimizes the excess error.
        best = int(np.argmin(excess_values))
        optimal_k.append(k_values[best])
        optimal_excess.append(excess_values[best])

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Excess error (squared bias + variance)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    plain_log_ticks(axes[0])

    plot_loglog_with_slope(axes[1], group_values, optimal_k, group_label, "$k^*$")
    plot_loglog_with_slope(axes[2], group_values, optimal_excess, group_label, "Excess error at $k^*$")

    rounded_excess = []
    for value in optimal_excess:
        rounded_excess.append(round(value, 4))
    print(f"{group_label} | k* = {optimal_k} | excess error = {rounded_excess}")

    figure.tight_layout()
    figure.savefig(FIGURES_DIR / file_name)
    plt.close(figure)


def main():
    FIGURES_DIR.mkdir(exist_ok=True)
    X_test = make_centered_grid(POINTS_PER_AXIS)

    # Sweep over N: for each N, all k <= N (beta fixed).
    configurations_n = []
    for n in N_TRAIN_VALUES:
        for k in K_VALUES:
            if k <= n:
                configurations_n.append((k, n, DEFAULT_BETA))
    rows_n = run_sweep(f"q2_5_knn_n_s{N_SAMPLES}", "knn", configurations_n, X_test, N_SAMPLES)
    analyse(rows_n, "n_train", N_TRAIN_VALUES, "N", "q2_5_n.pdf")

    # Sweep over beta: for each beta, all k <= N (N fixed).
    configurations_beta = []
    for b in BETA_VALUES:
        for k in K_VALUES:
            if k <= DEFAULT_N_TRAIN:
                configurations_beta.append((k, DEFAULT_N_TRAIN, b))
    rows_beta = run_sweep(f"q2_5_knn_beta_s{N_SAMPLES}", "knn", configurations_beta, X_test, N_SAMPLES)
    analyse(rows_beta, "beta", BETA_VALUES, "$\\beta$", "q2_5_beta.pdf")


if __name__ == "__main__":
    main()
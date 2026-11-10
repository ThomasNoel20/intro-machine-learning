"""Question 2.3: maps of squared bias, variance and mean model for MLP, kNN and tree."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bias_variance import estimate_bias_variance, mean_over_input_space
from data import make_grid
from models import get_factory

N_TRAIN = 250
BETA = 5.0
N_SAMPLES = 200
POINTS_PER_AXIS = 60

CONFIGURATIONS = {"mlp": 10, "knn": 15, "tree": 6}
TITLES = {"mlp": "Réseau de neurones", "knn": "kNN", "tree": "Arbre de décision"}
PARAMETER_LABELS = {"mlp": "neurones", "knn": "k", "tree": "profondeur max"}

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"


def draw_map(axis, values, title, vmax, cmap):
    image = axis.imshow(values, origin="lower", extent=[-1, 1, -1, 1], vmin=0, vmax=vmax, cmap=cmap)

    # Bayes boundary (P = 0.5): x2 = sin(pi * x1).
    curve_x1 = np.linspace(-1, 1, 400)
    curve_x2 = np.sin(np.pi * curve_x1)
    axis.plot(curve_x1, curve_x2, "k--", linewidth=0.8)

    axis.set_title(title, fontsize=10)
    axis.set_xlabel("$x_1$")
    axis.set_ylim(-1, 1)
    plt.colorbar(image, ax=axis, fraction=0.046)


def main():
    FIGURES_DIR.mkdir(exist_ok=True)
    X_grid, grid_shape = make_grid(POINTS_PER_AXIS)

    # Bias and variance estimation for each method.
    results = {}
    for method, complexity in CONFIGURATIONS.items():
        print(f"Estimation : {method} ({PARAMETER_LABELS[method]} = {complexity})")
        make_model = get_factory(method, complexity)
        results[method] = estimate_bias_variance(make_model, X_grid, n_samples=N_SAMPLES, n_train=N_TRAIN, beta=BETA)

    # Same color scale for all methods.
    vmax_bias = 0.0
    vmax_variance = 0.0
    for result in results.values():
        vmax_bias = max(vmax_bias, result["squared_bias"].max())
        vmax_variance = max(vmax_variance, result["variance"].max())

    # (key in the result, title, max value of the scale, colormap)
    panels = [
        ("bayes_model", "Modèle de Bayes", 1, "coolwarm"),
        ("mean_prediction", "Modèle moyen", 1, "coolwarm"),
        ("squared_bias", "Biais$^2$", vmax_bias, "viridis"),
        ("variance", "Variance", vmax_variance, "viridis"),
    ]

    for method, result in results.items():
        figure, axes = plt.subplots(1, 4, figsize=(17, 4))

        for i in range(len(panels)):
            key, title, vmax, cmap = panels[i]
            values = result[key].reshape(grid_shape)
            draw_map(axes[i], values, title, vmax, cmap)

        axes[0].set_ylabel("$x_2$")
        figure.suptitle(f"{TITLES[method]} ({PARAMETER_LABELS[method]} = {CONFIGURATIONS[method]}, "
                        f"N = {N_TRAIN}, $\\beta$ = {BETA})")
        figure.tight_layout()
        figure.savefig(FIGURES_DIR / f"q2_3_{method}.pdf")
        plt.close(figure)

    print("\nMoyennes sur [-1, 1]^2")
    for method, result in results.items():
        means = mean_over_input_space(result)
        print(f"{method:5s}"
              f" bruit={means['residual_error']:.4f}"
              f" biais2={means['squared_bias']:.4f}"
              f" variance={means['variance']:.4f}"
              f" erreur={means['expected_error']:.4f}")


if __name__ == "__main__":
    main()

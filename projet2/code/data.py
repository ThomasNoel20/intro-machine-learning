"""Synthetic problem of project 2: P(y=1|x) = sigmoid(beta * (x2 - sin(pi*x1)))."""
import numpy as np
from sklearn.utils import check_random_state


def bayes_probability(X, beta):
    x1 = X[:, 0]
    x2 = X[:, 1]
    distance_to_boundary = x2 - np.sin(np.pi * x1)
    return 1.0 / (1.0 + np.exp(-beta * distance_to_boundary))


def make_dataset(n_points, beta=5.0, random_state=None):
    rng = check_random_state(random_state)

    X = rng.uniform(-1.0, 1.0, size=(n_points, 2))

    # y = 1 with probability P(y=1|x).
    probabilities = bayes_probability(X, beta)
    uniform_draws = rng.uniform(size=n_points)
    y = (uniform_draws < probabilities).astype(int)

    return X, y


def _grid(axis):
    """2D grid built from the same values on both axes."""
    grid_x1, grid_x2 = np.meshgrid(axis, axis)
    points = np.column_stack((grid_x1.ravel(), grid_x2.ravel()))
    return points, grid_x1.shape


def make_grid(points_per_axis=60):
    axis = np.linspace(-1.0, 1.0, points_per_axis)
    return _grid(axis)


def make_centered_grid(points_per_axis=40):
    # Centers of the cells of a regular partition of [-1, 1].
    edges = np.linspace(-1.0, 1.0, points_per_axis + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    points, _ = _grid(centers)
    return points

"""Protocol to estimate the residual noise, squared bias, variance and expected error."""
import numpy as np

from data import bayes_probability, make_dataset

QUANTITIES = ["residual_error", "squared_bias", "variance", "expected_error"]


def _fit_and_predict(make_model, X_test, n_train, beta, seed):
    """Train a model on a fresh sample and return P(y=1|x) on X_test."""
    X_train, y_train = make_dataset(n_train, beta, random_state=seed)

    model = make_model(seed)
    model.fit(X_train, y_train)

    # If class 1 is absent from the sample, the model always predicts 0.
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(X_test))

    index_of_class_1 = classes.index(1)
    probabilities = model.predict_proba(X_test)
    return probabilities[:, index_of_class_1]


def estimate_bias_variance(make_model, X_test, n_samples=200, n_train=250, beta=5.0, seed=0):
    # One different seed per learning sample.
    rng = np.random.RandomState(seed)
    seeds = rng.randint(0, 2**31 - 1, size=n_samples)

    # predictions[i, j] = prediction of model i (i-th sample) at point j.
    prediction_list = []
    for s in seeds:
        prediction = _fit_and_predict(make_model, X_test, n_train, beta, int(s))
        prediction_list.append(prediction)
    predictions = np.array(prediction_list)               # shape (n_samples, n_test)

    bayes_model = bayes_probability(X_test, beta)

    # E_LS[f_LS(x)]
    mean_prediction = predictions.mean(axis=0)

    # noise(x)
    residual_error = bayes_model * (1.0 - bayes_model)

    # bias^2(x)
    squared_bias = (mean_prediction - bayes_model) ** 2

    # var_LS(f_LS(x)), ddof=0
    variance = predictions.var(axis=0)

    expected_error = residual_error + squared_bias + variance

    return {
        "bayes_model": bayes_model,
        "mean_prediction": mean_prediction,
        "residual_error": residual_error,
        "squared_bias": squared_bias,
        "variance": variance,
        "expected_error": expected_error,
    }


def mean_over_input_space(result):
    means = {}
    for name in QUANTITIES:
        means[name] = float(result[name].mean())
    return means

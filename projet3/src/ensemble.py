# Final ensemble: combines the out-of-fold probabilities of the three approaches.
# Run from projet3/ after the approaches: python -m src.ensemble
#
# Three combiners are compared, all assessed with nested cross-validation on the
# common folds (combiner fitted on 4 folds, evaluated on the 5th), so that the
# reported score is not biased by the weight fitting:
#   - weighted_average: convex combination of the probabilities, weights chosen
#     to minimise the Brier score;
#   - weighted_average_class_scaled: the same, then one factor per class (prior shift)
#     fitted on the combined probabilities, against the under-prediction of Passenger;
#   - stacking_logreg: multinomial logistic regression on the log-probabilities.
# The estimated test accuracy adds to the nested CV accuracy the gain expected from training on
# all vessels instead of 80% of them, taken from the learning curve of approach 1
# (src.learning_curve_lgbm). Approach 1 carries most of the ensemble weight.
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from src.common import (CLASSES, DATA_DIR, PROBABILITY_COLUMNS, evaluate_per_fold, load_folds,
                        load_predictions, log_experiment, save_predictions, write_submission)
from src.learning_curve_lgbm import LEARNING_CURVE_PATH, full_train_accuracy_gain

DEFAULT_MEMBERS = [
    "features_lgbm",
    "features_rf",
    "distance_svm_rbf_c10",
    "distance_mlp",
    "sequence_cnn",
]
PROBABILITY_FLOOR = 1e-6
STACKING_C = 1.0


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def load_members(member_names):
    oof_by_member, test_by_member = {}, {}
    for name in member_names:
        oof, test = load_predictions(name)
        oof_by_member[name] = oof[PROBABILITY_COLUMNS]
        test_by_member[name] = test[PROBABILITY_COLUMNS]

    train_index = oof_by_member[member_names[0]].index
    test_index = test_by_member[member_names[0]].index
    for name in member_names:
        if not oof_by_member[name].index.equals(train_index):
            raise ValueError(f"oof_{name}: track_ids differ from the other members")
        if not test_by_member[name].index.equals(test_index):
            raise ValueError(f"test_{name}: track_ids differ from the other members")

    # Shape (n_members, n_tracks, n_classes)
    oof_stack = np.stack([oof_by_member[name].to_numpy() for name in member_names])
    test_stack = np.stack([test_by_member[name].to_numpy() for name in member_names])
    return oof_stack, test_stack, train_index, test_index


# ----------------------------------------------------------------------------
# Combiner 1: weighted average of probabilities
# ----------------------------------------------------------------------------

def weights_from_parameters(parameters):
    # Softmax keeps the weights positive and summing to 1
    exponentials = np.exp(parameters - parameters.max())
    return exponentials / exponentials.sum()


def brier_score(probabilities, one_hot_truth):
    return ((probabilities - one_hot_truth) ** 2).sum(axis=1).mean()


def fit_average_weights(member_probabilities, y):
    one_hot_truth = np.eye(len(CLASSES))[y]
    n_members = member_probabilities.shape[0]

    def objective(parameters):
        weights = weights_from_parameters(parameters)
        combined = np.tensordot(weights, member_probabilities, axes=1)
        return brier_score(combined, one_hot_truth)

    result = minimize(objective, np.zeros(n_members), method="Nelder-Mead",
                      options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-7})
    return weights_from_parameters(result.x)


def predict_average(weights, member_probabilities):
    return np.tensordot(weights, member_probabilities, axes=1)


# ----------------------------------------------------------------------------
# Combiner 2: weighted average + per-class factors
# ----------------------------------------------------------------------------

def scale_classes(probabilities, class_factors):
    scaled_probabilities = probabilities * class_factors
    return scaled_probabilities / scaled_probabilities.sum(axis=1, keepdims=True)


def fit_class_factors(probabilities, y):
    one_hot_truth = np.eye(len(CLASSES))[y]

    def objective(log_factors):
        return brier_score(scale_classes(probabilities, np.exp(log_factors)), one_hot_truth)

    result = minimize(objective, np.zeros(len(CLASSES)), method="Nelder-Mead",
                      options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-7})
    return np.exp(result.x)


def fit_scaled_average(member_probabilities, y):
    weights = fit_average_weights(member_probabilities, y)
    class_factors = fit_class_factors(predict_average(weights, member_probabilities), y)
    return weights, class_factors


def predict_scaled_average(fitted, member_probabilities):
    weights, class_factors = fitted
    return scale_classes(predict_average(weights, member_probabilities), class_factors)


# ----------------------------------------------------------------------------
# Combiner 3: stacking with a logistic regression
# ----------------------------------------------------------------------------

def stacking_inputs(member_probabilities):
    # (n_members, n_tracks, n_classes) -> (n_tracks, n_members * n_classes)
    log_probabilities = np.log(np.clip(member_probabilities, PROBABILITY_FLOOR, 1.0))
    return np.concatenate(list(log_probabilities), axis=1)


def fit_stacking(member_probabilities, y):
    model = LogisticRegression(C=STACKING_C, max_iter=2000)
    model.fit(stacking_inputs(member_probabilities), y)
    return model


def predict_stacking(model, member_probabilities):
    raw = model.predict_proba(stacking_inputs(member_probabilities))
    probabilities = np.zeros((raw.shape[0], len(CLASSES)))
    probabilities[:, model.classes_] = raw
    return probabilities


# ----------------------------------------------------------------------------
# Nested cross-validation of a combiner
# ----------------------------------------------------------------------------

COMBINERS = {
    "weighted_average": (fit_average_weights, predict_average),
    "weighted_average_class_scaled": (fit_scaled_average, predict_scaled_average),
    "stacking_logreg": (fit_stacking, predict_stacking),
}


def nested_cross_validation(combiner_name, oof_stack, y, folds):
    fit, predict = COMBINERS[combiner_name]
    combined_oof = np.zeros(oof_stack.shape[1:])
    for fold in sorted(np.unique(folds)):
        is_validation = folds == fold
        fitted = fit(oof_stack[:, ~is_validation], y[~is_validation])
        combined_oof[is_validation] = predict(fitted, oof_stack[:, is_validation])
    return combined_oof


# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------

def print_member_scores(member_names, oof_stack, labels, folds):
    print("\nMembers (out-of-fold, common folds):")
    for name, probabilities in zip(member_names, oof_stack):
        metrics = evaluate_per_fold(probabilities, labels, folds)
        print(f"  {name:<24} accuracy={metrics['accuracy'].mean():.4f} ± "
              f"{metrics['accuracy'].std():.4f}  brier={metrics['brier'].mean():.4f}")


def print_error_overlap(member_names, oof_stack, y):
    # Fraction of tracks misclassified by both members: low = complementary members
    errors = oof_stack.argmax(axis=2) != y
    overlap = pd.DataFrame(
        [[(errors[i] & errors[j]).mean() for j in range(len(member_names))]
         for i in range(len(member_names))],
        index=member_names, columns=member_names,
    )
    print("\nFraction of tracks misclassified by both members (diagonal = error rate):")
    print(overlap.round(3).to_string())
    print(f"  misclassified by every member: {errors.all(axis=0).mean():.3f}")


# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--members", nargs="+", default=DEFAULT_MEMBERS,
                        help="approach names (results/oof_<name>.csv and results/test_<name>.csv)")
    parser.add_argument("--no-submission", action="store_true",
                        help="do not write a file in submissions/")
    args = parser.parse_args()
    member_names = args.members

    oof_stack, test_stack, train_index, test_index = load_members(member_names)
    train_labels = pd.read_csv(DATA_DIR / "train_labels.csv", index_col="track_id")
    labels = train_labels.loc[train_index, "label"].to_numpy()
    y = np.array([CLASSES.index(label) for label in labels])
    folds = load_folds(train_index).to_numpy()

    print_member_scores(member_names, oof_stack, labels, folds)
    print_error_overlap(member_names, oof_stack, y)

    print("\nCombiners (nested CV):")
    scores = {}
    for combiner_name in COMBINERS:
        combined_oof = nested_cross_validation(combiner_name, oof_stack, y, folds)
        fold_metrics = evaluate_per_fold(combined_oof, labels, folds)
        scores[combiner_name] = (fold_metrics, combined_oof)
        print(f"  {combiner_name:<30} accuracy={fold_metrics['accuracy'].mean():.4f} ± "
              f"{fold_metrics['accuracy'].std():.4f}  brier={fold_metrics['brier'].mean():.4f} ± "
              f"{fold_metrics['brier'].std():.4f}")
        log_experiment(f"ensemble_{combiner_name}",
                       f"{combiner_name} of {', '.join(member_names)} (nested CV)", fold_metrics)

    # Main metric of the competition: accuracy, then Brier to break ties
    best_name = max(scores, key=lambda name: (scores[name][0]["accuracy"].mean(),
                                              -scores[name][0]["brier"].mean()))
    best_metrics, best_oof = scores[best_name]
    cv_accuracy = float(best_metrics["accuracy"].mean())
    training_size_gain = full_train_accuracy_gain(pd.read_csv(LEARNING_CURVE_PATH))
    estimated_accuracy = cv_accuracy + training_size_gain
    print(f"\nSelected combiner: {best_name}")
    print(f"Estimated test accuracy: {cv_accuracy:.4f} (nested CV) {training_size_gain:+.4f} "
          f"(training on all vessels) = {estimated_accuracy:.4f}")

    # Refit the selected combiner on all out-of-fold predictions, apply it to the test members
    fit, predict = COMBINERS[best_name]
    fitted = fit(oof_stack, y)
    if best_name != "stacking_logreg":
        weights = fitted if best_name == "weighted_average" else fitted[0]
        print("Final weights: " + ", ".join(f"{name}={weight:.3f}"
                                            for name, weight in zip(member_names, weights)))
    if best_name == "weighted_average_class_scaled":
        print("Class factors: " + ", ".join(f"{class_name}={factor:.3f}"
                                            for class_name, factor in zip(CLASSES, fitted[1])))
    test_probabilities = predict(fitted, test_stack)
    test_probabilities /= test_probabilities.sum(axis=1, keepdims=True)

    oof_frame = pd.DataFrame(best_oof, index=train_index, columns=PROBABILITY_COLUMNS)
    test_frame = pd.DataFrame(test_probabilities, index=test_index, columns=PROBABILITY_COLUMNS)
    save_predictions("ensemble", oof_frame, test_frame)

    predicted = pd.Series(np.array(CLASSES)[test_probabilities.argmax(axis=1)])
    print("\nTest class distribution (ensemble) vs train:")
    print(pd.DataFrame({
        "test_predicted": predicted.value_counts(normalize=True),
        "train_true": pd.Series(labels).value_counts(normalize=True),
    }).round(3).to_string())

    if not args.no_submission:
        today = pd.Timestamp.now().strftime("%Y-%m-%d")
        filename = f"{today}_ensemble_{best_name}.csv"
        write_submission(test_frame, estimated_accuracy, filename=filename)


if __name__ == "__main__":
    main()

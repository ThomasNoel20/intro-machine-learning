# Final ensemble: combines the out-of-fold probabilities of the three approaches.
# Run from projet3/ after the approaches: python -m src.ensemble [--members ...] [--no-submission]
#
# Three combiners are compared with nested cross-validation on the common folds (combiner fitted
# on 4 folds, evaluated on the 5th), so that the reported score is not biased by the fitting:
#   - weighted_average: convex combination of the probabilities, weights minimising the Brier score;
#   - weighted_average_class_scaled: the same, then one factor per class (prior shift);
#   - stacking_logreg: multinomial logistic regression on the log-probabilities.
# The estimated test accuracy adds to the nested CV accuracy the gain expected from training on
# all vessels instead of 80% of them, taken from the learning curve of approach 1, which carries
# most of the ensemble weight.
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from src.common import CLASSES, DATA_DIR, PROBABILITY_COLUMNS, evaluate_per_fold, load_folds, load_predictions, log_experiment, save_predictions, write_submission
from src.learning_curve_lgbm import LEARNING_CURVE_PATH, full_train_accuracy_gain

DEFAULT_MEMBERS = [
    "features_lgbm_seeds",
    "features_rf",
    "distance_svm_rbf_c10",
    "distance_mlp",
    "sequence_cnn",
]
PROBABILITY_FLOOR = 1e-6
STACKING_C = 1.0
NELDER_MEAD_TOLERANCES = {"xatol": 1e-4, "fatol": 1e-7}


def load_members(member_names):
    oof_by_member = {}
    test_by_member = {}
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


def weights_from_parameters(parameters):
    # Softmax keeps the weights positive and summing to 1
    exponentials = np.exp(parameters - parameters.max())
    return exponentials / exponentials.sum()


def brier_score(probabilities, one_hot_truth):
    squared_errors = (probabilities - one_hot_truth) ** 2
    return squared_errors.sum(axis=1).mean()


def predict_average(weights, member_probabilities):
    return np.tensordot(weights, member_probabilities, axes=1)


def fit_average_weights(member_probabilities, y):
    one_hot_truth = np.eye(len(CLASSES))[y]
    n_members = member_probabilities.shape[0]

    def objective(parameters):
        weights = weights_from_parameters(parameters)
        combined = predict_average(weights, member_probabilities)
        return brier_score(combined, one_hot_truth)

    result = minimize(objective, np.zeros(n_members), method="Nelder-Mead", options={"maxiter": 2000, **NELDER_MEAD_TOLERANCES})
    return weights_from_parameters(result.x)


def scale_classes(probabilities, class_factors):
    scaled_probabilities = probabilities * class_factors
    return scaled_probabilities / scaled_probabilities.sum(axis=1, keepdims=True)


def fit_class_factors(probabilities, y):
    one_hot_truth = np.eye(len(CLASSES))[y]

    def objective(log_factors):
        scaled_probabilities = scale_classes(probabilities, np.exp(log_factors))
        return brier_score(scaled_probabilities, one_hot_truth)

    result = minimize(objective, np.zeros(len(CLASSES)), method="Nelder-Mead", options={"maxiter": 4000, **NELDER_MEAD_TOLERANCES})
    return np.exp(result.x)


def fit_scaled_average(member_probabilities, y):
    weights = fit_average_weights(member_probabilities, y)
    combined = predict_average(weights, member_probabilities)
    class_factors = fit_class_factors(combined, y)
    return weights, class_factors


def predict_scaled_average(fitted, member_probabilities):
    weights, class_factors = fitted
    combined = predict_average(weights, member_probabilities)
    return scale_classes(combined, class_factors)


def stacking_inputs(member_probabilities):
    # (n_members, n_tracks, n_classes) -> (n_tracks, n_members * n_classes)
    clipped_probabilities = np.clip(member_probabilities, PROBABILITY_FLOOR, 1.0)
    log_probabilities = np.log(clipped_probabilities)
    return np.concatenate(list(log_probabilities), axis=1)


def fit_stacking(member_probabilities, y):
    model = LogisticRegression(C=STACKING_C, max_iter=2000)
    model.fit(stacking_inputs(member_probabilities), y)
    return model


def predict_stacking(model, member_probabilities):
    raw_probabilities = model.predict_proba(stacking_inputs(member_probabilities))
    probabilities = np.zeros((raw_probabilities.shape[0], len(CLASSES)))
    probabilities[:, model.classes_] = raw_probabilities
    return probabilities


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


def print_member_scores(member_names, oof_stack, labels, folds):
    print("\nMembers (out-of-fold, common folds):")
    for name, probabilities in zip(member_names, oof_stack):
        metrics = evaluate_per_fold(probabilities, labels, folds)
        accuracy = metrics["accuracy"]
        print(f"  {name:<24} accuracy={accuracy.mean():.4f} ± {accuracy.std():.4f}  brier={metrics['brier'].mean():.4f}")


def print_error_overlap(member_names, oof_stack, y):
    # Fraction of tracks misclassified by both members: low = complementary members
    errors = oof_stack.argmax(axis=2) != y
    n_members = len(member_names)
    overlap = np.zeros((n_members, n_members))
    for i in range(n_members):
        for j in range(n_members):
            overlap[i, j] = (errors[i] & errors[j]).mean()
    overlap_table = pd.DataFrame(overlap, index=member_names, columns=member_names)
    print("\nFraction of tracks misclassified by both members (diagonal = error rate):")
    print(overlap_table.round(3).to_string())
    print(f"  misclassified by every member: {errors.all(axis=0).mean():.3f}")


def print_fitted_combiner(best_name, fitted, member_names):
    if best_name == "stacking_logreg":
        return
    weights = fitted if best_name == "weighted_average" else fitted[0]
    weights_text = ", ".join(f"{name}={weight:.3f}" for name, weight in zip(member_names, weights))
    print(f"Final weights: {weights_text}")
    if best_name == "weighted_average_class_scaled":
        factors_text = ", ".join(f"{class_name}={factor:.3f}" for class_name, factor in zip(CLASSES, fitted[1]))
        print(f"Class factors: {factors_text}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--members", nargs="+", default=DEFAULT_MEMBERS, help="approach names (results/oof_<name>.csv and results/test_<name>.csv)")
    parser.add_argument("--no-submission", action="store_true", help="do not write a file in submissions/")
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
        accuracy = fold_metrics["accuracy"]
        brier = fold_metrics["brier"]
        print(f"  {combiner_name:<30} accuracy={accuracy.mean():.4f} ± {accuracy.std():.4f}  brier={brier.mean():.4f} ± {brier.std():.4f}")
        members_text = ", ".join(member_names)
        log_experiment(f"ensemble_{combiner_name}", f"{combiner_name} of {members_text} (nested CV)", fold_metrics)

    # Main metric of the competition: accuracy, then Brier to break ties
    ranking_keys = {}
    for name, (fold_metrics, _) in scores.items():
        ranking_keys[name] = (fold_metrics["accuracy"].mean(), -fold_metrics["brier"].mean())
    best_name = max(ranking_keys, key=ranking_keys.get)
    best_metrics, best_oof = scores[best_name]

    cv_accuracy = float(best_metrics["accuracy"].mean())
    learning_curve = pd.read_csv(LEARNING_CURVE_PATH)
    training_size_gain = full_train_accuracy_gain(learning_curve)
    estimated_accuracy = cv_accuracy + training_size_gain
    print(f"\nSelected combiner: {best_name}")
    print(f"Estimated test accuracy: {cv_accuracy:.4f} (nested CV) {training_size_gain:+.4f} (training on all vessels) = {estimated_accuracy:.4f}")

    # Final combiner fitted on all out-of-fold predictions, applied to the test predictions of the members
    fit, predict = COMBINERS[best_name]
    fitted = fit(oof_stack, y)
    print_fitted_combiner(best_name, fitted, member_names)
    test_probabilities = predict(fitted, test_stack)
    test_probabilities /= test_probabilities.sum(axis=1, keepdims=True)

    oof_frame = pd.DataFrame(best_oof, index=train_index, columns=PROBABILITY_COLUMNS)
    test_frame = pd.DataFrame(test_probabilities, index=test_index, columns=PROBABILITY_COLUMNS)
    save_predictions("ensemble", oof_frame, test_frame)

    predicted_classes = np.array(CLASSES)[test_probabilities.argmax(axis=1)]
    distribution = pd.DataFrame({
        "test_predicted": pd.Series(predicted_classes).value_counts(normalize=True),
        "train_true": pd.Series(labels).value_counts(normalize=True),
    })
    print("\nTest class distribution (ensemble) vs train:")
    print(distribution.round(3).to_string())

    if not args.no_submission:
        today = pd.Timestamp.now().strftime("%Y-%m-%d")
        write_submission(test_frame, estimated_accuracy, filename=f"{today}_ensemble_{best_name}.csv")


if __name__ == "__main__":
    main()

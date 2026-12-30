"""Tune LightGBM, compare it with a Decision Tree baseline and save both.

Usage (from the ShapeRecognition folder):
    python ml/train_model.py

Tuning and cross-validation use the TRAINING data only, so the test set stays
unseen until evaluate_model.py measures it.
"""

import pickle

import lightgbm
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_validate)
from sklearn.tree import DecisionTreeClassifier

from feature_extraction import ALL_FEATURES, FEATURE_DIR, MODEL_FEATURES
from prepare_dataset import PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "ml" / "shape_classifier.pkl"
COMPARISON_PATH = PROJECT_ROOT / "ml" / "comparison_models.pkl"
REPORT_DIR = PROJECT_ROOT / "documentation" / "results"
SEED = 42
SEARCH_ITERATIONS = 40
SCORING = ["accuracy", "f1_macro", "neg_log_loss"]

# Values the random search chooses from.
SEARCH_SPACE = {
    "n_estimators": [50, 100, 200, 400],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "num_leaves": [7, 15, 31, 63],
    "max_depth": [3, 5, 7, -1],  # -1 means no limit
    "min_child_samples": [5, 10, 20, 40],
    "reg_lambda": [0.0, 0.1, 1.0, 5.0],
}


def baseline_model():
    return DecisionTreeClassifier(random_state=SEED)


def lightgbm_model():
    """LightGBM with its default settings."""
    return LGBMClassifier(random_state=SEED, n_jobs=1, deterministic=True,
                          force_col_wise=True, verbose=-1)


def folds():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def tune(data):
    """Random search over SEARCH_SPACE with 5-fold cross-validation.

    The winner has the lowest log loss. Accuracy and F1 are nearly equal for
    many settings on this data, while log loss still tells them apart.
    """
    search = RandomizedSearchCV(
        lightgbm_model(), SEARCH_SPACE, n_iter=SEARCH_ITERATIONS, cv=folds(),
        scoring=SCORING, refit="neg_log_loss", random_state=SEED, n_jobs=-1)
    search.fit(data[MODEL_FEATURES], data["label"])
    return search


def score(name, model, data, features):
    scores = cross_validate(model, data[features], data["label"], cv=folds(),
                            scoring=SCORING)
    return {
        "model": name,
        "features": len(features),
        "cv_accuracy": scores["test_accuracy"].mean(),
        "cv_f1": scores["test_f1_macro"].mean(),
        "cv_f1_std": scores["test_f1_macro"].std(),
        "cv_log_loss": -scores["test_neg_log_loss"].mean(),
    }


def save_pickle(obj, path):
    with open(path, "wb") as file:
        pickle.dump(obj, file)


def main():
    data = pd.read_csv(FEATURE_DIR / "train_features.csv")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    search = tune(data)
    results = pd.DataFrame(search.cv_results_)
    columns = [f"param_{name}" for name in SEARCH_SPACE] + [
        "mean_test_accuracy", "mean_test_f1_macro", "mean_test_neg_log_loss",
        "rank_test_neg_log_loss"]
    results[columns].sort_values("rank_test_neg_log_loss").to_csv(
        REPORT_DIR / "tuning_results.csv", index=False)

    tuned = search.best_estimator_
    table = pd.DataFrame([
        score("Decision Tree (baseline)", baseline_model(), data, MODEL_FEATURES),
        score("LightGBM default", lightgbm_model(), data, MODEL_FEATURES),
        score("LightGBM tuned", sklearn.base.clone(tuned), data, MODEL_FEATURES),
        score("LightGBM default", lightgbm_model(), data, ALL_FEATURES),
    ])
    table.to_csv(REPORT_DIR / "cross_validation.csv", index=False)

    baseline = baseline_model().fit(data[MODEL_FEATURES], data["label"])

    # The feature names and library versions travel with the model.
    details = {"features": MODEL_FEATURES,
               "sklearn_version": sklearn.__version__,
               "lightgbm_version": lightgbm.__version__}
    save_pickle({"name": "LightGBM", "model": tuned,
                 "parameters": search.best_params_, **details}, MODEL_PATH)
    save_pickle({"models": {"LightGBM": tuned, "Decision Tree": baseline},
                 **details}, COMPARISON_PATH)

    print(f"Best settings from {SEARCH_ITERATIONS} tries:")
    for name, value in search.best_params_.items():
        print(f"  {name} = {value}")
    print("\n5-fold cross-validation on the training data:")
    print(table.round(5).to_string(index=False))
    print(f"\nSaved to {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()

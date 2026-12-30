"""Measure the trained models on the unseen test set.

Usage (from the ShapeRecognition folder, after train_model.py):
    python ml/evaluate_model.py
"""

import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report,
                             precision_recall_fscore_support)

from feature_extraction import FEATURE_DIR
from prepare_dataset import CLASSES
from train_model import COMPARISON_PATH, MODEL_PATH, REPORT_DIR


def load_pickle(path):
    # Only load pickle files you created yourself: loading one can run code.
    with open(path, "rb") as file:
        return pickle.load(file)


def main():
    data = pd.read_csv(FEATURE_DIR / "test_features.csv")
    saved = load_pickle(MODEL_PATH)
    comparison = load_pickle(COMPARISON_PATH)
    inputs, truth = data[saved["features"]], data["label"]

    models = comparison["models"]
    figure, axes = plt.subplots(1, len(models), figsize=(12, 5.5))
    rows, reports = [], []
    for axis, (name, model) in zip(axes, models.items()):
        predicted = model.predict(inputs)
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predicted, average="macro", zero_division=0)
        rows.append({"model": name, "accuracy": accuracy_score(truth, predicted),
                     "precision": precision, "recall": recall, "f1": f1})
        reports.append(f"{name}\n" + classification_report(
            truth, predicted, labels=CLASSES, digits=4, zero_division=0))
        ConfusionMatrixDisplay.from_predictions(
            truth, predicted, labels=CLASSES, ax=axis, colorbar=False,
            cmap="Blues", xticks_rotation=45)
        axis.set_title(name)

    figure.tight_layout()
    figure.savefig(REPORT_DIR / "confusion_matrices.png", dpi=100)
    plt.close(figure)

    table = pd.DataFrame(rows)
    table.to_csv(REPORT_DIR / "test_metrics.csv", index=False)
    (REPORT_DIR / "classification_reports.txt").write_text("\n".join(reports))

    print(f"Test set: {len(data)} images (precision, recall, F1 are macro averages)")
    print(table.round(4).to_string(index=False))

    # Check the saved pickle itself, exactly as the web app will use it.
    predicted = saved["model"].predict(inputs)
    wrong = data[predicted != truth]
    print(f"\nshape_classifier.pkl ({saved['name']}): "
          f"{len(data) - len(wrong)} of {len(data)} correct")
    for path, actual, guess in zip(wrong.path, wrong.label, predicted[wrong.index]):
        print(f"  wrong: {path} is {actual}, predicted {guess}")
    print(f"\nResults saved in {REPORT_DIR}")


if __name__ == "__main__":
    main()

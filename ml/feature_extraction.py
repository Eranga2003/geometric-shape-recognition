"""Turn shape outlines into numerical features.

Usage (from the ShapeRecognition folder):
    python ml/feature_extraction.py

Reads dataset/labels.csv and writes ml/features/train_features.csv and
test_features.csv. The same extract_features() function is used later for
prediction, so training and inference stay identical.
"""

import cv2
import matplotlib

matplotlib.use("Agg")  # save charts to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prepare_dataset import CLASSES, DATASET_DIR, PROJECT_ROOT, SPLITS, read_image
from preprocessing import find_shape_contours

FEATURE_DIR = PROJECT_ROOT / "ml" / "features"
PLOT_PATH = PROJECT_ROOT / "documentation" / "feature_distributions.png"

ALL_FEATURES = ["area", "perimeter", "corners", "aspect_ratio",
                "circularity", "solidity", "extent"]
# Area and perimeter depend on how big the shape is, not on what shape it is,
# so the model is given only the size-independent features.
MODEL_FEATURES = ["corners", "aspect_ratio", "circularity", "solidity", "extent"]

# Corner detection tolerance, as a fraction of the perimeter.
CORNER_TOLERANCE = 0.02


def extract_features(contour):
    """Return the geometric features of one shape outline."""
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    corners = len(cv2.approxPolyDP(contour, CORNER_TOLERANCE * perimeter, True))

    # The smallest ROTATED rectangle around the shape, so that turning a shape
    # does not change its aspect ratio or extent.
    width, height = cv2.minAreaRect(contour)[1]
    aspect_ratio = max(width, height) / min(width, height)
    extent = area / (width * height)

    # 1.0 for a perfect circle, lower for everything else.
    circularity = 4 * np.pi * area / perimeter ** 2

    # Share of the convex hull that the shape fills; low for stars.
    solidity = area / cv2.contourArea(cv2.convexHull(contour))

    return {
        "area": area,
        "perimeter": perimeter,
        "corners": corners,
        "aspect_ratio": aspect_ratio,
        "circularity": circularity,
        "solidity": solidity,
        "extent": extent,
    }


def features_from_image(path):
    """Features of the single shape in a dataset image."""
    image = read_image(path)
    if image is None:
        raise ValueError(f"Could not read {path}")
    contours = find_shape_contours(image)
    if len(contours) != 1:
        raise ValueError(f"{path}: expected 1 shape, found {len(contours)}")
    return extract_features(contours[0])


def build_table(manifest):
    rows = [
        {"path": row.path, "label": row.label,
         **features_from_image(DATASET_DIR / row.path)}
        for row in manifest.itertuples()
    ]
    return pd.DataFrame(rows)


def save_plot(table):
    """One box plot per feature, comparing the classes."""
    figure, axes = plt.subplots(2, 4, figsize=(18, 9))
    for axis, feature in zip(axes.flat, ALL_FEATURES):
        axis.boxplot([table.loc[table.label == c, feature] for c in CLASSES],
                     tick_labels=CLASSES)
        axis.set_title(feature)
        axis.tick_params(axis="x", rotation=45)
    axes.flat[-1].axis("off")
    figure.tight_layout()
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(PLOT_PATH, dpi=100)
    plt.close(figure)


def main():
    manifest = pd.read_csv(DATASET_DIR / "labels.csv")
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        table = build_table(manifest[manifest.split == split])
        output = FEATURE_DIR / f"{split}_features.csv"
        table.to_csv(output, index=False)
        print(f"{split}: {len(table)} rows saved to {output}")

        # Only the training data is analysed; the test data stays unseen.
        if split == "train":
            save_plot(table)
            print("\nMedian feature values per class (training data):")
            medians = table.groupby("label")[ALL_FEATURES].median()
            print(medians.loc[CLASSES].round(3).to_string())
            print("\nMost common corner counts (% of each class):")
            share = pd.crosstab(table.label, table.corners, normalize="index") * 100
            print(share.loc[CLASSES].round(0).astype(int).to_string())

    print(f"\nChart saved: {PLOT_PATH}")


if __name__ == "__main__":
    main()

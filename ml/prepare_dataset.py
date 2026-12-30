"""Build the training and testing sets from the downloaded shape images.

Usage (from the ShapeRecognition folder):
    python ml/prepare_dataset.py            # create the dataset
    python ml/prepare_dataset.py --force    # delete and recreate it

The original images in sample_images/output are only read, never changed.
"""

import argparse
import hashlib
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from preprocessing import MIN_SHAPE_AREA, create_mask

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "sample_images" / "output"
DATASET_DIR = PROJECT_ROOT / "dataset"

CLASSES = ["circle", "triangle", "square", "pentagon", "hexagon", "star"]
SPLITS = {"train": 500, "test": 100}  # images per class
IMAGE_SIZE = 200
SEED = 42                             # same selection on every run


def read_image(path):
    """Like cv2.imread, but also works with non-ASCII Windows paths."""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def is_usable(image):
    """True when exactly one complete shape can be separated from the background."""
    if image is None or image.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        return False
    contours, _ = cv2.findContours(
        create_mask(image), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    # Ignore tiny specks, but reject a shape that broke into several pieces.
    pieces = [c for c in contours if cv2.contourArea(c) >= 20]
    if len(pieces) != 1 or cv2.contourArea(pieces[0]) < MIN_SHAPE_AREA:
        return False
    x, y, w, h = cv2.boundingRect(pieces[0])
    return x > 0 and y > 0 and x + w < IMAGE_SIZE and y + h < IMAGE_SIZE


def select_images(label, needed, rng):
    """Pick `needed` usable, different images of one class in random order."""
    # Source files are named like "Circle_<id>.png".
    files = sorted(SOURCE_DIR.glob(f"{label.capitalize()}_*.png"))
    selected, seen, rejected = [], set(), 0

    for index in rng.permutation(len(files)):
        image = read_image(files[index])
        if not is_usable(image):
            rejected += 1
            continue
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        selected.append(files[index])
        if len(selected) == needed:
            return selected, rejected

    raise SystemExit(f"{label}: only {len(selected)} usable images, {needed} needed")


def prepare_dataset():
    rng = np.random.default_rng(SEED)
    records = []

    for label in CLASSES:
        selected, rejected = select_images(label, sum(SPLITS.values()), rng)
        start = 0
        for split, count in SPLITS.items():
            folder = DATASET_DIR / split / label
            folder.mkdir(parents=True, exist_ok=True)
            # Slices never overlap, so no image is in both train and test.
            for source in selected[start:start + count]:
                shutil.copy2(source, folder / source.name)
                records.append({"path": f"{split}/{label}/{source.name}",
                                "split": split, "label": label})
            start += count
        print(f"{label:9s} selected {len(selected)}, rejected {rejected}")

    pd.DataFrame(records).to_csv(DATASET_DIR / "labels.csv", index=False)
    print(f"\nTotal: {len(records)} images copied to {DATASET_DIR}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="delete the existing dataset and create it again")
    args = parser.parse_args()

    if not SOURCE_DIR.is_dir():
        raise SystemExit(f"Source folder not found: {SOURCE_DIR}")

    if any(DATASET_DIR.rglob("*.png")):
        if not args.force:
            raise SystemExit("Dataset already exists. Use --force to recreate it.")
        for split in SPLITS:
            shutil.rmtree(DATASET_DIR / split, ignore_errors=True)

    prepare_dataset()


if __name__ == "__main__":
    main()

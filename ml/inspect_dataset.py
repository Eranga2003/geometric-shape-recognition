"""Verify the dataset and save preview grids.

Usage (from the ShapeRecognition folder):
    python ml/inspect_dataset.py

Checks: image counts, labels, readability, size, one complete shape per image,
and no duplicated images between the training and testing sets.
"""

import hashlib

import cv2
import numpy as np
import pandas as pd

from prepare_dataset import (CLASSES, DATASET_DIR, IMAGE_SIZE, PROJECT_ROOT, SPLITS,
                             read_image)
from preprocessing import find_shape_contours

PREVIEW_DIR = PROJECT_ROOT / "documentation" / "dataset_preview"
SAMPLES_PER_CLASS = 8


def check_images(manifest):
    """Open every image. Returns a list of problems and a hash per image."""
    problems, hashes = [], {}
    for row in manifest.itertuples():
        path = DATASET_DIR / row.path
        folder_split, folder_label = path.parts[-3], path.parts[-2]
        if (folder_split, folder_label) != (row.split, row.label):
            problems.append(f"{row.path}: folder does not match its label")

        image = read_image(path) if path.exists() else None
        if image is None:
            problems.append(f"{row.path}: missing or unreadable")
            continue
        if image.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
            problems.append(f"{row.path}: unexpected size {image.shape}")

        hashes[row.path] = hashlib.sha256(image.tobytes()).hexdigest()

        contours = find_shape_contours(image)
        if len(contours) != 1:
            problems.append(f"{row.path}: {len(contours)} shapes detected instead of 1")
            continue
        x, y, w, h = cv2.boundingRect(contours[0])
        if x <= 0 or y <= 0 or x + w >= IMAGE_SIZE or y + h >= IMAGE_SIZE:
            problems.append(f"{row.path}: shape touches the image border")
    return problems, hashes


def save_preview(manifest, split):
    """Grid with one row of random samples per class."""
    rows = []
    for label in CLASSES:
        samples = manifest[(manifest.split == split) & (manifest.label == label)]
        tiles = []
        for path in samples.sample(SAMPLES_PER_CLASS, random_state=42).path:
            tile = read_image(DATASET_DIR / path)
            tiles.append(cv2.copyMakeBorder(tile, 2, 2, 2, 2, cv2.BORDER_CONSTANT,
                                            value=(128, 128, 128)))
        name = np.full((tiles[0].shape[0], 160, 3), 255, dtype=np.uint8)
        cv2.putText(name, label, (10, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        rows.append(np.hstack([name, *tiles]))

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".png", np.vstack(rows))
    if not ok:
        raise RuntimeError("Could not encode preview image")
    output = PREVIEW_DIR / f"{split}_samples.png"
    buffer.tofile(output)
    print(f"Preview saved: {output}")


def main():
    manifest = pd.read_csv(DATASET_DIR / "labels.csv")

    print("Images per class (from the folders on disk):")
    counts = {
        split: [len(list((DATASET_DIR / split / c).glob("*.png"))) for c in CLASSES]
        for split in SPLITS
    }
    print(pd.DataFrame(counts, index=CLASSES).to_string())

    problems, hashes = check_images(manifest)
    for split, expected in SPLITS.items():
        for label, found in zip(CLASSES, counts[split]):
            if found != expected:
                problems.append(f"{split}/{label}: {found} files, expected {expected}")

    split_hashes = {
        split: {h for p, h in hashes.items() if p.startswith(split + "/")}
        for split in SPLITS
    }
    leaked = split_hashes["train"] & split_hashes["test"]
    duplicates = len(hashes) - len(set(hashes.values()))

    print(f"\nImages checked:            {len(hashes)}")
    print(f"Identical train/test pairs: {len(leaked)}")
    print(f"Duplicate images overall:   {duplicates}")
    print(f"Problems found:             {len(problems)}")
    for problem in problems[:20]:
        print("  -", problem)

    for split in SPLITS:
        save_preview(manifest, split)

    if problems or leaked or duplicates:
        raise SystemExit("\nDataset verification FAILED")
    print("\nDataset verification PASSED")


if __name__ == "__main__":
    main()

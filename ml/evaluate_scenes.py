"""Test multi-shape detection on scenes whose correct answers are known.

Usage (from the ShapeRecognition folder):
    python ml/evaluate_scenes.py

The scenes are drawn only for testing and are never used for training. Shapes
are solid and do not touch each other. A few scenes are saved in sample_images/
so they can be uploaded to the application.
"""

import cv2
import numpy as np

from predict_shapes import load_model, predict_shapes
from prepare_dataset import CLASSES, PROJECT_ROOT

SCENE_DIR = PROJECT_ROOT / "sample_images" / "scenes"
CELL = 200
COLUMNS, ROWS = 4, 3
SCENES = 100


def shape_outline(label, radius, rng):
    """Vertices of a regular shape, centred on (0, 0), randomly rotated."""
    sides = {"circle": 180, "triangle": 3, "square": 4, "pentagon": 5,
             "hexagon": 6, "star": 10}[label]
    angles = 2 * np.pi * np.arange(sides) / sides + rng.uniform(0, 2 * np.pi)
    radii = np.full(sides, float(radius))
    if label == "star":
        radii[1::2] *= rng.uniform(0.38, 0.45)
    return radii[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])


def make_scene(rng):
    """A white image with up to 12 shapes. Returns (image, [(label, centre)])."""
    image = np.full((ROWS * CELL, COLUMNS * CELL, 3), 255, dtype=np.uint8)
    truth = []
    cells = rng.choice(ROWS * COLUMNS, size=rng.integers(5, 13), replace=False)
    for cell in cells:
        row, column = divmod(int(cell), COLUMNS)
        centre = np.array([column, row]) * CELL + CELL / 2 + rng.uniform(-12, 12, 2)
        label = CLASSES[rng.integers(len(CLASSES))]
        points = shape_outline(label, rng.uniform(35, 80), rng) + centre
        colour = rng.integers(0, 180, size=3).tolist()  # dark enough to see
        cv2.fillPoly(image, [np.round(points).astype(np.int32)], colour, cv2.LINE_AA)
        truth.append((label, centre))
    return image, truth


def match(truth, results):
    """Pair each true shape with the detection whose box contains its centre."""
    pairs = []
    for label, (cx, cy) in truth:
        found = None
        for result in results:
            box = result["bounding_box"]
            if (box["x"] <= cx <= box["x"] + box["width"]
                    and box["y"] <= cy <= box["y"] + box["height"]):
                found = result["shape"]
                break
        pairs.append((label, found))
    return pairs


def main():
    saved = load_model()
    rng = np.random.default_rng(7)
    SCENE_DIR.mkdir(parents=True, exist_ok=True)

    pairs, exact, extra = [], 0, 0
    for index in range(SCENES):
        image, truth = make_scene(rng)
        summary, annotated = predict_shapes(image, saved)
        scene_pairs = match(truth, summary["results"])
        pairs += scene_pairs
        extra += max(0, summary["total_shapes"] - len(truth))
        exact += (summary["total_shapes"] == len(truth)
                  and all(actual == guess for actual, guess in scene_pairs))
        if index < 3:
            cv2.imencode(".png", image)[1].tofile(SCENE_DIR / f"scene_{index + 1}.png")
            cv2.imencode(".png", annotated)[1].tofile(
                SCENE_DIR / f"scene_{index + 1}_expected_output.png")

    print(f"Scenes: {SCENES}, shapes: {len(pairs)}")
    print(f"Shapes found:              {sum(g is not None for _, g in pairs)}")
    print(f"Extra detections:          {extra}")
    print(f"Correctly classified:      {sum(a == g for a, g in pairs)}")
    print(f"Scenes completely correct: {exact}")
    for label in CLASSES:
        guesses = [g for a, g in pairs if a == label]
        print(f"  {label:9s} {sum(g == label for g in guesses)} of {len(guesses)}")
    print(f"\nExample scenes saved in {SCENE_DIR}")


if __name__ == "__main__":
    main()

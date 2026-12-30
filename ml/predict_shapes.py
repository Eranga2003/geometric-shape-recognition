"""Find, classify and count every shape in an image.

Usage (from the ShapeRecognition folder):
    python ml/predict_shapes.py path/to/image.png

The web backend will call load_model(), load_image() and predict_shapes().
"""

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from feature_extraction import extract_features
from prepare_dataset import PROJECT_ROOT
from preprocessing import find_shape_contours
from train_model import MODEL_PATH

OUTPUT_DIR = PROJECT_ROOT / "outputs"
MAX_SIDE = 1600  # larger images are shrunk to save time and memory


def load_model(path=MODEL_PATH):
    # Only load pickle files you created yourself: loading one can run code.
    with open(path, "rb") as file:
        return pickle.load(file)


def load_image(data):
    """Decode image bytes to BGR. Raises ValueError if they are not an image."""
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED) if buffer.size else None
    if image is None:
        raise ValueError("The file is not a readable image.")
    if image.dtype == np.uint16:
        image = (image // 257).astype(np.uint8)

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        # Put transparent images on white, or dark shapes would vanish.
        alpha = image[:, :, 3:].astype(np.float32) / 255
        image = (image[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)

    scale = MAX_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
    return image


def draw_results(image, results):
    """Return a copy of the image with a labelled box around every shape."""
    output = image.copy()
    scale = max(0.4, max(image.shape[:2]) / 1600)
    thickness = max(1, round(scale * 2))
    border = max(2, thickness)  # keeps the box visible on small images
    font = cv2.FONT_HERSHEY_SIMPLEX

    for result in results:
        box = result["bounding_box"]
        x, y, w, h = box["x"], box["y"], box["width"], box["height"]
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 160, 0), border)

        text = f"{result['shape']} {result['confidence']:.0f}%"
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        # Label above the box, or inside it when there is no room above.
        top = y - th - 8 if y - th - 8 >= 0 else y
        left = max(0, min(x, image.shape[1] - tw - 4))
        cv2.rectangle(output, (left, top), (left + tw + 4, top + th + 8), (0, 0, 0), -1)
        cv2.putText(output, text, (left + 2, top + th + 3), font, scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    return output


def predict_shapes(image, saved):
    """Return (summary dictionary, annotated image) for a BGR image."""
    contours = find_shape_contours(image)
    # Order by the top edge of each shape, then by the left edge.
    contours.sort(key=lambda c: (cv2.boundingRect(c)[1], cv2.boundingRect(c)[0]))

    results = []
    if contours:
        model = saved["model"]
        features = pd.DataFrame([extract_features(c) for c in contours])
        probabilities = model.predict_proba(features[saved["features"]])
        for contour, row in zip(contours, probabilities):
            x, y, w, h = cv2.boundingRect(contour)
            best = int(np.argmax(row))
            results.append({
                "shape": str(model.classes_[best]),
                "confidence": round(float(row[best]) * 100, 1),
                "bounding_box": {"x": x, "y": y, "width": w, "height": h},
            })

    summary = {
        "total_shapes": len(results),
        "counts": dict(Counter(r["shape"] for r in results)),
        "results": results,
    }
    return summary, draw_results(image, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="image file to analyse")
    args = parser.parse_args()

    if not args.image.is_file():
        raise SystemExit(f"File not found: {args.image}")
    try:
        image = load_image(args.image.read_bytes())
    except ValueError as error:
        raise SystemExit(str(error))

    summary, annotated = predict_shapes(image, load_model())
    print(json.dumps(summary, indent=2))

    OUTPUT_DIR.mkdir(exist_ok=True)
    output = OUTPUT_DIR / f"{args.image.stem}_result.png"
    cv2.imencode(".png", annotated)[1].tofile(output)
    print(f"\nAnnotated image saved: {output}")


if __name__ == "__main__":
    main()

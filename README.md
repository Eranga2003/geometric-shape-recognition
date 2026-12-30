# AI-Based Geometric Shape Recognition System

Upload an image with several geometric shapes; a Machine Learning model
trained in this project classifies and counts them.

**Classes (6):** circle, triangle, square, pentagon, hexagon, star

## Progress

- [x] Phase 1: environment setup and dataset
- [x] Phase 2: feature extraction
- [x] Phase 3: training and evaluation
- [x] Phase 4: prediction on multi-shape images
- [x] Phase 5: Flask backend
- [x] Phase 6: React frontend
- [x] Phase 7: integration and documentation

## Setup (Windows, PowerShell, run inside `ShapeRecognition`)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ml\requirements.txt
```

## Dataset

Source: the public 2D geometric shapes dataset by A. El Korchi and Y. Ghanou,
licensed CC BY 4.0 (https://doi.org/10.17632/wzr2yv7r53.1), downloaded into
`sample_images/output/`.

```powershell
.\.venv\Scripts\python.exe ml\prepare_dataset.py
.\.venv\Scripts\python.exe ml\inspect_dataset.py
```

Use `ml\prepare_dataset.py --force` to rebuild the dataset.

- 500 training and 100 testing images per class (3,600 in total).
- Images are selected at random with a fixed seed, so the result is repeatable.
- Images where exactly one complete shape could not be separated from the
  background were excluded. This means results on the test set do not cover
  very faint, very small or broken shapes.
- No image appears in both the training and testing sets.
- `dataset/labels.csv` lists every image with its split and label.
- Preview grids are saved in `documentation/dataset_preview/`.

## Files

| File | Purpose |
|---|---|
| `ml/preprocessing.py` | Finds shapes in an image; shared by training and prediction |
| `ml/prepare_dataset.py` | Builds `dataset/train` and `dataset/test` |
| `ml/inspect_dataset.py` | Verifies the dataset and saves preview grids |
| `ml/feature_extraction.py` | Turns each outline into numbers and saves `ml/features/*.csv` |
| `ml/test_features.py` | Checks the feature calculations on known shapes |

## Features

```powershell
.\.venv\Scripts\python.exe ml\feature_extraction.py
.\.venv\Scripts\python.exe -m unittest discover -s ml -v
```

Seven features are saved: area, perimeter, corners, aspect ratio, circularity,
solidity and extent. Aspect ratio and extent use the rotated bounding rectangle.
The model is planned to use the last five, because area and perimeter describe
size rather than shape. A chart is in `documentation/feature_distributions.png`.

## Training and evaluation

```powershell
.\.venv\Scripts\python.exe ml\train_model.py
.\.venv\Scripts\python.exe ml\evaluate_model.py
```

The main model is **LightGBM**. A Decision Tree is the baseline. LightGBM is
tuned with a random search (40 settings, 5-fold cross-validation on the training
data), choosing the lowest log loss. All tried settings are saved in
`documentation/results/tuning_results.csv`.

| Model | Test accuracy | Test F1 (macro) |
|---|---|---|
| LightGBM, tuned | 99.83% | 99.83% |
| Decision Tree (baseline) | 99.50% | 99.50% |

These scores apply to clean synthetic images containing one shape, from the same
source as the training data, with hard-to-segment images excluded. They are not
a measure of accuracy on photographs or hand-drawn shapes. Full results are in
`documentation/results/`. The model is saved as `ml/shape_classifier.pkl`
(load it with the library versions in `ml/requirements.txt`).

## Prediction on multi-shape images

```powershell
.\.venv\Scripts\python.exe ml\predict_shapes.py sample_images\scenes\scene_1.png
.\.venv\Scripts\python.exe ml\evaluate_scenes.py
```

The first command prints JSON and saves a labelled image in `outputs/`. The
second draws 100 test scenes with known answers (solid shapes on white, not
touching). All 915 shapes were found and classified correctly, with no extra
detections.

Limitations:

- Shapes that touch or overlap are detected as one.
- The background must be plain and clearly different from the shapes.
- Shapes under 300 pixels in area are ignored.
- Unsupported shapes are still given one of the six labels, often with high
  confidence. In tests, rectangles were labelled square (99.4-99.9%), heptagons
  pentagon (80-100%) and octagons circle (96-100%).

## Backend API

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe backend\app.py
.\.venv\Scripts\python.exe -m unittest discover -s backend -v
```

The server runs at http://127.0.0.1:5000 (local computer only).

| Endpoint | Purpose |
|---|---|
| `GET /health` | Server status, model name and classes |
| `POST /predict` | Form field `image`; returns `total_shapes`, `counts`, `results` and `processed_image` (base64 PNG) |

Accepts PNG, JPEG, BMP and WEBP up to 5 MB and 20 megapixels. Errors are JSON
(`{"error": "..."}`) with status 400, 413, 415 or 500.

## Frontend

Needs Node.js. Start the backend first, then in a second window:

```powershell
npm --prefix frontend install
npm --prefix frontend run dev
```

Open the address Vite prints (normally http://localhost:5173). Requests to
`/api` are forwarded to the Flask server. Results below 80% confidence are
marked "check". A high score does not mean that the shape is supported or that
the label is correct.

## Report

See `documentation/project_report.md`.

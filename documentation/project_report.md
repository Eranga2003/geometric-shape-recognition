# AI-Based Geometric Shape Recognition System

**Name:**
**Student ID:**
**Module:**
**Date:**

## Abstract

This project is a web application that finds geometric shapes in an uploaded
image, classifies each one and counts them. Shapes are segmented with OpenCV,
described by geometric features and classified by a model trained in this
project. No pretrained model or external AI service is used. A tuned LightGBM
model is compared with a Decision Tree baseline. LightGBM classified 599 of 600
unseen test images correctly (99.83%). This figure applies to clean, synthetic,
single-shape images.

## 1. Objectives

1. Prepare a labelled dataset with separate training and testing sets.
2. Extract geometric features from each shape.
3. Train and tune LightGBM and compare it with a Decision Tree baseline.
4. Save the tuned model with Pickle and load it for prediction.
5. Provide the model through a Flask API and a React web interface.

**Scope:** six classes (circle, triangle, square, pentagon, hexagon, star).
Rectangle was in the original plan but is not in the chosen dataset, so it was
left out.

## 2. System architecture

```
React frontend
      |  image upload (HTTP)
Flask backend: file validation
      |
OpenCV: separate each shape from the background
      |
Feature extraction
      |
LightGBM (shape_classifier.pkl)
      |
Bounding boxes, counts and confidence (JSON)
      |
React results dashboard
```

Tools: Python 3.12, OpenCV, NumPy, pandas, scikit-learn 1.10.0, LightGBM
4.7.0, Matplotlib,
Flask, React and Vite. Everything runs on a CPU.

## 3. Dataset

### 3.1 Source

The images come from the public **2D geometric shapes dataset** by El Korchi
and Ghanou [1][2], licensed CC BY 4.0. It contains synthetic 200x200 RGB images
of one shape each, with random size, position, rotation and colours. The full
dataset has nine classes; the copy used here held 24,804 images.

### 3.2 Selection and split

`prepare_dataset.py` selects images at random with a fixed seed:

| Set | Per class | Total |
|---|---|---|
| Training | 500 | 3,000 |
| Testing | 100 | 600 |

An image was accepted only if exactly one complete shape could be separated
from its background.

| Class | Accepted | Rejected while selecting |
|---|---|---|
| Circle | 600 | 15 |
| Triangle | 600 | 49 |
| Square | 600 | 22 |
| Pentagon | 600 | 21 |
| Hexagon | 600 | 6 |
| Star | 600 | 56 |

Rejecting images removes difficult cases from both sets, so the test results
do not describe performance on very faint, very small or broken shapes.

`inspect_dataset.py` confirmed the counts and labels, found no unreadable or
duplicate images, and found no image shared between training and testing.

![Training samples](dataset_preview/train_samples.png)

## 4. Preprocessing

The same code (`preprocessing.py`) is used for training and prediction:

1. A 3x3 median blur reduces noise while keeping edges.
2. The background colour is estimated from the image border.
3. Pixels differing from it by more than 30 (on a 0-255 scale, strongest
   channel) are marked as shape.
4. On a white background, grey shadows are removed from colourful objects.
5. Outer contours of at least 300 pixels in area are kept.

Using only outer contours means hollow and solid stars have the same outline.

## 5. Feature extraction

| Feature | Definition |
|---|---|
| Area | Area inside the contour |
| Perimeter | Length of the contour |
| Corners | Vertices after polygon approximation (tolerance 2% of perimeter) |
| Aspect ratio | Long side / short side of the rotated bounding rectangle |
| Circularity | 4 x pi x area / perimeter squared |
| Solidity | Area / area of the convex hull |
| Extent | Area / area of the rotated bounding rectangle |

Median values in the training data:

| Class | Corners | Aspect ratio | Circularity | Solidity | Extent |
|---|---|---|---|---|---|
| Circle | 8 | 1.000 | 0.894 | 0.989 | 0.787 |
| Triangle | 3 | 1.144 | 0.561 | 0.971 | 0.513 |
| Square | 4 | 1.000 | 0.716 | 0.979 | 0.975 |
| Pentagon | 5 | 1.045 | 0.789 | 0.983 | 0.699 |
| Hexagon | 6 | 1.133 | 0.826 | 0.983 | 0.750 |
| Star | 10 | 1.048 | 0.261 | 0.497 | 0.347 |

![Feature distributions](feature_distributions.png)

The models use the last five features. Area and perimeter mainly describe size,
so they would tie the model to the image sizes seen in training. Including them
did not change cross-validation F1 (LightGBM with default settings, 0.9993 with
five and with seven features).

## 6. Model selection and tuning

**Main model: LightGBM.** It is a gradient boosting ensemble: it builds many
small decision trees one after another, and each new tree corrects errors of the
earlier ones. It was chosen because it works well with numeric table data such
as these features, trains quickly on a CPU, and gives a probability for each
class.

**Baseline: Decision Tree** with scikit-learn defaults, a single sequence of
feature thresholds.

**Tuning:** random search over 40 settings with 5-fold stratified
cross-validation on the training data only (seed 42). The setting with the
lowest log loss was chosen. Log loss measures how good the predicted
probabilities are; it was used because accuracy and F1 were almost equal for
many settings.

| Hyperparameter | Values searched | Chosen |
|---|---|---|
| n_estimators (number of trees) | 50, 100, 200, 400 | 400 |
| learning_rate | 0.01, 0.03, 0.05, 0.1, 0.2 | 0.1 |
| num_leaves | 7, 15, 31, 63 | 15 |
| max_depth | 3, 5, 7, no limit | 5 |
| min_child_samples | 5, 10, 20, 40 | 10 |
| reg_lambda | 0, 0.1, 1, 5 | 0 |

| Model (5-fold CV) | Accuracy | F1 (macro) | F1 std. dev. | Log loss |
|---|---|---|---|---|
| Decision Tree (baseline) | 0.9983 | 0.9983 | 0.0015 | 0.0601 |
| LightGBM, default | 0.9993 | 0.9993 | 0.0008 | 0.0023 |
| LightGBM, tuned | 0.9993 | 0.9993 | 0.0008 | 0.0017 |

Tuning lowered log loss but did not change accuracy or F1. The tuned score is
measured on the same folds used to choose the settings, so it is slightly
optimistic.

## 7. Evaluation

Results on the 600 unseen test images (macro averages):

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| LightGBM, tuned | 0.9983 | 0.9983 | 0.9983 | 0.9983 |
| Decision Tree (baseline) | 0.9950 | 0.9950 | 0.9950 | 0.9950 |

![Confusion matrices](results/confusion_matrices.png)

LightGBM's only error was one pentagon predicted as a hexagon. The two models
differ by two test images, so the advantage on accuracy is small. High scores
are expected: the images are clean and the features separate the classes well.

## 8. Model serialization

The tuned model is saved with Pickle as `ml/shape_classifier.pkl`, together with
its feature names, chosen settings and library versions. The evaluation script
and the backend load this file. A pickle file can run code when opened, so only
trusted files should be loaded, using the same library versions.
## 9. Web application

**Backend:** `GET /health` and `POST /predict`. The upload is checked by its
content; PNG, JPEG, BMP and WEBP up to 5 MB and 20 megapixels are accepted. The
response holds the total, counts, each shape's label, confidence and bounding
box, and the labelled image. Errors are returned as JSON with status codes.

**Frontend:** drag-and-drop upload, preview, loading indicator, labelled result
image, shape list with confidence, total, per-shape quantities, distribution
chart and error messages. Results below 80% confidence are marked for checking.

## 10. Testing

| Test | Result |
|---|---|
| Feature calculations on known shapes (4 unit tests) | Passed |
| API valid and invalid requests (11 tests) | Passed |
| 100 multi-shape scenes, 915 shapes | All found and classified; no extra detections |
| Browser: upload, analyse, clear, invalid files, backend stopped, phone width | Passed after one fix |

The browser check found that removing an image blanked the page; this was
fixed. The multi-shape scenes are drawn by `evaluate_scenes.py` with solid,
well-separated shapes on white, so they are an easy test.

## 11. Limitations

- Touching or overlapping shapes are detected as one.
- The background must be plain and contrast with the shapes.
- Shapes under 300 pixels in area are ignored.
- Photographs and hand drawings were not tested.
- There is no "unknown" class. In tests, rectangles were labelled square
  (99.4-99.9% confidence), heptagons pentagon (80-100%) and octagons circle
  (96-100%). Confidence therefore cannot be used to detect unsupported shapes.

## 12. Future work

- Add rectangle and octagon classes and an "unknown" rejection rule.
- Test and train with photographs and hand-drawn shapes.
- Separate touching shapes, for example with watershed segmentation.

## 13. Conclusion

The project covers the full Machine Learning workflow: dataset preparation,
feature extraction, training, evaluation, serialization and deployment in a web
application. Simple geometric features with a lightweight classifier work well
for clean flat shapes and run comfortably on an 8 GB laptop.

## References

1. A. El Korchi and Y. Ghanou, "2D geometric shapes dataset - for machine
   learning and pattern recognition," *Data in Brief*, vol. 32, 106090, 2020.
   https://doi.org/10.1016/j.dib.2020.106090
2. A. El Korchi, "2D geometric shapes dataset," Mendeley Data, V1, 2020,
   CC BY 4.0. https://doi.org/10.17632/wzr2yv7r53.1
3. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of
   Machine Learning Research*, vol. 12, pp. 2825-2830, 2011.
4. G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision
   Tree," *Advances in Neural Information Processing Systems*, vol. 30, 2017.
5. G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal of Software Tools*,
   2000.

## Appendix: how to run

See `README.md` in the project folder.

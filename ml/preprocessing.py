"""Shared image preprocessing.

The SAME functions are used by the dataset inspector, feature extraction
(training) and prediction (inference), so the model always sees shapes that
were segmented in exactly the same way.
"""

import cv2
import numpy as np

# Minimum colour difference (0-255, strongest channel) between a shape pixel
# and the background.
FOREGROUND_THRESHOLD = 30
# Contours smaller than this (in pixels) are treated as noise.
MIN_SHAPE_AREA = 300


def create_mask(image):
    """Return a binary mask (255 = shape, 0 = background) for a BGR image."""
    # Median blur removes pixel noise while keeping edges and corners sharp.
    blurred = cv2.medianBlur(image, 3)

    # Estimate the background colour from the outer border of the image,
    # so both light and dark backgrounds work.
    border = np.concatenate(
        [blurred[0], blurred[-1], blurred[:, 0], blurred[:, -1]]
    )
    background = np.median(border, axis=0)

    difference = np.abs(blurred.astype(np.int16) - background).max(axis=2)
    return np.where(difference > FOREGROUND_THRESHOLD, 255, 0).astype(np.uint8)


def find_shape_contours(image):
    """Return the outer contour of every shape found in a BGR image."""
    contours, _ = cv2.findContours(
        create_mask(image), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return [c for c in contours if cv2.contourArea(c) >= MIN_SHAPE_AREA]

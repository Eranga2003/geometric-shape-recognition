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
# Shadow removal, used only when the background is nearly white.
WHITE_BACKGROUND = 230
SHADOW_SATURATION = 45  # shadows are grey
SHADOW_VALUE = 40  # ... but not black
COLOURFUL_SATURATION = 100  # only clean objects more colourful than this
SHADOW_SHARE = 0.02  # ignore the thin soft edge of a clean flat shape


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
    mask = np.where(difference > FOREGROUND_THRESHOLD, 255, 0).astype(np.uint8)
    if background.min() > WHITE_BACKGROUND:
        mask = remove_shadows(blurred, mask)
    return mask


def remove_shadows(image, mask):
    """Cut grey shadows off colourful objects photographed on white.

    Grey or black shapes are left alone, because only objects that are mostly
    colourful are changed.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation, value = hsv[:, :, 1], hsv[:, :, 2]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cleaned = np.zeros_like(mask)

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        region = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(region, [contour], -1, 255, -1, offset=(-x, -y))
        inside = region > 0
        s, v = saturation[y:y + h, x:x + w], value[y:y + h, x:x + w]
        shadow = inside & (s < SHADOW_SATURATION) & (v > SHADOW_VALUE)

        if (np.median(s[inside]) > COLOURFUL_SATURATION
                and shadow.sum() > SHADOW_SHARE * inside.sum()):
            region[shadow] = 0
            region = cv2.morphologyEx(region, cv2.MORPH_OPEN, kernel,
                                      borderValue=0)
        cleaned[y:y + h, x:x + w] |= region
    return cleaned


def find_shape_contours(image):
    """Return the outer contour of every shape found in a BGR image."""
    contours, _ = cv2.findContours(
        create_mask(image), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return [c for c in contours if cv2.contourArea(c) >= MIN_SHAPE_AREA]

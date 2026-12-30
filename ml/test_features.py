"""Checks the feature calculations on shapes with known geometry.

Usage (from the ShapeRecognition folder):
    python -m unittest discover -s ml -v
"""

import unittest

import cv2
import numpy as np

from feature_extraction import extract_features
from preprocessing import find_shape_contours


def features_of(points=None, circle_radius=None):
    """Draw a dark shape on a white image and extract its features."""
    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    if circle_radius:
        cv2.circle(image, (100, 100), circle_radius, (40, 40, 40), -1)
    else:
        cv2.fillPoly(image, [np.round(points).astype(np.int32)], (40, 40, 40))
    contours = find_shape_contours(image)
    assert len(contours) == 1
    return extract_features(contours[0])


def square(angle):
    return cv2.boxPoints(((100, 100), (100, 100), angle))


class FeatureTests(unittest.TestCase):
    def test_square(self):
        features = features_of(square(0))
        self.assertEqual(features["corners"], 4)
        self.assertAlmostEqual(features["aspect_ratio"], 1.0, delta=0.02)
        self.assertAlmostEqual(features["extent"], 1.0, delta=0.02)
        self.assertAlmostEqual(features["circularity"], np.pi / 4, delta=0.02)

    def test_rotation_does_not_change_shape_features(self):
        features = features_of(square(30))
        self.assertEqual(features["corners"], 4)
        self.assertAlmostEqual(features["aspect_ratio"], 1.0, delta=0.03)
        self.assertAlmostEqual(features["extent"], 1.0, delta=0.04)

    def test_circle(self):
        features = features_of(circle_radius=60)
        self.assertGreater(features["circularity"], 0.87)
        self.assertGreater(features["solidity"], 0.97)

    def test_solid_star_has_ten_corners_and_low_solidity(self):
        angles = np.pi * np.arange(10) / 5
        radius = np.where(np.arange(10) % 2, 32, 80)
        points = 100 + radius[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])
        features = features_of(points)
        self.assertEqual(features["corners"], 10)
        self.assertLess(features["solidity"], 0.65)


if __name__ == "__main__":
    unittest.main()

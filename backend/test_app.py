"""API tests.

Usage (from the ShapeRecognition folder):
    python -m unittest discover -s backend -v
"""

import io
import unittest

import cv2
import numpy as np

from app import create_app


def encode(image, extension=".png"):
    return cv2.imencode(extension, image)[1].tobytes()


def two_shapes():
    """A white image with one square and one circle."""
    image = np.full((200, 400, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (50, 50), (150, 150), (40, 40, 200), -1)
    cv2.circle(image, (300, 100), 60, (200, 80, 40), -1)
    return image


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()

    def post(self, data, filename="image.png"):
        return self.client.post("/predict",
                                data={"image": (io.BytesIO(data), filename)},
                                content_type="multipart/form-data")

    def assert_error(self, response, status):
        self.assertEqual(response.status_code, status)
        self.assertIn("error", response.get_json())

    def test_health(self):
        self.assertEqual(self.client.get("/health").get_json()["status"], "ok")

    def test_predicts_and_counts_shapes(self):
        response = self.post(encode(two_shapes()))
        body = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(body["total_shapes"], 2)
        self.assertEqual(body["counts"], {"square": 1, "circle": 1})
        self.assertTrue(body["processed_image"].startswith("data:image/png;base64,"))

    def test_image_without_shapes(self):
        blank = np.full((100, 100, 3), 255, dtype=np.uint8)
        self.assertEqual(self.post(encode(blank)).get_json()["total_shapes"], 0)

    def test_no_file(self):
        self.assert_error(self.client.post("/predict"), 400)

    def test_empty_file(self):
        self.assert_error(self.post(b""), 400)

    def test_not_an_image(self):
        self.assert_error(self.post(b"just some text"), 415)

    def test_unsupported_image_type(self):
        self.assert_error(self.post(encode(two_shapes(), ".tiff"), "a.png"), 415)

    def test_damaged_image(self):
        self.assert_error(self.post(encode(two_shapes())[:60]), 400)

    def test_file_too_large(self):
        self.assert_error(self.post(b"0" * (6 * 1024 * 1024)), 413)

    def test_dimensions_too_large(self):
        huge = np.zeros((5000, 5000), dtype=np.uint8)  # small file, 25 MP
        self.assert_error(self.post(encode(huge)), 413)

    def test_wrong_method(self):
        self.assert_error(self.client.get("/predict"), 405)


if __name__ == "__main__":
    unittest.main()

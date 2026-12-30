"""Flask REST API for the shape recognition model.

Usage (from the ShapeRecognition folder):
    python backend/app.py

Endpoints:
    GET  /health   check that the server and model are ready
    POST /predict  multipart form with an image in the field "image"
"""

import base64
import io
import sys
from pathlib import Path

import cv2
from flask import Flask, jsonify, request
from PIL import Image
from werkzeug.exceptions import HTTPException

# Reuse the training code, so preprocessing is identical at inference.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))
from predict_shapes import load_image, load_model, predict_shapes  # noqa: E402

MAX_UPLOAD_MB = 5
MAX_PIXELS = 20_000_000  # stops tiny files that expand to enormous images
ALLOWED_FORMATS = {"PNG", "JPEG", "BMP", "WEBP"}


class UploadError(Exception):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


def read_upload():
    """Validate the uploaded file and return it as a BGR image."""
    file = request.files.get("image")
    if file is None or not file.filename:
        raise UploadError('No image was uploaded (form field "image").', 400)
    data = file.read()
    if not data:
        raise UploadError("The uploaded file is empty.", 400)

    # Check the real content; a file extension can be anything.
    try:
        with Image.open(io.BytesIO(data)) as header:
            image_format, (width, height) = header.format, header.size
    except Image.DecompressionBombError:
        raise UploadError("The image dimensions are too large.", 413)
    except Exception:
        raise UploadError("The file is not a readable image.", 415)

    if image_format not in ALLOWED_FORMATS:
        raise UploadError("Only PNG, JPEG, BMP and WEBP images are supported.", 415)
    if width * height > MAX_PIXELS:
        raise UploadError("The image dimensions are too large.", 413)

    try:
        return load_image(data)
    except (ValueError, cv2.error):
        raise UploadError("The image is damaged and could not be opened.", 400)


def to_data_url(image):
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Could not encode the result image")
    return "data:image/png;base64," + base64.b64encode(buffer).decode("ascii")


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    saved = load_model()  # loaded once at start-up, not on every request

    @app.get("/health")
    def health():
        return jsonify(status="ok", model=saved["name"],
                       classes=[str(c) for c in saved["model"].classes_])

    @app.post("/predict")
    def predict():
        summary, annotated = predict_shapes(read_upload(), saved)
        return jsonify(**summary, processed_image=to_data_url(annotated))

    # Every error is returned as JSON: {"error": "..."}.
    @app.errorhandler(UploadError)
    def upload_error(error):
        return jsonify(error=str(error)), error.status

    @app.errorhandler(HTTPException)
    def http_error(error):
        message = error.description
        if error.code == 413:
            message = f"The file is larger than {MAX_UPLOAD_MB} MB."
        return jsonify(error=message), error.code

    @app.errorhandler(Exception)
    def unexpected_error(error):
        app.logger.exception("Unhandled error")  # details stay on the server
        return jsonify(error="The server could not process the image."), 500

    return app


if __name__ == "__main__":
    # Listens on this computer only; debug mode is off.
    create_app().run(host="127.0.0.1", port=5000)

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _build_object_png(width: int = 120, height: int = 80) -> bytes:
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (25, 20), (95, 60), (50, 80, 160), -1)
    cv2.circle(image, (int(width * 0.7), int(height * 0.55)), 12, (200, 60, 60), -1)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_segmentation_grabcut_returns_binary_mask():
    payload = _build_object_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/grabcut?iterations=5",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")

    decoded = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded is not None
    assert decoded.shape == (80, 120)
    assert decoded.dtype == np.uint8
    unique_values = set(np.unique(decoded).tolist())
    assert unique_values.issubset({0, 255})
    assert len(unique_values) > 1


def test_segmentation_grabcut_rejects_invalid_iterations():
    payload = _build_object_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/grabcut?iterations=0",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "iterations must be an integer between 1 and 20"


def test_segmentation_grabcut_rejects_incomplete_rectangle():
    payload = _build_object_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/grabcut?rect_x=10&rect_y=10&rect_w=20",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "rect_x, rect_y, rect_w and rect_h must be provided together"

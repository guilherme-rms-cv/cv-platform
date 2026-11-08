import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _build_circle_object_png(width: int = 120, height: int = 80) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.circle(image, (width // 2, height // 2), 18, (230, 230, 230), -1)
    cv2.rectangle(image, (12, 10), (24, 22), (80, 140, 210), -1)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_segmentation_level_set_returns_binary_mask_png():
    payload = _build_circle_object_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/level-set?iterations=200&smooth_sigma=1.0&time_step=0.2",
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


def test_segmentation_level_set_rejects_invalid_iterations():
    payload = _build_circle_object_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/level-set?iterations=5",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "iterations must be an integer between 10 and 600"


def test_segmentation_level_set_rejects_incomplete_init_circle():
    payload = _build_circle_object_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/level-set?init_cx=60&init_cy=40",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "init_cx, init_cy and init_radius must be provided together"


def test_segmentation_level_set_synthetic_stability_with_guided_init():
    payload = _build_circle_object_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/level-set?iterations=220&init_cx=60&init_cy=40&init_radius=16",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 200
    decoded = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded is not None

    assert decoded[40, 60] == 255
    assert decoded[4, 4] == 0

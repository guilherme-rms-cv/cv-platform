import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _build_shape_png(width: int = 120, height: int = 80) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.ellipse(image, (width // 2, height // 2), (25, 15), 15, 0, 360, (220, 220, 220), -1)
    cv2.rectangle(image, (12, 12), (30, 28), (80, 120, 200), -1)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_segmentation_snakes_returns_binary_mask_png():
    payload = _build_shape_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/snakes?iterations=140&points_count=100&edge_weight=1.8",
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


def test_segmentation_snakes_rejects_invalid_iterations():
    payload = _build_shape_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/snakes?iterations=5",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "iterations must be an integer between 10 and 500"


def test_segmentation_snakes_rejects_incomplete_init_circle():
    payload = _build_shape_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/snakes?init_cx=60&init_cy=40",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "init_cx, init_cy and init_radius must be provided together"


def test_segmentation_snakes_guided_init_keeps_output_contract():
    payload = _build_shape_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/snakes?init_cx=60&init_cy=40&init_radius=18&iterations=120",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 200
    decoded = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded is not None
    assert decoded.shape == (80, 120)
    assert decoded.min() >= 0
    assert decoded.max() <= 255

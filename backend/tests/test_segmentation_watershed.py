import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _build_circle_png(width: int = 120, height: int = 80) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    center = (width // 2, height // 2)
    cv2.circle(image, center, min(width, height) // 3, (200, 200, 200), -1)
    cv2.circle(image, (width // 5, height // 3), min(width, height) // 12, (50, 50, 50), -1)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_segmentation_watershed_returns_png_mask():
    payload = _build_circle_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/watershed?marker_count=3&threshold=127&kernel_size=5",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")

    decoded = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded is not None
    assert decoded.shape == (80, 120)
    assert decoded.dtype == np.uint8
    unique_values = set(np.unique(decoded).tolist())
    assert unique_values.issubset(set(range(256)))
    assert len(unique_values) > 2


def test_segmentation_watershed_rejects_invalid_marker_count():
    payload = _build_circle_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/watershed?marker_count=1",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "marker_count must be an integer between 2 and 10"


def test_segmentation_watershed_rejects_invalid_kernel_size():
    payload = _build_circle_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/watershed?kernel_size=4",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "kernel_size must be an odd integer greater than or equal to 3"

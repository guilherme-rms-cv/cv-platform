import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _build_shape_png(width: int = 120, height: int = 80) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.circle(image, (width // 2, height // 2), 18, (220, 220, 220), -1)
    cv2.rectangle(image, (15, 12), (30, 28), (80, 150, 220), -1)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


@pytest.mark.parametrize(
    ("path", "query"),
    [
        ("/api/v1/image-processing/segmentation/snakes", "iterations=130&points_count=120"),
        ("/api/v1/image-processing/segmentation/level-set", "iterations=220&time_step=0.2"),
    ],
)
def test_advanced_segmentation_contract_returns_binary_png(path: str, query: str):
    payload = _build_shape_png()
    response = client.post(
        f"{path}?{query}",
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


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/image-processing/segmentation/snakes",
        "/api/v1/image-processing/segmentation/level-set",
    ],
)
def test_advanced_segmentation_contract_rejects_incomplete_guided_init(path: str):
    payload = _build_shape_png()
    response = client.post(
        f"{path}?init_cx=60&init_cy=40",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "init_cx, init_cy and init_radius must be provided together"

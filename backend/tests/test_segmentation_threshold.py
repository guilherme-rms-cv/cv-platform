import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _build_gradient_png(width: int = 120, height: int = 80) -> bytes:
    gradient = np.tile(np.linspace(0, 255, width, dtype=np.uint8), (height, 1))
    image = cv2.merge((gradient, gradient, gradient))
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


@pytest.mark.parametrize(
    "query",
    [
        "method=simple",
        "method=binary",
        "method=binary_inverse",
        "method=otsu",
        "method=triangle",
        "method=adaptive_mean&block_size=11&c=2",
        "method=adaptive_gaussian&block_size=11&c=2",
        "method=local&block_size=11&c=2",
    ],
)
def test_segmentation_threshold_methods_return_binary_png(query: str):
    payload = _build_gradient_png()
    response = client.post(
        f"/api/v1/image-processing/segmentation/threshold?{query}",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")
    decoded = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded is not None
    assert decoded.shape == (80, 120)
    unique_values = set(np.unique(decoded).tolist())
    assert unique_values.issubset({0, 255})


def test_segmentation_threshold_rejects_invalid_method():
    payload = _build_gradient_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/threshold?method=invalid",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 400
    assert (
        response.json()["detail"]
        == "method must be one of: adaptive_gaussian, adaptive_mean, binary, binary_inverse, local, otsu, simple, triangle"
    )


def test_segmentation_threshold_rejects_invalid_adaptive_block_size():
    payload = _build_gradient_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/threshold?method=adaptive_mean&block_size=10",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "block_size must be an odd integer greater than or equal to 3"

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _build_test_png(width: int = 100, height: int = 80) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (70, 60), (255, 255, 255), thickness=-1)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


@pytest.mark.parametrize(
    "operation",
    [
        "erosion",
        "dilation",
        "opening",
        "closing",
        "morphological_gradient",
        "top_hat",
        "black_hat",
    ],
)
@pytest.mark.parametrize("kernel_shape", ["rect", "ellipse", "cross"])
def test_morphology_fundamental_operations_return_png(operation: str, kernel_shape: str):
    payload = _build_test_png()
    response = client.post(
        f"/api/v1/image-processing/morphology/apply?operation={operation}&kernel_size=3&kernel_shape={kernel_shape}&iterations=1",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")

    decoded = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded is not None
    assert decoded.shape[0] == 80
    assert decoded.shape[1] == 100
    assert decoded.min() >= 0
    assert decoded.max() <= 255


def test_morphology_rejects_invalid_operation():
    payload = _build_test_png()
    response = client.post(
        "/api/v1/image-processing/morphology/apply?operation=invalid",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert "operation must be one of:" in response.json()["detail"]


def test_morphology_rejects_even_kernel_size():
    payload = _build_test_png()
    response = client.post(
        "/api/v1/image-processing/morphology/apply?operation=erosion&kernel_size=4",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "kernel_size must be an odd integer greater than or equal to 3"


def test_morphology_rejects_invalid_kernel_shape():
    payload = _build_test_png()
    response = client.post(
        "/api/v1/image-processing/morphology/apply?operation=erosion&kernel_shape=invalid",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "kernel_shape must be one of: cross, ellipse, rect"

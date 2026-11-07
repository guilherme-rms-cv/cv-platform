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


@pytest.mark.parametrize("method", ["roberts", "prewitt", "sobel", "scharr", "laplacian"])
def test_classical_edges_methods_return_png(method: str):
    payload = _build_test_png()
    response = client.post(
        f"/api/v1/image-processing/edges/classical?method={method}&kernel_size=3",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")
    decoded = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded is not None
    assert decoded.shape[0] == 80
    assert decoded.shape[1] == 100
    assert len(decoded.shape) == 2
    assert decoded.min() >= 0
    assert decoded.max() <= 255


def test_classical_edges_rejects_invalid_method():
    payload = _build_test_png()
    response = client.post(
        "/api/v1/image-processing/edges/classical?method=invalid&kernel_size=3",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert "method must be one of: laplacian, prewitt, roberts, scharr, sobel" == response.json()["detail"]


@pytest.mark.parametrize("method", ["sobel", "laplacian"])
def test_classical_edges_rejects_even_kernel_for_kernel_dependent_methods(method: str):
    payload = _build_test_png()
    response = client.post(
        f"/api/v1/image-processing/edges/classical?method={method}&kernel_size=4",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "kernel_size must be an odd integer greater than or equal to 3"

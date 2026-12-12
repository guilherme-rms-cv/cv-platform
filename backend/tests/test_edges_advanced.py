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
    ("method", "query"),
    [
        ("canny", "method=canny&threshold1=40&threshold2=120"),
        ("log", "method=log&kernel_size=3&sigma=1.0"),
        ("dog", "method=dog&kernel_size=3&sigma=1.0&sigma2=2.0"),
        ("zero_crossing", "method=zero_crossing&kernel_size=3&sigma=1.0"),
    ],
)
def test_advanced_edges_methods_return_png(method: str, query: str):
    payload = _build_test_png()
    response = client.post(
        f"/api/v1/image-processing/edges/advanced?{query}",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 200, method
    assert response.headers["content-type"].startswith("image/png")
    decoded = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded is not None
    assert decoded.shape[0] == 80
    assert decoded.shape[1] == 100
    assert len(decoded.shape) == 2
    assert decoded.min() >= 0
    assert decoded.max() <= 255


def test_advanced_edges_dog_normalizes_absolute_difference():
    payload = _build_test_png()
    response = client.post(
        "/api/v1/image-processing/edges/advanced?method=dog&kernel_size=3&sigma=1.0&sigma2=2.0",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 200
    decoded = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded is not None
    assert decoded.max() == 255


def test_advanced_edges_rejects_invalid_method():
    payload = _build_test_png()
    response = client.post(
        "/api/v1/image-processing/edges/advanced?method=invalid",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "method must be one of: canny, dog, log, zero_crossing"


def test_advanced_edges_rejects_invalid_canny_threshold_order():
    payload = _build_test_png()
    response = client.post(
        "/api/v1/image-processing/edges/advanced?method=canny&threshold1=120&threshold2=80",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "threshold1 must be lower than threshold2"


def test_advanced_edges_rejects_invalid_dog_sigma_order():
    payload = _build_test_png()
    response = client.post(
        "/api/v1/image-processing/edges/advanced?method=dog&kernel_size=3&sigma=2.0&sigma2=1.0",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "sigma2 must be greater than sigma for dog filter"


def test_advanced_edges_rejects_even_kernel_for_zero_crossing():
    payload = _build_test_png()
    response = client.post(
        "/api/v1/image-processing/edges/advanced?method=zero_crossing&kernel_size=4&sigma=1.0",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "kernel_size must be an odd integer greater than or equal to 3"

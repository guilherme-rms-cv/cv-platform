import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _build_test_png(width: int = 100, height: int = 80) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (40, 55), (255, 255, 255), thickness=-1)
    cv2.circle(image, (70, 40), 14, (80, 200, 120), thickness=-1)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


@pytest.mark.parametrize(
    "query",
    [
        "transform_id=translate&tx=8&ty=-5",
        "transform_id=rotate&angle=25",
        "transform_id=scale&scale_x=1.2&scale_y=0.8",
        "transform_id=reflect&reflect_axis=both",
        "transform_id=shear&shear_x=0.2&shear_y=-0.1",
        "transform_id=affine&affine_a00=1&affine_a01=0.2&affine_a02=0&affine_a10=0.1&affine_a11=1&affine_a12=0",
        "transform_id=perspective&perspective_p00=1&perspective_p01=0&perspective_p02=0&perspective_p10=0&perspective_p11=1&perspective_p12=0&perspective_p20=0.001&perspective_p21=0.0005&perspective_p22=1",
    ],
)
def test_geometric_transformations_return_valid_png(query: str):
    payload = _build_test_png()
    response = client.post(
        f"/api/v1/image-processing/geometric/transform?{query}&interpolation=bilinear",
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


def test_geometric_transformations_reject_invalid_transform_id():
    payload = _build_test_png()
    response = client.post(
        "/api/v1/image-processing/geometric/transform?transform_id=invalid",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert (
        response.json()["detail"]
        == "transform_id must be one of: affine, perspective, reflect, rotate, scale, shear, translate"
    )


def test_geometric_transformations_reject_invalid_interpolation():
    payload = _build_test_png()
    response = client.post(
        "/api/v1/image-processing/geometric/transform?transform_id=rotate&interpolation=invalid",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "interpolation must be one of: bilinear, bicubic, lanczos, nearest"


def test_geometric_transformations_reject_degenerate_affine_matrix():
    payload = _build_test_png()
    response = client.post(
        "/api/v1/image-processing/geometric/transform?transform_id=affine&affine_a00=1&affine_a01=2&affine_a10=2&affine_a11=4",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "affine matrix is degenerate (determinant must be non-zero)"


def test_geometric_transformations_reject_out_of_range_shear():
    payload = _build_test_png()
    response = client.post(
        "/api/v1/image-processing/geometric/transform?transform_id=shear&shear_x=3.0",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "shear_x and shear_y must be between -2.0 and 2.0"

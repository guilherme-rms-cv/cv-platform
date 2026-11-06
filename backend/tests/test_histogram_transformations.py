import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _build_gradient_png(width: int = 120, height: int = 80) -> bytes:
    gradient = np.tile(np.linspace(0, 255, width, dtype=np.uint8), (height, 1))
    image = cv2.merge((gradient, np.flipud(gradient), gradient))
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


@pytest.mark.parametrize(
    "query",
    [
        "transform_id=equalization",
        "transform_id=clahe&clip_limit=2.0&tile_grid_size=8",
        "transform_id=histogram_stretching&lower_percentile=2&upper_percentile=98",
        "transform_id=contrast_stretching",
        "transform_id=gamma&gamma=1.2",
        "transform_id=log&gain=1.0",
        "transform_id=power_law&power=1.4",
    ],
)
def test_histogram_transform_smoke_outputs_png(query: str):
    payload = _build_gradient_png()
    response = client.post(
        f"/api/v1/image-processing/histogram/transform?{query}",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")

    decoded = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded is not None
    assert decoded.shape == (80, 120)
    assert decoded.min() >= 0
    assert decoded.max() <= 255


def test_histogram_transform_rejects_invalid_transform_id():
    payload = _build_gradient_png()
    response = client.post(
        "/api/v1/image-processing/histogram/transform?transform_id=invalid",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 400
    assert "transform_id must be one of:" in response.json()["detail"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "transform_id=histogram_stretching&lower_percentile=99&upper_percentile=2",
            "lower_percentile must be less than upper_percentile and both in [0, 100]",
        ),
    ],
)
def test_histogram_transform_validates_parameters(query: str, expected: str):
    payload = _build_gradient_png()
    response = client.post(
        f"/api/v1/image-processing/histogram/transform?{query}",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == expected

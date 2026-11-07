import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _build_metrics_test_png(width: int = 120, height: int = 90) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.rectangle(image, (15, 15), (105, 75), (255, 255, 255), thickness=-1)
    cv2.rectangle(image, (45, 35), (75, 55), (0, 0, 0), thickness=-1)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_contours_metrics_returns_structured_metrics_payload():
    payload = _build_metrics_test_png()
    response = client.post(
        "/api/v1/image-processing/contours/metrics?mode=external",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "external"
    assert body["contour_count"] >= 1
    assert len(body["metrics"]) == body["contour_count"]

    first = body["metrics"][0]
    assert first["area"] > 0
    assert first["perimeter"] > 0
    assert first["bounding_box"]["width"] > 0
    assert first["bounding_box"]["height"] > 0
    assert first["convex_hull"]["point_count"] >= 3
    assert 0.0 <= first["solidity"] <= 1.0
    assert 0.0 <= first["extent"] <= 1.0
    assert first["aspect_ratio"] > 0
    assert first["circularity"] > 0
    assert first["centroid"]["x"] is not None
    assert first["centroid"]["y"] is not None


def test_contours_metrics_internal_includes_hierarchy():
    payload = _build_metrics_test_png()
    response = client.post(
        "/api/v1/image-processing/contours/metrics?mode=internal",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "internal"
    assert "hierarchy" in body
    assert isinstance(body["hierarchy"], list)


def test_contours_metrics_rejects_invalid_mode():
    payload = _build_metrics_test_png()
    response = client.post(
        "/api/v1/image-processing/contours/metrics?mode=invalid",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "mode must be one of: contours, external, hierarchical, internal"

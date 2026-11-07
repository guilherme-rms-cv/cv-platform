import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _build_contour_test_png(width: int = 120, height: int = 90) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.rectangle(image, (15, 15), (105, 75), (255, 255, 255), thickness=-1)
    cv2.circle(image, (60, 45), 10, (0, 0, 0), thickness=-1)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_contours_approximation_returns_structured_output():
    payload = _build_contour_test_png()
    response = client.post(
        "/api/v1/image-processing/contours/approximate?mode=contours&epsilon_ratio=0.02",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "contours"
    assert isinstance(body["contour_count"], int)
    assert body["contour_count"] == len(body["approximations"])

    for item in body["approximations"]:
        assert "index" in item
        assert "original_point_count" in item
        assert "approximated_point_count" in item
        assert "epsilon_ratio" in item
        assert "epsilon" in item
        assert "points" in item
        assert item["approximated_point_count"] <= item["original_point_count"]
        assert isinstance(item["points"], list)


def test_contours_approximation_epsilon_tolerance_affects_point_count():
    payload = _build_contour_test_png()
    low = client.post(
        "/api/v1/image-processing/contours/approximate?mode=contours&epsilon_ratio=0.005",
        files={"file": ("sample.png", payload, "image/png")},
    )
    high = client.post(
        "/api/v1/image-processing/contours/approximate?mode=contours&epsilon_ratio=0.05",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert low.status_code == 200
    assert high.status_code == 200

    low_points = sum(item["approximated_point_count"] for item in low.json()["approximations"])
    high_points = sum(item["approximated_point_count"] for item in high.json()["approximations"])
    assert high_points <= low_points


def test_contours_approximation_includes_hierarchy_for_hierarchical_mode():
    payload = _build_contour_test_png()
    response = client.post(
        "/api/v1/image-processing/contours/approximate?mode=hierarchical&epsilon_ratio=0.02",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "hierarchical"
    assert "hierarchy" in body
    assert isinstance(body["hierarchy"], list)


def test_contours_approximation_rejects_invalid_parameters():
    payload = _build_contour_test_png()
    invalid_mode = client.post(
        "/api/v1/image-processing/contours/approximate?mode=invalid&epsilon_ratio=0.02",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert invalid_mode.status_code == 400
    assert invalid_mode.json()["detail"] == "mode must be one of: contours, external, hierarchical, internal"

    invalid_epsilon = client.post(
        "/api/v1/image-processing/contours/approximate?mode=contours&epsilon_ratio=0",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert invalid_epsilon.status_code == 422

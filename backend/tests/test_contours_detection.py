import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _build_contour_test_png(width: int = 120, height: int = 90) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.rectangle(image, (15, 15), (105, 75), (255, 255, 255), thickness=-1)
    cv2.rectangle(image, (45, 35), (75, 55), (0, 0, 0), thickness=-1)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


@pytest.mark.parametrize("mode", ["contours", "external", "internal", "hierarchical"])
def test_contours_detection_modes_return_structured_json(mode: str):
    payload = _build_contour_test_png()
    response = client.post(
        f"/api/v1/image-processing/contours/detect?mode={mode}",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == mode
    assert isinstance(body["contour_count"], int)
    assert isinstance(body["contours"], list)
    assert body["contour_count"] == len(body["contours"])

    for contour in body["contours"]:
        assert "index" in contour
        assert "point_count" in contour
        assert "points" in contour
        assert isinstance(contour["points"], list)

    if mode in {"internal", "hierarchical"}:
        assert "hierarchy" in body
        assert isinstance(body["hierarchy"], list)


def test_contours_detection_internal_finds_hole_contour():
    payload = _build_contour_test_png()
    response = client.post(
        "/api/v1/image-processing/contours/detect?mode=internal",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "internal"
    assert body["contour_count"] >= 1


def test_contours_detection_rejects_invalid_mode():
    payload = _build_contour_test_png()
    response = client.post(
        "/api/v1/image-processing/contours/detect?mode=invalid",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "mode must be one of: contours, external, hierarchical, internal"

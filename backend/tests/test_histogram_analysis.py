import numpy as np
import cv2
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _build_gradient_png(width: int = 120, height: int = 80) -> bytes:
    gradient = np.tile(np.linspace(0, 255, width, dtype=np.uint8), (height, 1))
    image = cv2.merge((gradient, np.flipud(gradient), gradient))
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def _pixel_count(width: int = 120, height: int = 80) -> int:
    return width * height


def test_histogram_intensity_sum_matches_total_pixels():
    payload = _build_gradient_png()
    response = client.post(
        "/api/v1/image-processing/histogram/intensity?bins=256",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "intensity"
    assert len(body["bins"]) == 257
    assert len(body["counts"]) == 256
    assert int(round(sum(body["counts"]))) == _pixel_count()


def test_histogram_rgb_channel_sums_match_total_pixels():
    payload = _build_gradient_png()
    response = client.post(
        "/api/v1/image-processing/histogram/rgb?bins=128",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "rgb"
    assert len(body["bins"]) == 129
    for channel in ("r", "g", "b"):
        counts = body["channels"][channel]
        assert len(counts) == 128
        assert int(round(sum(counts))) == _pixel_count()


def test_histogram_channel_and_invalid_channel_id():
    payload = _build_gradient_png()
    response = client.post(
        "/api/v1/image-processing/histogram/channel?channel_id=cb&bins=64",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "channel"
    assert body["channel_id"] == "cb"
    assert len(body["counts"]) == 64
    assert int(round(sum(body["counts"]))) == _pixel_count()

    invalid = client.post(
        "/api/v1/image-processing/histogram/channel?channel_id=invalid&bins=64",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert invalid.status_code == 400
    assert "channel_id must be one of:" in invalid.json()["detail"]

    hue = client.post(
        "/api/v1/image-processing/histogram/channel?channel_id=h&bins=64",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert hue.status_code == 200
    assert hue.json()["bins"][-1] == 180


def test_histogram_normalized_sum_is_one():
    payload = _build_gradient_png()
    response = client.post(
        "/api/v1/image-processing/histogram/normalized?bins=256",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "normalized"
    values = body["counts"]
    assert len(values) == 256
    assert all(0.0 <= v <= 1.0 for v in values)
    assert abs(sum(values) - 1.0) < 1e-6


def test_histogram_cumulative_is_monotonic_and_ends_at_total_pixels():
    payload = _build_gradient_png()
    response = client.post(
        "/api/v1/image-processing/histogram/cumulative?bins=256",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    values = body["counts"]
    assert body["type"] == "cumulative"
    assert len(values) == 256
    assert all(values[i] <= values[i + 1] for i in range(len(values) - 1))
    assert int(round(values[-1])) == _pixel_count()


def test_histogram_hsv_sums_and_2d_shape():
    payload = _build_gradient_png()
    hsv_response = client.post(
        "/api/v1/image-processing/histogram/hsv?bins=64",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert hsv_response.status_code == 200
    hsv_body = hsv_response.json()
    assert hsv_body["type"] == "hsv"
    assert hsv_body["bins_by_channel"]["h"][-1] == 180
    assert hsv_body["bins_by_channel"]["s"][-1] == 256
    assert hsv_body["bins_by_channel"]["v"][-1] == 256
    for channel in ("h", "s", "v"):
        values = hsv_body["channels"][channel]
        assert len(values) == 64
        assert int(round(sum(values))) == _pixel_count()

    hist2d_response = client.post(
        "/api/v1/image-processing/histogram/2d?h_bins=18&s_bins=16",
        files={"file": ("sample.png", payload, "image/png")},
    )
    assert hist2d_response.status_code == 200
    hist2d = hist2d_response.json()
    assert hist2d["type"] == "2d"
    assert hist2d["h_bins"] == 18
    assert hist2d["s_bins"] == 16
    assert len(hist2d["counts"]) == 18
    assert len(hist2d["counts"][0]) == 16
    total_2d = sum(sum(row) for row in hist2d["counts"])
    assert int(round(total_2d)) == _pixel_count()

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _build_clusters_png(width: int = 120, height: int = 80) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :width // 2] = (30, 60, 120)
    image[:, width // 2:] = (180, 120, 50)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_segmentation_kmeans_returns_segmented_png():
    payload = _build_clusters_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/kmeans?n_clusters=3&max_iter=10&attempts=3&epsilon=1.0",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")

    decoded = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded is not None
    assert decoded.shape == (80, 120)
    assert decoded.dtype == np.uint8
    unique_values = set(np.unique(decoded).tolist())
    assert unique_values.issubset(set(range(256)))
    assert len(unique_values) > 2


def test_segmentation_kmeans_rejects_invalid_cluster_count():
    payload = _build_clusters_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/kmeans?n_clusters=1",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "n_clusters must be an integer between 2 and 8"


def test_segmentation_kmeans_rejects_invalid_max_iter():
    payload = _build_clusters_png()
    response = client.post(
        "/api/v1/image-processing/segmentation/kmeans?max_iter=0",
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "max_iter must be an integer between 1 and 100"

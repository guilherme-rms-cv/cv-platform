import cv2
import numpy as np

from app.services.image_processing.io_utils import decode_image, encode_png, validate_dimensions
from app.services.image_processing.thresholding import apply_threshold_from_bytes


_SUPPORTED_THRESHOLD_SEGMENTATION_METHODS = {
    "simple",
    "binary",
    "binary_inverse",
    "otsu",
    "triangle",
    "adaptive_mean",
    "adaptive_gaussian",
    "local",
}


def apply_threshold_segmentation_from_bytes(
    image_bytes: bytes,
    method: str,
    threshold: float = 127.0,
    max_value: float = 255.0,
    block_size: int = 11,
    c: float = 2.0,
) -> bytes:
    method_key = method.lower()
    if method_key not in _SUPPORTED_THRESHOLD_SEGMENTATION_METHODS:
        raise ValueError(
            "method must be one of: adaptive_gaussian, adaptive_mean, binary, binary_inverse, "
            "local, otsu, simple, triangle"
        )

    return apply_threshold_from_bytes(
        image_bytes=image_bytes,
        method=method_key,
        threshold=threshold,
        max_value=max_value,
        block_size=block_size,
        c=c,
    )


def apply_watershed_segmentation_from_bytes(
    image_bytes: bytes,
    marker_count: int = 3,
    threshold: float = 127.0,
    kernel_size: int = 5,
) -> bytes:
    image = decode_image(image_bytes)
    validate_dimensions(image)

    if not isinstance(marker_count, int) or not (2 <= marker_count <= 10):
        raise ValueError("marker_count must be an integer between 2 and 10")
    if not isinstance(kernel_size, int) or kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd integer greater than or equal to 3")
    if not (0.0 <= threshold <= 255.0):
        raise ValueError("threshold must be between 0 and 255")

    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(grayscale, (kernel_size, kernel_size), 0)
    _, binary = cv2.threshold(blurred, threshold, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.35 * dist.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(binary, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers.astype(np.int32) + 1
    markers[unknown == 255] = 0

    if markers.max() < marker_count:
        seed_mask = np.zeros_like(grayscale, dtype=np.uint8)
        for index in range(marker_count):
            y = int((index + 0.5) * grayscale.shape[0] / marker_count)
            x = int((index + 0.5) * grayscale.shape[1] / marker_count)
            cv2.circle(seed_mask, (x, y), max(2, min(grayscale.shape) // 20), 255, -1)
        _, seed_markers = cv2.connectedComponents(seed_mask)
        markers = seed_markers.astype(np.int32) + 1
        markers[unknown == 255] = 0

    watershed_image = cv2.cvtColor(grayscale, cv2.COLOR_GRAY2BGR)
    cv2.watershed(watershed_image, markers)

    normalized = markers - markers.min()
    scale = max(1, markers.max() - markers.min())
    output = np.uint8(np.clip((normalized / scale) * 255, 0, 255))
    return encode_png(output)


def apply_kmeans_segmentation_from_bytes(
    image_bytes: bytes,
    n_clusters: int = 3,
    max_iter: int = 10,
    attempts: int = 5,
    epsilon: float = 1.0,
) -> bytes:
    image = decode_image(image_bytes)
    validate_dimensions(image)

    if not isinstance(n_clusters, int) or not (2 <= n_clusters <= 8):
        raise ValueError("n_clusters must be an integer between 2 and 8")
    if not isinstance(max_iter, int) or not (1 <= max_iter <= 100):
        raise ValueError("max_iter must be an integer between 1 and 100")
    if not isinstance(attempts, int) or not (1 <= attempts <= 20):
        raise ValueError("attempts must be an integer between 1 and 20")
    if not (0.1 <= epsilon <= 10.0):
        raise ValueError("epsilon must be between 0.1 and 10.0")

    pixels = image.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, max_iter, epsilon)
    _, labels, _ = cv2.kmeans(
        pixels,
        n_clusters,
        None,
        criteria,
        attempts,
        cv2.KMEANS_PP_CENTERS,
    )

    labels = labels.reshape(image.shape[:2])
    output = np.uint8((labels / max(1, n_clusters - 1)) * 255)
    return encode_png(output)


def apply_grabcut_segmentation_from_bytes(
    image_bytes: bytes,
    iterations: int = 5,
    rect: tuple[int, int, int, int] | None = None,
) -> bytes:
    image = decode_image(image_bytes)
    validate_dimensions(image)

    if not isinstance(iterations, int) or not (1 <= iterations <= 20):
        raise ValueError("iterations must be an integer between 1 and 20")

    height, width = image.shape[:2]
    if rect is None:
        padding = max(10, min(width, height) // 10)
        x = max(0, width // 2 - (width // 4))
        y = max(0, height // 2 - (height // 4))
        w = max(1, width - 2 * padding)
        h = max(1, height - 2 * padding)
        x = min(x, width - w)
        y = min(y, height - h)
    else:
        x, y, w, h = rect
        if w <= 0 or h <= 0:
            raise ValueError("rectangle width and height must be greater than zero")
        if x < 0 or y < 0 or x + w > width or y + h > height:
            raise ValueError("rectangle must stay within image bounds")

    mask = np.full((height, width), cv2.GC_BGD, dtype=np.uint8)
    mask[y : y + h, x : x + w] = cv2.GC_PR_FGD

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(
        image,
        mask,
        (x, y, w, h),
        bgd_model,
        fgd_model,
        iterations,
        cv2.GC_INIT_WITH_RECT,
    )

    output = np.where((mask == cv2.GC_BGD) | (mask == cv2.GC_PR_BGD), 0, 255).astype(np.uint8)
    return encode_png(output)

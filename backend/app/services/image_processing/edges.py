import cv2
import numpy as np

from app.services.image_processing.filters import apply_filter_from_bytes, canny_edges_from_bytes
from app.services.image_processing.io_utils import decode_image, encode_png, validate_dimensions


_SUPPORTED_CLASSICAL_METHODS = {"roberts", "prewitt", "sobel", "scharr", "laplacian"}
_SUPPORTED_ADVANCED_METHODS = {"canny", "log", "dog", "zero_crossing"}


def apply_classical_edges_from_bytes(
    image_bytes: bytes,
    method: str,
    kernel_size: int = 3,
) -> bytes:
    method_key = method.lower()
    if method_key not in _SUPPORTED_CLASSICAL_METHODS:
        raise ValueError(
            f"method must be one of: {', '.join(sorted(_SUPPORTED_CLASSICAL_METHODS))}"
        )

    if method_key in {"sobel", "laplacian"} and (kernel_size < 3 or kernel_size % 2 == 0):
        raise ValueError("kernel_size must be an odd integer greater than or equal to 3")

    return apply_filter_from_bytes(
        image_bytes=image_bytes,
        filter_id=method_key,
        kernel_size=kernel_size,
    )


def _require_odd_kernel_size(kernel_size: int) -> None:
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd integer greater than or equal to 3")


def _zero_crossing_from_bytes(image_bytes: bytes, kernel_size: int, sigma: float) -> bytes:
    image = decode_image(image_bytes)
    validate_dimensions(image)

    _require_odd_kernel_size(kernel_size)
    if sigma < 0:
        raise ValueError("sigma must be greater than or equal to 0")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (kernel_size, kernel_size), sigmaX=sigma)
    log_response = cv2.Laplacian(blurred, cv2.CV_32F, ksize=kernel_size)

    padded = np.pad(log_response, 1, mode="edge")
    center = padded[1:-1, 1:-1]
    zero_cross = np.zeros(center.shape, dtype=bool)

    neighbors = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]
    for dy, dx in neighbors:
        neighbor = padded[1 + dy : 1 + dy + center.shape[0], 1 + dx : 1 + dx + center.shape[1]]
        zero_cross |= (center * neighbor) < 0

    output = np.zeros_like(gray, dtype=np.uint8)
    output[zero_cross] = 255
    return encode_png(output)


def _dog_edges_from_bytes(image_bytes: bytes, kernel_size: int, sigma: float, sigma2: float) -> bytes:
    image = decode_image(image_bytes)
    validate_dimensions(image)

    _require_odd_kernel_size(kernel_size)
    if sigma < 0:
        raise ValueError("sigma must be greater than or equal to 0")
    if sigma2 < 0:
        raise ValueError("sigma2 must be greater than or equal to 0")
    if sigma2 <= sigma:
        raise ValueError("sigma2 must be greater than sigma for dog filter")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur1 = cv2.GaussianBlur(gray, (kernel_size, kernel_size), sigmaX=sigma)
    blur2 = cv2.GaussianBlur(gray, (kernel_size, kernel_size), sigmaX=sigma2)
    difference = np.abs(blur2.astype(np.float32) - blur1.astype(np.float32))
    if not np.any(difference):
        dog = np.zeros_like(gray)
    else:
        dog = cv2.normalize(difference, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return encode_png(dog)


def apply_advanced_edges_from_bytes(
    image_bytes: bytes,
    method: str,
    kernel_size: int = 3,
    sigma: float = 1.0,
    sigma2: float = 2.0,
    threshold1: float = 50.0,
    threshold2: float = 150.0,
) -> bytes:
    method_key = method.lower()
    if method_key not in _SUPPORTED_ADVANCED_METHODS:
        raise ValueError(
            f"method must be one of: {', '.join(sorted(_SUPPORTED_ADVANCED_METHODS))}"
        )

    if method_key == "canny":
        if threshold1 >= threshold2:
            raise ValueError("threshold1 must be lower than threshold2")
        return canny_edges_from_bytes(
            image_bytes=image_bytes,
            threshold1=threshold1,
            threshold2=threshold2,
        )

    if method_key == "log":
        return apply_filter_from_bytes(
            image_bytes=image_bytes,
            filter_id="log",
            kernel_size=kernel_size,
            sigma=sigma,
        )

    if method_key == "dog":
        return _dog_edges_from_bytes(
            image_bytes=image_bytes,
            kernel_size=kernel_size,
            sigma=sigma,
            sigma2=sigma2,
        )

    return _zero_crossing_from_bytes(
        image_bytes=image_bytes,
        kernel_size=kernel_size,
        sigma=sigma,
    )

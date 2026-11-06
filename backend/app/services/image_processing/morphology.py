import cv2
import numpy as np

from app.services.image_processing.io_utils import decode_image, encode_png, validate_dimensions


_SUPPORTED_OPERATIONS = {
    "erosion",
    "dilation",
    "opening",
    "closing",
    "morphological_gradient",
    "top_hat",
    "black_hat",
}
_SUPPORTED_KERNEL_SHAPES = {"rect", "ellipse", "cross"}


def _validate_kernel_size(kernel_size: int) -> None:
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd integer greater than or equal to 3")


def _kernel_shape_value(kernel_shape: str) -> int:
    normalized = kernel_shape.lower()
    if normalized not in _SUPPORTED_KERNEL_SHAPES:
        raise ValueError(
            f"kernel_shape must be one of: {', '.join(sorted(_SUPPORTED_KERNEL_SHAPES))}"
        )
    mapping = {
        "rect": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS,
    }
    return mapping[normalized]


def apply_morphology_from_bytes(
    image_bytes: bytes,
    operation: str,
    kernel_size: int = 3,
    kernel_shape: str = "rect",
    iterations: int = 1,
) -> bytes:
    image = decode_image(image_bytes)
    validate_dimensions(image)

    operation_key = operation.lower()
    if operation_key not in _SUPPORTED_OPERATIONS:
        raise ValueError(f"operation must be one of: {', '.join(sorted(_SUPPORTED_OPERATIONS))}")

    _validate_kernel_size(kernel_size)
    if iterations < 1:
        raise ValueError("iterations must be greater than or equal to 1")

    shape = _kernel_shape_value(kernel_shape)
    kernel = cv2.getStructuringElement(shape, (kernel_size, kernel_size))

    if operation_key == "erosion":
        output = cv2.erode(image, kernel, iterations=iterations)
    elif operation_key == "dilation":
        output = cv2.dilate(image, kernel, iterations=iterations)
    elif operation_key == "opening":
        output = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel, iterations=iterations)
    elif operation_key == "closing":
        output = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    elif operation_key == "morphological_gradient":
        output = cv2.morphologyEx(image, cv2.MORPH_GRADIENT, kernel, iterations=iterations)
    elif operation_key == "top_hat":
        output = cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel, iterations=iterations)
    else:  # black_hat
        output = cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel, iterations=iterations)

    return encode_png(output)

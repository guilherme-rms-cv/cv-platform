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

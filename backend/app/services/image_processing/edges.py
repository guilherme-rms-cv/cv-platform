from app.services.image_processing.filters import apply_filter_from_bytes


_SUPPORTED_CLASSICAL_METHODS = {"roberts", "prewitt", "sobel", "scharr", "laplacian"}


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

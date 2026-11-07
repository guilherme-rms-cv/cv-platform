import cv2

from app.services.image_processing.io_utils import decode_image, validate_dimensions


_SUPPORTED_MODES = {"contours", "external", "internal", "hierarchical"}


def _retrieval_mode(mode: str) -> int:
    if mode == "contours":
        return cv2.RETR_LIST
    if mode == "external":
        return cv2.RETR_EXTERNAL
    if mode == "internal":
        return cv2.RETR_CCOMP
    return cv2.RETR_TREE


def _contour_payload(contour, index: int) -> dict:
    points = contour.reshape(-1, 2).tolist()
    return {
        "index": index,
        "point_count": len(points),
        "points": points,
    }


def detect_contours_from_bytes(image_bytes: bytes, mode: str) -> dict:
    mode_key = mode.lower()
    if mode_key not in _SUPPORTED_MODES:
        raise ValueError(f"mode must be one of: {', '.join(sorted(_SUPPORTED_MODES))}")

    image = decode_image(image_bytes)
    validate_dimensions(image)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(binary, _retrieval_mode(mode_key), cv2.CHAIN_APPROX_SIMPLE)

    hierarchy_items = []
    if hierarchy is not None:
        hierarchy_items = hierarchy[0].tolist()

    selected_indices = list(range(len(contours)))
    if mode_key == "internal" and hierarchy is not None:
        selected_indices = [idx for idx, item in enumerate(hierarchy_items) if item[3] != -1]

    payload = {
        "mode": mode_key,
        "contour_count": len(selected_indices),
        "contours": [_contour_payload(contours[idx], index=idx) for idx in selected_indices],
    }

    if mode_key in {"internal", "hierarchical"} and hierarchy_items:
        payload["hierarchy"] = hierarchy_items

    return payload


def approximate_contours_from_bytes(
    image_bytes: bytes,
    mode: str,
    epsilon_ratio: float,
) -> dict:
    mode_key = mode.lower()
    if mode_key not in _SUPPORTED_MODES:
        raise ValueError(f"mode must be one of: {', '.join(sorted(_SUPPORTED_MODES))}")
    if epsilon_ratio <= 0:
        raise ValueError("epsilon_ratio must be greater than 0")

    image = decode_image(image_bytes)
    validate_dimensions(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(binary, _retrieval_mode(mode_key), cv2.CHAIN_APPROX_SIMPLE)

    hierarchy_items = []
    if hierarchy is not None:
        hierarchy_items = hierarchy[0].tolist()

    selected_indices = list(range(len(contours)))
    if mode_key == "internal" and hierarchy is not None:
        selected_indices = [idx for idx, item in enumerate(hierarchy_items) if item[3] != -1]

    approximations = []
    for idx in selected_indices:
        contour = contours[idx]
        perimeter = cv2.arcLength(contour, closed=True)
        epsilon = epsilon_ratio * perimeter
        approx = cv2.approxPolyDP(contour, epsilon=epsilon, closed=True)

        approximations.append(
            {
                "index": idx,
                "original_point_count": int(contour.shape[0]),
                "approximated_point_count": int(approx.shape[0]),
                "epsilon_ratio": epsilon_ratio,
                "epsilon": float(epsilon),
                "points": approx.reshape(-1, 2).tolist(),
            }
        )

    payload = {
        "mode": mode_key,
        "contour_count": len(approximations),
        "approximations": approximations,
    }
    if mode_key in {"internal", "hierarchical"} and hierarchy_items:
        payload["hierarchy"] = hierarchy_items
    return payload

import cv2

from app.services.image_processing.io_utils import decode_image, encode_png, validate_dimensions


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


def _extract_contours(image_bytes: bytes, mode: str):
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
    return mode_key, contours, hierarchy_items, selected_indices


def detect_contours_from_bytes(image_bytes: bytes, mode: str) -> dict:
    mode_key, contours, hierarchy_items, selected_indices = _extract_contours(
        image_bytes=image_bytes,
        mode=mode,
    )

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
    if epsilon_ratio <= 0:
        raise ValueError("epsilon_ratio must be greater than 0")

    mode_key, contours, hierarchy_items, selected_indices = _extract_contours(
        image_bytes=image_bytes,
        mode=mode,
    )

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


def draw_detected_contours_from_bytes(image_bytes: bytes, mode: str) -> bytes:
    mode_key, contours, _, selected_indices = _extract_contours(image_bytes, mode)
    del mode_key
    image = decode_image(image_bytes)
    selected = [contours[idx] for idx in selected_indices]
    cv2.drawContours(image, selected, -1, (0, 255, 0), 1)
    return encode_png(image)


def draw_approximated_contours_from_bytes(
    image_bytes: bytes,
    mode: str,
    epsilon_ratio: float,
) -> bytes:
    if epsilon_ratio <= 0:
        raise ValueError("epsilon_ratio must be greater than 0")
    mode_key, contours, _, selected_indices = _extract_contours(image_bytes, mode)
    del mode_key
    image = decode_image(image_bytes)
    approximations = []
    for idx in selected_indices:
        contour = contours[idx]
        epsilon = epsilon_ratio * cv2.arcLength(contour, closed=True)
        approximations.append(cv2.approxPolyDP(contour, epsilon=epsilon, closed=True))
    cv2.drawContours(image, approximations, -1, (0, 255, 0), 1)
    return encode_png(image)


def draw_contour_metrics_from_bytes(image_bytes: bytes, mode: str) -> bytes:
    mode_key, contours, _, selected_indices = _extract_contours(image_bytes, mode)
    del mode_key
    image = decode_image(image_bytes)
    selected = [contours[idx] for idx in selected_indices]
    cv2.drawContours(image, selected, -1, (0, 255, 0), 1)

    for contour in selected:
        x, y, width, height = cv2.boundingRect(contour)
        cv2.rectangle(image, (x, y), (x + width, y + height), (255, 0, 0), 1)
        moments = cv2.moments(contour)
        if moments["m00"] != 0:
            center_x = int(moments["m10"] / moments["m00"])
            center_y = int(moments["m01"] / moments["m00"])
            cv2.circle(image, (center_x, center_y), 1, (0, 0, 255), -1)

    return encode_png(image)


def contour_metrics_from_bytes(image_bytes: bytes, mode: str) -> dict:
    mode_key, contours, hierarchy_items, selected_indices = _extract_contours(
        image_bytes=image_bytes,
        mode=mode,
    )

    metrics = []
    for idx in selected_indices:
        contour = contours[idx]
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, closed=True))
        moments = cv2.moments(contour)
        centroid_x = float(moments["m10"] / moments["m00"]) if moments["m00"] != 0 else None
        centroid_y = float(moments["m01"] / moments["m00"]) if moments["m00"] != 0 else None

        x, y, w, h = cv2.boundingRect(contour)
        bbox_area = float(w * h)
        extent = float(area / bbox_area) if bbox_area > 0 else 0.0
        aspect_ratio = float(w / h) if h > 0 else 0.0

        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect)
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area / hull_area) if hull_area > 0 else 0.0
        circularity = float((4.0 * 3.141592653589793 * area) / (perimeter * perimeter)) if perimeter > 0 else 0.0

        metrics.append(
            {
                "index": idx,
                "point_count": int(contour.shape[0]),
                "area": area,
                "perimeter": perimeter,
                "centroid": {"x": centroid_x, "y": centroid_y},
                "bounding_box": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
                "rotated_bounding_box": {
                    "center": {"x": float(rect[0][0]), "y": float(rect[0][1])},
                    "size": {"width": float(rect[1][0]), "height": float(rect[1][1])},
                    "angle": float(rect[2]),
                    "points": box.astype(float).tolist(),
                },
                "convex_hull": {
                    "point_count": int(hull.shape[0]),
                    "points": hull.reshape(-1, 2).astype(float).tolist(),
                    "area": hull_area,
                },
                "solidity": solidity,
                "extent": extent,
                "aspect_ratio": aspect_ratio,
                "circularity": circularity,
            }
        )

    payload = {
        "mode": mode_key,
        "contour_count": len(metrics),
        "metrics": metrics,
    }
    if mode_key in {"internal", "hierarchical"} and hierarchy_items:
        payload["hierarchy"] = hierarchy_items
    return payload

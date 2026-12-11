import cv2
import numpy as np

from app.services.image_processing.io_utils import decode_image, encode_png, validate_dimensions


def _bins_range(bins: int, maximum: int = 256) -> tuple[list[float], tuple[int, int]]:
    return np.linspace(0, maximum, bins + 1, dtype=float).tolist(), (0, maximum)


def _grayscale(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _channel_matrix(image: np.ndarray, channel_id: str) -> np.ndarray:
    normalized = channel_id.lower()
    if normalized == "r":
        return image[:, :, 2]
    if normalized == "g":
        return image[:, :, 1]
    if normalized == "b":
        return image[:, :, 0]

    if normalized in {"h", "s", "v"}:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        index = {"h": 0, "s": 1, "v": 2}[normalized]
        return hsv[:, :, index]

    if normalized in {"l", "a", "b_lab", "lab_l", "lab_a", "lab_b"}:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        index = {
            "l": 0,
            "lab_l": 0,
            "a": 1,
            "lab_a": 1,
            "b_lab": 2,
            "lab_b": 2,
        }[normalized]
        return lab[:, :, index]

    if normalized in {"y", "cb", "cr"}:
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        if normalized == "y":
            return ycrcb[:, :, 0]
        if normalized == "cb":
            return ycrcb[:, :, 2]
        return ycrcb[:, :, 1]

    raise ValueError("channel_id must be one of: r, g, b, h, s, v, l, a, b_lab, y, cb, cr")


def _histogram_for_matrix(
    matrix: np.ndarray, bins: int, maximum: int = 256
) -> tuple[list[float], list[float]]:
    bins_edges, value_range = _bins_range(bins, maximum)
    counts, _ = np.histogram(matrix, bins=bins, range=value_range)
    return bins_edges, counts.astype(float).tolist()


def _decoded_image(image_bytes: bytes) -> np.ndarray:
    image = decode_image(image_bytes)
    validate_dimensions(image)
    return image


def histogram_intensity_from_bytes(image_bytes: bytes, bins: int) -> dict:
    image = _decoded_image(image_bytes)
    gray = _grayscale(image)
    bins_edges, counts = _histogram_for_matrix(gray, bins=bins)
    return {"type": "intensity", "bins": bins_edges, "counts": counts}


def histogram_rgb_from_bytes(image_bytes: bytes, bins: int) -> dict:
    image = _decoded_image(image_bytes)
    bins_edges, r_counts = _histogram_for_matrix(image[:, :, 2], bins=bins)
    _, g_counts = _histogram_for_matrix(image[:, :, 1], bins=bins)
    _, b_counts = _histogram_for_matrix(image[:, :, 0], bins=bins)
    return {
        "type": "rgb",
        "bins": bins_edges,
        "channels": {"r": r_counts, "g": g_counts, "b": b_counts},
    }


def histogram_channel_from_bytes(image_bytes: bytes, channel_id: str, bins: int) -> dict:
    image = _decoded_image(image_bytes)
    matrix = _channel_matrix(image, channel_id=channel_id)
    maximum = 180 if channel_id.lower() == "h" else 256
    bins_edges, counts = _histogram_for_matrix(matrix, bins=bins, maximum=maximum)
    return {
        "type": "channel",
        "channel_id": channel_id.lower(),
        "bins": bins_edges,
        "counts": counts,
    }


def histogram_normalized_from_bytes(image_bytes: bytes, bins: int) -> dict:
    payload = histogram_intensity_from_bytes(image_bytes, bins=bins)
    counts = np.array(payload["counts"], dtype=np.float64)
    total = counts.sum()
    normalized = counts / total if total > 0 else counts
    return {
        "type": "normalized",
        "bins": payload["bins"],
        "counts": normalized.tolist(),
    }


def histogram_cumulative_from_bytes(image_bytes: bytes, bins: int) -> dict:
    payload = histogram_intensity_from_bytes(image_bytes, bins=bins)
    counts = np.array(payload["counts"], dtype=np.float64)
    cumulative = np.cumsum(counts)
    return {
        "type": "cumulative",
        "bins": payload["bins"],
        "counts": cumulative.tolist(),
    }


def histogram_hsv_from_bytes(image_bytes: bytes, bins: int) -> dict:
    image = _decoded_image(image_bytes)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_edges, h_counts = _histogram_for_matrix(hsv[:, :, 0], bins=bins, maximum=180)
    sv_edges, s_counts = _histogram_for_matrix(hsv[:, :, 1], bins=bins)
    _, v_counts = _histogram_for_matrix(hsv[:, :, 2], bins=bins)
    return {
        "type": "hsv",
        "bins": sv_edges,
        "bins_by_channel": {"h": h_edges, "s": sv_edges, "v": sv_edges},
        "channels": {"h": h_counts, "s": s_counts, "v": v_counts},
    }


def histogram_2d_from_bytes(image_bytes: bytes, h_bins: int, s_bins: int) -> dict:
    image = _decoded_image(image_bytes)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [h_bins, s_bins], [0, 180, 0, 256])
    return {
        "type": "2d",
        "h_bins": h_bins,
        "s_bins": s_bins,
        "counts": hist.astype(float).tolist(),
    }


_SUPPORTED_TRANSFORMS = {
    "equalization",
    "clahe",
    "histogram_stretching",
    "contrast_stretching",
    "gamma",
    "log",
    "power_law",
}


def apply_histogram_transform_from_bytes(
    image_bytes: bytes,
    transform_id: str,
    gamma: float = 1.0,
    power: float = 1.0,
    gain: float = 1.0,
    clip_limit: float = 2.0,
    tile_grid_size: int = 8,
    lower_percentile: float = 2.0,
    upper_percentile: float = 98.0,
) -> bytes:
    image = _decoded_image(image_bytes)
    gray = _grayscale(image)
    transform_key = transform_id.lower()

    if transform_key not in _SUPPORTED_TRANSFORMS:
        raise ValueError(
            f"transform_id must be one of: {', '.join(sorted(_SUPPORTED_TRANSFORMS))}"
        )

    if gamma <= 0:
        raise ValueError("gamma must be greater than 0")
    if power <= 0:
        raise ValueError("power must be greater than 0")
    if gain <= 0:
        raise ValueError("gain must be greater than 0")
    if clip_limit <= 0:
        raise ValueError("clip_limit must be greater than 0")
    if tile_grid_size < 2:
        raise ValueError("tile_grid_size must be greater than or equal to 2")
    if not (0 <= lower_percentile < upper_percentile <= 100):
        raise ValueError("lower_percentile must be less than upper_percentile and both in [0, 100]")

    if transform_key == "equalization":
        output = cv2.equalizeHist(gray)
    elif transform_key == "clahe":
        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(tile_grid_size, tile_grid_size),
        )
        output = clahe.apply(gray)
    elif transform_key == "histogram_stretching":
        low = float(np.percentile(gray, lower_percentile))
        high = float(np.percentile(gray, upper_percentile))
        if high <= low:
            output = gray.copy()
        else:
            scaled = (gray.astype(np.float32) - low) * (255.0 / (high - low))
            output = np.clip(scaled, 0, 255).astype(np.uint8)
    elif transform_key == "contrast_stretching":
        output = cv2.normalize(gray, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    elif transform_key == "gamma":
        normalized = gray.astype(np.float32) / 255.0
        output = np.clip((normalized**gamma) * 255.0, 0, 255).astype(np.uint8)
    elif transform_key == "log":
        log_scaled = gain * np.log1p(gray.astype(np.float32))
        max_log = np.log1p(255.0)
        output = np.clip((log_scaled / max_log) * 255.0, 0, 255).astype(np.uint8)
    else:  # power_law
        normalized = gray.astype(np.float32) / 255.0
        output = np.clip((normalized**power) * 255.0, 0, 255).astype(np.uint8)

    return encode_png(output)

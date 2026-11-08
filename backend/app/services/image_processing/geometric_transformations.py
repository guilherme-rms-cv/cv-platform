import cv2
import numpy as np

from app.services.image_processing.io_utils import decode_image, encode_png, validate_dimensions


_SUPPORTED_TRANSFORMS = {
    "translate",
    "rotate",
    "scale",
    "reflect",
    "shear",
    "affine",
    "perspective",
}

_SUPPORTED_INTERPOLATIONS = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}

_SUPPORTED_REFLECT_AXES = {"x", "y", "both"}


def _resolve_interpolation(interpolation: str) -> int:
    key = interpolation.lower()
    if key not in _SUPPORTED_INTERPOLATIONS:
        raise ValueError(
            "interpolation must be one of: bilinear, bicubic, lanczos, nearest"
        )
    return _SUPPORTED_INTERPOLATIONS[key]


def apply_geometric_transform_from_bytes(
    image_bytes: bytes,
    transform_id: str,
    interpolation: str = "bilinear",
    tx: float = 0.0,
    ty: float = 0.0,
    angle: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    reflect_axis: str = "x",
    shear_x: float = 0.0,
    shear_y: float = 0.0,
    affine_a00: float = 1.0,
    affine_a01: float = 0.0,
    affine_a02: float = 0.0,
    affine_a10: float = 0.0,
    affine_a11: float = 1.0,
    affine_a12: float = 0.0,
    perspective_p00: float = 1.0,
    perspective_p01: float = 0.0,
    perspective_p02: float = 0.0,
    perspective_p10: float = 0.0,
    perspective_p11: float = 1.0,
    perspective_p12: float = 0.0,
    perspective_p20: float = 0.0,
    perspective_p21: float = 0.0,
    perspective_p22: float = 1.0,
) -> bytes:
    image = decode_image(image_bytes)
    validate_dimensions(image)

    transform_key = transform_id.lower()
    if transform_key not in _SUPPORTED_TRANSFORMS:
        raise ValueError(
            "transform_id must be one of: affine, perspective, reflect, rotate, scale, shear, translate"
        )

    interpolation_flag = _resolve_interpolation(interpolation)
    height, width = image.shape[:2]

    if transform_key == "translate":
        matrix = np.array(
            [[1.0, 0.0, tx], [0.0, 1.0, ty]],
            dtype=np.float32,
        )
        output = cv2.warpAffine(image, matrix, (width, height), flags=interpolation_flag)
    elif transform_key == "rotate":
        center = (width / 2.0, height / 2.0)
        matrix = cv2.getRotationMatrix2D(center=center, angle=angle, scale=1.0)
        output = cv2.warpAffine(image, matrix, (width, height), flags=interpolation_flag)
    elif transform_key == "scale":
        if scale_x <= 0 or scale_y <= 0:
            raise ValueError("scale_x and scale_y must be greater than 0")
        if scale_x > 5 or scale_y > 5:
            raise ValueError("scale_x and scale_y must be less than or equal to 5")
        matrix = np.array(
            [
                [scale_x, 0.0, (1.0 - scale_x) * width / 2.0],
                [0.0, scale_y, (1.0 - scale_y) * height / 2.0],
            ],
            dtype=np.float32,
        )
        output = cv2.warpAffine(image, matrix, (width, height), flags=interpolation_flag)
    elif transform_key == "reflect":
        axis_key = reflect_axis.lower()
        if axis_key not in _SUPPORTED_REFLECT_AXES:
            raise ValueError("reflect_axis must be one of: both, x, y")
        flip_code = {"x": 0, "y": 1, "both": -1}[axis_key]
        output = cv2.flip(image, flip_code)
    elif transform_key == "shear":
        if abs(shear_x) > 2.0 or abs(shear_y) > 2.0:
            raise ValueError("shear_x and shear_y must be between -2.0 and 2.0")
        matrix = np.array(
            [[1.0, shear_x, 0.0], [shear_y, 1.0, 0.0]],
            dtype=np.float32,
        )
        output = cv2.warpAffine(image, matrix, (width, height), flags=interpolation_flag)
    elif transform_key == "affine":
        matrix = np.array(
            [
                [affine_a00, affine_a01, affine_a02],
                [affine_a10, affine_a11, affine_a12],
            ],
            dtype=np.float32,
        )
        determinant = (affine_a00 * affine_a11) - (affine_a01 * affine_a10)
        if abs(determinant) < 1e-6:
            raise ValueError("affine matrix is degenerate (determinant must be non-zero)")
        output = cv2.warpAffine(image, matrix, (width, height), flags=interpolation_flag)
    else:
        matrix = np.array(
            [
                [perspective_p00, perspective_p01, perspective_p02],
                [perspective_p10, perspective_p11, perspective_p12],
                [perspective_p20, perspective_p21, perspective_p22],
            ],
            dtype=np.float32,
        )
        determinant = float(np.linalg.det(matrix))
        if abs(determinant) < 1e-6:
            raise ValueError("perspective matrix is degenerate (determinant must be non-zero)")
        output = cv2.warpPerspective(image, matrix, (width, height), flags=interpolation_flag)

    return encode_png(output)

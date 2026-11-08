from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

from app.services.image_processing.constraints import ALLOWED_CONTENT_TYPES
from app.services.image_processing.errors import (
    EmptyFileError,
    InvalidImageError,
    InvalidImageSizeError,
    UnsupportedContentTypeError,
)
from app.services.image_processing.filters import (
    apply_filter_from_bytes,
    canny_edges_from_bytes,
    gaussian_blur_from_bytes,
    grayscale_from_bytes,
    sobel_edges_from_bytes,
)
from app.services.image_processing.edges import (
    apply_advanced_edges_from_bytes,
    apply_classical_edges_from_bytes,
)
from app.services.image_processing.channels import (
    convert_color_space_from_bytes,
    extract_channel_from_bytes,
)
from app.services.image_processing.fundamentals import (
    image_metadata_from_bytes,
    kernel_window_from_bytes,
)
from app.services.image_processing.thresholding import (
    apply_threshold_from_bytes,
    is_binary_output_method,
)
from app.services.image_processing.histogram import (
    apply_histogram_transform_from_bytes,
    histogram_2d_from_bytes,
    histogram_channel_from_bytes,
    histogram_cumulative_from_bytes,
    histogram_hsv_from_bytes,
    histogram_intensity_from_bytes,
    histogram_normalized_from_bytes,
    histogram_rgb_from_bytes,
)
from app.services.image_processing.morphology import apply_morphology_from_bytes
from app.services.image_processing.geometric_transformations import (
    apply_geometric_transform_from_bytes,
)
from app.services.image_processing.contours import (
    approximate_contours_from_bytes,
    contour_metrics_from_bytes,
    detect_contours_from_bytes,
)
from app.services.image_processing.segmentation import (
    apply_grabcut_segmentation_from_bytes,
    apply_kmeans_segmentation_from_bytes,
    apply_level_set_segmentation_from_bytes,
    apply_snakes_segmentation_from_bytes,
    apply_threshold_segmentation_from_bytes,
    apply_watershed_segmentation_from_bytes,
)

router = APIRouter(
    tags=["Image Processing"],
)

def _validate_content_type(file: UploadFile) -> None:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise UnsupportedContentTypeError()


async def _read_upload_image_bytes(file: UploadFile) -> bytes:
    _validate_content_type(file)
    image_bytes = await file.read()
    if not image_bytes:
        raise EmptyFileError()
    return image_bytes


def _as_bad_request(exc: Exception) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


@router.post("/image-processing/grayscale")
async def grayscale(file: UploadFile = File(...)):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = grayscale_from_bytes(image_bytes)
    except (UnsupportedContentTypeError, EmptyFileError, InvalidImageError, InvalidImageSizeError) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/blur/gaussian")
async def gaussian_blur(
    file: UploadFile = File(...),
    kernel_size: int = Query(..., gt=1),
    sigma: float = Query(..., ge=0.0),
):
    if kernel_size % 2 == 0:
        raise HTTPException(
            status_code=400,
            detail="kernel_size must be an odd integer greater than 1",
        )

    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = gaussian_blur_from_bytes(image_bytes, kernel_size=kernel_size, sigma=sigma)
    except (UnsupportedContentTypeError, EmptyFileError, InvalidImageError, InvalidImageSizeError) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/edges/sobel")
async def sobel_edges(
    file: UploadFile = File(...),
    kernel_size: int = Query(3, ge=1),
):
    if kernel_size % 2 == 0:
        raise HTTPException(
            status_code=400,
            detail="kernel_size must be an odd integer",
        )

    if kernel_size not in {1, 3, 5, 7}:
        raise HTTPException(
            status_code=400,
            detail="kernel_size must be one of: 1, 3, 5, 7",
        )

    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = sobel_edges_from_bytes(image_bytes, kernel_size=kernel_size)
    except (UnsupportedContentTypeError, EmptyFileError, InvalidImageError, InvalidImageSizeError) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/edges/canny")
async def canny_edges(
    file: UploadFile = File(...),
    threshold1: float = Query(..., ge=0.0, le=255.0),
    threshold2: float = Query(..., ge=0.0, le=255.0),
):
    if threshold1 >= threshold2:
        raise HTTPException(
            status_code=400,
            detail="threshold1 must be lower than threshold2",
        )

    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = canny_edges_from_bytes(
            image_bytes,
            threshold1=threshold1,
            threshold2=threshold2,
        )
    except (UnsupportedContentTypeError, EmptyFileError, InvalidImageError, InvalidImageSizeError) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/edges/classical")
async def edges_classical(
    file: UploadFile = File(...),
    method: str = Query(...),
    kernel_size: int = Query(3, ge=1),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = apply_classical_edges_from_bytes(
            image_bytes=image_bytes,
            method=method,
            kernel_size=kernel_size,
        )
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/edges/advanced")
async def edges_advanced(
    file: UploadFile = File(...),
    method: str = Query(...),
    kernel_size: int = Query(3, ge=1),
    sigma: float = Query(1.0, ge=0.0),
    sigma2: float = Query(2.0, ge=0.0),
    threshold1: float = Query(50.0, ge=0.0, le=255.0),
    threshold2: float = Query(150.0, ge=0.0, le=255.0),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = apply_advanced_edges_from_bytes(
            image_bytes=image_bytes,
            method=method,
            kernel_size=kernel_size,
            sigma=sigma,
            sigma2=sigma2,
            threshold1=threshold1,
            threshold2=threshold2,
        )
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/filters/apply")
async def filters_apply(
    file: UploadFile = File(...),
    filter_id: str = Query(...),
    kernel_size: int = Query(3, ge=1),
    sigma: float = Query(1.2, ge=0.0),
    sigma2: float = Query(2.4, ge=0.0),
    amount: float = Query(1.0, ge=0.0),
    d: int = Query(5, ge=0),
    sigma_color: float = Query(75.0, ge=0.0),
    sigma_space: float = Query(75.0, ge=0.0),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = apply_filter_from_bytes(
            image_bytes=image_bytes,
            filter_id=filter_id,
            kernel_size=kernel_size,
            sigma=sigma,
            sigma2=sigma2,
            amount=amount,
            d=d,
            sigma_color=sigma_color,
            sigma_space=sigma_space,
        )
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/channels/convert")
async def channels_convert(
    file: UploadFile = File(...),
    target: str = Query(...),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = convert_color_space_from_bytes(image_bytes=image_bytes, target=target)
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/channels/extract")
async def channels_extract(
    file: UploadFile = File(...),
    channel_id: str = Query(...),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = extract_channel_from_bytes(image_bytes=image_bytes, channel_id=channel_id)
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/fundamentals/metadata")
async def fundamentals_metadata(file: UploadFile = File(...)):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        metadata = image_metadata_from_bytes(image_bytes)
    except (UnsupportedContentTypeError, EmptyFileError, InvalidImageError, InvalidImageSizeError) as exc:
        raise _as_bad_request(exc) from exc

    return metadata


@router.post("/image-processing/fundamentals/kernel-window")
async def fundamentals_kernel_window(
    file: UploadFile = File(...),
    kernel_size: int = Query(3, ge=3),
    x: int = Query(0, ge=0),
    y: int = Query(0, ge=0),
    mode: str = Query("kernel"),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        payload = kernel_window_from_bytes(
            image_bytes=image_bytes,
            kernel_size=kernel_size,
            x=x,
            y=y,
            mode=mode,
        )
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return payload


@router.post("/image-processing/thresholding/apply")
async def thresholding_apply(
    file: UploadFile = File(...),
    method: str = Query(...),
    threshold: float = Query(127.0, ge=0.0, le=255.0),
    max_value: float = Query(255.0, ge=0.0, le=255.0),
    block_size: int = Query(11, ge=3),
    c: float = Query(2.0),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = apply_threshold_from_bytes(
            image_bytes=image_bytes,
            method=method,
            threshold=threshold,
            max_value=max_value,
            block_size=block_size,
            c=c,
        )
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    headers = {"X-Binary-Output": "true" if is_binary_output_method(method) else "false"}
    return Response(content=output, media_type="image/png", headers=headers)


@router.post("/image-processing/histogram/intensity")
async def histogram_intensity(
    file: UploadFile = File(...),
    bins: int = Query(256, ge=2, le=512),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        payload = histogram_intensity_from_bytes(image_bytes=image_bytes, bins=bins)
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc
    return payload


@router.post("/image-processing/histogram/rgb")
async def histogram_rgb(
    file: UploadFile = File(...),
    bins: int = Query(256, ge=2, le=512),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        payload = histogram_rgb_from_bytes(image_bytes=image_bytes, bins=bins)
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc
    return payload


@router.post("/image-processing/histogram/channel")
async def histogram_channel(
    file: UploadFile = File(...),
    channel_id: str = Query(...),
    bins: int = Query(256, ge=2, le=512),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        payload = histogram_channel_from_bytes(image_bytes=image_bytes, channel_id=channel_id, bins=bins)
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc
    return payload


@router.post("/image-processing/histogram/normalized")
async def histogram_normalized(
    file: UploadFile = File(...),
    bins: int = Query(256, ge=2, le=512),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        payload = histogram_normalized_from_bytes(image_bytes=image_bytes, bins=bins)
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc
    return payload


@router.post("/image-processing/histogram/cumulative")
async def histogram_cumulative(
    file: UploadFile = File(...),
    bins: int = Query(256, ge=2, le=512),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        payload = histogram_cumulative_from_bytes(image_bytes=image_bytes, bins=bins)
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc
    return payload


@router.post("/image-processing/histogram/hsv")
async def histogram_hsv(
    file: UploadFile = File(...),
    bins: int = Query(256, ge=2, le=512),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        payload = histogram_hsv_from_bytes(image_bytes=image_bytes, bins=bins)
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc
    return payload


@router.post("/image-processing/histogram/2d")
async def histogram_2d(
    file: UploadFile = File(...),
    h_bins: int = Query(32, ge=2, le=180),
    s_bins: int = Query(32, ge=2, le=256),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        payload = histogram_2d_from_bytes(image_bytes=image_bytes, h_bins=h_bins, s_bins=s_bins)
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc
    return payload


@router.post("/image-processing/histogram/transform")
async def histogram_transform(
    file: UploadFile = File(...),
    transform_id: str = Query(...),
    gamma: float = Query(1.0, gt=0.0),
    power: float = Query(1.0, gt=0.0),
    gain: float = Query(1.0, gt=0.0),
    clip_limit: float = Query(2.0, gt=0.0),
    tile_grid_size: int = Query(8, ge=2),
    lower_percentile: float = Query(2.0, ge=0.0, le=100.0),
    upper_percentile: float = Query(98.0, ge=0.0, le=100.0),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = apply_histogram_transform_from_bytes(
            image_bytes=image_bytes,
            transform_id=transform_id,
            gamma=gamma,
            power=power,
            gain=gain,
            clip_limit=clip_limit,
            tile_grid_size=tile_grid_size,
            lower_percentile=lower_percentile,
            upper_percentile=upper_percentile,
        )
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/morphology/apply")
async def morphology_apply(
    file: UploadFile = File(...),
    operation: str = Query(...),
    kernel_size: int = Query(3, ge=3),
    kernel_shape: str = Query("rect"),
    iterations: int = Query(1, ge=1),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = apply_morphology_from_bytes(
            image_bytes=image_bytes,
            operation=operation,
            kernel_size=kernel_size,
            kernel_shape=kernel_shape,
            iterations=iterations,
        )
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/geometric/transform")
async def geometric_transform(
    file: UploadFile = File(...),
    transform_id: str = Query(...),
    interpolation: str = Query("bilinear"),
    tx: float = Query(0.0),
    ty: float = Query(0.0),
    angle: float = Query(0.0),
    scale_x: float = Query(1.0),
    scale_y: float = Query(1.0),
    reflect_axis: str = Query("x"),
    shear_x: float = Query(0.0),
    shear_y: float = Query(0.0),
    affine_a00: float = Query(1.0),
    affine_a01: float = Query(0.0),
    affine_a02: float = Query(0.0),
    affine_a10: float = Query(0.0),
    affine_a11: float = Query(1.0),
    affine_a12: float = Query(0.0),
    perspective_p00: float = Query(1.0),
    perspective_p01: float = Query(0.0),
    perspective_p02: float = Query(0.0),
    perspective_p10: float = Query(0.0),
    perspective_p11: float = Query(1.0),
    perspective_p12: float = Query(0.0),
    perspective_p20: float = Query(0.0),
    perspective_p21: float = Query(0.0),
    perspective_p22: float = Query(1.0),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = apply_geometric_transform_from_bytes(
            image_bytes=image_bytes,
            transform_id=transform_id,
            interpolation=interpolation,
            tx=tx,
            ty=ty,
            angle=angle,
            scale_x=scale_x,
            scale_y=scale_y,
            reflect_axis=reflect_axis,
            shear_x=shear_x,
            shear_y=shear_y,
            affine_a00=affine_a00,
            affine_a01=affine_a01,
            affine_a02=affine_a02,
            affine_a10=affine_a10,
            affine_a11=affine_a11,
            affine_a12=affine_a12,
            perspective_p00=perspective_p00,
            perspective_p01=perspective_p01,
            perspective_p02=perspective_p02,
            perspective_p10=perspective_p10,
            perspective_p11=perspective_p11,
            perspective_p12=perspective_p12,
            perspective_p20=perspective_p20,
            perspective_p21=perspective_p21,
            perspective_p22=perspective_p22,
        )
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/contours/detect")
async def contours_detect(
    file: UploadFile = File(...),
    mode: str = Query("contours"),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        payload = detect_contours_from_bytes(image_bytes=image_bytes, mode=mode)
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return payload


@router.post("/image-processing/contours/approximate")
async def contours_approximate(
    file: UploadFile = File(...),
    mode: str = Query("contours"),
    epsilon_ratio: float = Query(0.02, gt=0.0),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        payload = approximate_contours_from_bytes(
            image_bytes=image_bytes,
            mode=mode,
            epsilon_ratio=epsilon_ratio,
        )
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return payload


@router.post("/image-processing/contours/metrics")
async def contours_metrics(
    file: UploadFile = File(...),
    mode: str = Query("contours"),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        payload = contour_metrics_from_bytes(image_bytes=image_bytes, mode=mode)
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return payload


@router.post("/image-processing/segmentation/threshold")
async def segmentation_threshold(
    file: UploadFile = File(...),
    method: str = Query(...),
    threshold: float = Query(127.0, ge=0.0, le=255.0),
    max_value: float = Query(255.0, ge=0.0, le=255.0),
    block_size: int = Query(11, ge=3),
    c: float = Query(2.0),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = apply_threshold_segmentation_from_bytes(
            image_bytes=image_bytes,
            method=method,
            threshold=threshold,
            max_value=max_value,
            block_size=block_size,
            c=c,
        )
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/segmentation/watershed")
async def segmentation_watershed(
    file: UploadFile = File(...),
    marker_count: int = Query(3),
    threshold: float = Query(127.0, ge=0.0, le=255.0),
    kernel_size: int = Query(5),
):
    if kernel_size % 2 == 0:
        raise HTTPException(
            status_code=400,
            detail="kernel_size must be an odd integer greater than or equal to 3",
        )

    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = apply_watershed_segmentation_from_bytes(
            image_bytes=image_bytes,
            marker_count=marker_count,
            threshold=threshold,
            kernel_size=kernel_size,
        )
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/segmentation/kmeans")
async def segmentation_kmeans(
    file: UploadFile = File(...),
    n_clusters: int = Query(3),
    max_iter: int = Query(10),
    attempts: int = Query(5),
    epsilon: float = Query(1.0),
):
    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = apply_kmeans_segmentation_from_bytes(
            image_bytes=image_bytes,
            n_clusters=n_clusters,
            max_iter=max_iter,
            attempts=attempts,
            epsilon=epsilon,
        )
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/segmentation/grabcut")
async def segmentation_grabcut(
    file: UploadFile = File(...),
    iterations: int = Query(5),
    rect_x: int | None = Query(None),
    rect_y: int | None = Query(None),
    rect_w: int | None = Query(None),
    rect_h: int | None = Query(None),
):
    rect = None
    if any(value is not None for value in (rect_x, rect_y, rect_w, rect_h)):
        if not all(value is not None for value in (rect_x, rect_y, rect_w, rect_h)):
            raise HTTPException(
                status_code=400,
                detail="rect_x, rect_y, rect_w and rect_h must be provided together",
            )
        rect = (rect_x, rect_y, rect_w, rect_h)

    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = apply_grabcut_segmentation_from_bytes(
            image_bytes=image_bytes,
            iterations=iterations,
            rect=rect,
        )
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/segmentation/snakes")
async def segmentation_snakes(
    file: UploadFile = File(...),
    iterations: int = Query(120),
    points_count: int = Query(120),
    smooth_sigma: float = Query(1.2),
    alpha: float = Query(0.1),
    beta: float = Query(0.2),
    edge_weight: float = Query(1.5),
    step: float = Query(0.25),
    init_cx: float | None = Query(None),
    init_cy: float | None = Query(None),
    init_radius: float | None = Query(None),
):
    init_circle = None
    if any(value is not None for value in (init_cx, init_cy, init_radius)):
        if not all(value is not None for value in (init_cx, init_cy, init_radius)):
            raise HTTPException(
                status_code=400,
                detail="init_cx, init_cy and init_radius must be provided together",
            )
        init_circle = (init_cx, init_cy, init_radius)

    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = apply_snakes_segmentation_from_bytes(
            image_bytes=image_bytes,
            iterations=iterations,
            points_count=points_count,
            smooth_sigma=smooth_sigma,
            alpha=alpha,
            beta=beta,
            edge_weight=edge_weight,
            step=step,
            init_circle=init_circle,
        )
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")


@router.post("/image-processing/segmentation/level-set")
async def segmentation_level_set(
    file: UploadFile = File(...),
    iterations: int = Query(180),
    smooth_sigma: float = Query(1.0),
    time_step: float = Query(0.2),
    curvature_weight: float = Query(0.25),
    lambda_in: float = Query(1.0),
    lambda_out: float = Query(1.0),
    init_cx: float | None = Query(None),
    init_cy: float | None = Query(None),
    init_radius: float | None = Query(None),
):
    init_circle = None
    if any(value is not None for value in (init_cx, init_cy, init_radius)):
        if not all(value is not None for value in (init_cx, init_cy, init_radius)):
            raise HTTPException(
                status_code=400,
                detail="init_cx, init_cy and init_radius must be provided together",
            )
        init_circle = (init_cx, init_cy, init_radius)

    try:
        image_bytes = await _read_upload_image_bytes(file)
        output = apply_level_set_segmentation_from_bytes(
            image_bytes=image_bytes,
            iterations=iterations,
            smooth_sigma=smooth_sigma,
            time_step=time_step,
            curvature_weight=curvature_weight,
            lambda_in=lambda_in,
            lambda_out=lambda_out,
            init_circle=init_circle,
        )
    except (
        UnsupportedContentTypeError,
        EmptyFileError,
        InvalidImageError,
        InvalidImageSizeError,
        ValueError,
    ) as exc:
        raise _as_bad_request(exc) from exc

    return Response(content=output, media_type="image/png")

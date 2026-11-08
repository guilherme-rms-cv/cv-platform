# Interactive Learning Platform API

Backend API for an interactive educational platform focused on:

- Image Processing
- Computer Vision
- Computer Graphics

## Technologies

- Python
- FastAPI

## Running locally

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Install backend dependencies and run API:

```bash
cd backend
source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

Run frontend (no build step required):

```bash
cd ..
python3 -m http.server 5500
```

Open:

- Frontend lab: http://127.0.0.1:5500/frontend/
- API docs: http://127.0.0.1:8000/docs

## Implemented endpoints

- GET /api/v1/health
- POST /api/v1/image-processing/filters/apply
- POST /api/v1/image-processing/channels/convert
- POST /api/v1/image-processing/channels/extract
- POST /api/v1/image-processing/fundamentals/metadata
- POST /api/v1/image-processing/fundamentals/kernel-window
- POST /api/v1/image-processing/thresholding/apply
- POST /api/v1/image-processing/edges/classical
- POST /api/v1/image-processing/edges/advanced
- POST /api/v1/image-processing/histogram/intensity
- POST /api/v1/image-processing/histogram/rgb
- POST /api/v1/image-processing/histogram/channel
- POST /api/v1/image-processing/histogram/normalized
- POST /api/v1/image-processing/histogram/cumulative
- POST /api/v1/image-processing/histogram/hsv
- POST /api/v1/image-processing/histogram/2d
- POST /api/v1/image-processing/histogram/transform
- POST /api/v1/image-processing/morphology/apply
- POST /api/v1/image-processing/geometric/transform
- POST /api/v1/image-processing/contours/detect
- POST /api/v1/image-processing/contours/approximate
- POST /api/v1/image-processing/contours/metrics
- POST /api/v1/image-processing/segmentation/threshold
- POST /api/v1/image-processing/segmentation/watershed
- POST /api/v1/image-processing/segmentation/kmeans
- POST /api/v1/image-processing/segmentation/grabcut
- POST /api/v1/image-processing/segmentation/snakes
- POST /api/v1/image-processing/segmentation/level-set

Morphology operations available in `operation` query param:

- fundamentals: `erosion`, `dilation`, `opening`, `closing`
- advanced phase 1: `morphological_gradient`, `top_hat`, `black_hat`

Global image constraints for all Image Processing endpoints:

- minimum size: 50x50 pixels
- maximum size: 200x200 pixels

Gaussian blur is available via `POST /api/v1/image-processing/filters/apply?filter_id=gaussian`:

- kernel_size: odd integer greater than or equal to 3
- sigma: float greater than or equal to 0

Grayscale is available via `POST /api/v1/image-processing/channels/convert?target=gray` (or `target=grayscale`).

Sobel is available via `POST /api/v1/image-processing/edges/classical?method=sobel`:

- kernel_size: odd integer greater than or equal to 3

Canny is available via `POST /api/v1/image-processing/edges/advanced?method=canny`:

- threshold1: float between 0 and 255
- threshold2: float between 0 and 255
- rule: threshold1 must be lower than threshold2

Segmentation (threshold family) method options:

- `simple`
- `binary`
- `binary_inverse`
- `otsu`
- `triangle`
- `adaptive_mean`
- `adaptive_gaussian`
- `local`

Watershed segmentation parameters:

- `marker_count`: integer between 2 and 10
- `threshold`: float between 0 and 255
- `kernel_size`: odd integer greater than or equal to 3

K-means segmentation parameters:

- `n_clusters`: integer between 2 and 8
- `max_iter`: integer between 1 and 100
- `attempts`: integer between 1 and 20
- `epsilon`: float between 0.1 and 10.0

GrabCut segmentation parameters:

- `iterations`: integer between 1 and 20
- optional rectangle: `rect_x`, `rect_y`, `rect_w`, `rect_h` must be provided together

Snakes (active contour) segmentation parameters:

- `iterations`: integer between 10 and 500
- `points_count`: integer between 20 and 300
- `smooth_sigma`: float between 0.0 and 10.0
- `alpha`: float between 0.0 and 2.0
- `beta`: float between 0.0 and 2.0
- `edge_weight`: float between 0.0 and 10.0
- `step`: float between 0.01 and 1.0
- optional guided initialization circle: `init_cx`, `init_cy`, `init_radius` (must be provided together)

Level set segmentation parameters:

- `iterations`: integer between 10 and 600
- `smooth_sigma`: float between 0.0 and 10.0
- `time_step`: float between 0.01 and 1.0
- `curvature_weight`: float between 0.0 and 2.0
- `lambda_in`: float between 0.0 and 5.0
- `lambda_out`: float between 0.0 and 5.0
- optional guided initialization circle: `init_cx`, `init_cy`, `init_radius` (must be provided together)

Advanced segmentation contract (snakes / level set):

- response: `image/png` binary mask (0 or 255)
- validation errors: `400` with `detail` message

Geometric transformations parameters:

- `transform_id`: `translate`, `rotate`, `scale`, `reflect`, `shear`, `affine`, `perspective`
- `interpolation`: `nearest`, `bilinear`, `bicubic`, `lanczos`
- Common transform params:
  - `translate`: `tx`, `ty`
  - `rotate`: `angle`
  - `scale`: `scale_x`, `scale_y` (greater than 0 and less than or equal to 5)
  - `reflect`: `reflect_axis` (`x`, `y`, `both`)
  - `shear`: `shear_x`, `shear_y` (between -2.0 and 2.0)
  - `affine`: `affine_a00`, `affine_a01`, `affine_a02`, `affine_a10`, `affine_a11`, `affine_a12`
  - `perspective`: `perspective_p00`, `perspective_p01`, `perspective_p02`, `perspective_p10`, `perspective_p11`, `perspective_p12`, `perspective_p20`, `perspective_p21`, `perspective_p22`

## Intial Structure

```bash
backend/
├── app/
│   ├── __init__.py
│   │
│   ├── main.py
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   └── health.py
│   │
│   └── core/
│       └── __init__.py
│
├── tests/
│   └── __init__.py
│
├── requirements.txt
├── .gitignore
└── README.md
```
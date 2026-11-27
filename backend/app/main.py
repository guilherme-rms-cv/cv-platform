import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.facade_errors import FacadeAPIError
from app.api.health import router as health_router
from app.api.image_processing import router as image_processing_router
from app.api.pdi_facade import router as pdi_facade_router
from app.schemas.pdi_facade import CodigoErro


app = FastAPI(
    title="ImageLab PDI API",
    description=(
        "API de Processamento Digital de Imagens da plataforma ImageLab, "
        "com rotas legadas e fachada de catálogo."
    ),
    version="0.1.0",
)

ORIGENS_CORS_PADRAO = [
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
]


def origens_cors() -> list[str]:
    configuradas = os.getenv("PDI_CORS_ORIGENS")
    if configuradas is None:
        return ORIGENS_CORS_PADRAO

    return list(
        dict.fromkeys(
            origem.strip()
            for origem in configuradas.split(",")
            if origem.strip()
        )
    )


app.add_middleware(
    CORSMiddleware,
    allow_origins=origens_cors(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(
    health_router,
    prefix="/api/v1",
)

app.include_router(
    image_processing_router,
    prefix="/api/v1",
)

app.include_router(
    pdi_facade_router,
    prefix="/api/v1",
)


def _is_pdi_facade_path(path: str) -> bool:
    return (
        path.startswith("/api/v1/abas")
        or path.startswith("/api/v1/techniques")
        or path.startswith("/api/v1/examples")
        or path.startswith("/api/v1/assets")
    )


@app.exception_handler(FacadeAPIError)
async def handle_facade_error(_: Request, exc: FacadeAPIError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"codigo": exc.codigo.value, "detalhes": exc.detalhes},
    )


@app.exception_handler(RequestValidationError)
async def handle_validation_error(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    if not _is_pdi_facade_path(request.url.path):
        return JSONResponse(status_code=422, content={"detail": exc.errors()})

    return JSONResponse(
        status_code=422,
        content={
            "codigo": CodigoErro.PARAMETRO_INVALIDO.value,
            "detalhes": {"erros": exc.errors()},
        },
    )


@app.exception_handler(HTTPException)
async def handle_http_exception(request: Request, exc: HTTPException) -> JSONResponse:
    if not _is_pdi_facade_path(request.url.path):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    if isinstance(exc.detail, dict) and "codigo" in exc.detail and "detalhes" in exc.detail:
        return JSONResponse(status_code=exc.status_code, content=exc.detail)

    return JSONResponse(
        status_code=exc.status_code,
        content={"codigo": f"HTTP_{exc.status_code}", "detalhes": {"detail": exc.detail}},
    )
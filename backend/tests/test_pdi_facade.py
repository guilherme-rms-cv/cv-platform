import cv2
import numpy as np
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.pdi_facade import TECNICAS
from app.main import app, origens_cors


client = TestClient(app)


def _build_test_png(width: int = 80, height: int = 80) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = [0, 120, 255]
    ok, encoded = cv2.imencode('.png', image)
    assert ok
    return encoded.tobytes()


def test_facade_catalog_endpoints_return_expected_shapes():
    abas = client.get('/api/v1/abas')
    assert abas.status_code == 200
    assert isinstance(abas.json(), list)
    assert any(item['id'] == 'filtros' for item in abas.json())

    techniques = client.get('/api/v1/techniques')
    assert techniques.status_code == 200
    payload = techniques.json()
    assert 'filtros' in payload
    assert any(item['id'] == 'filtros-aplicar' for item in payload['filtros'])


def test_facade_has_notation_and_references_for_core_pdi_tabs():
    response = client.get('/api/v1/techniques')
    assert response.status_code == 200
    catalog = response.json()

    ids = {
        "fundamentos-metadata",
        "fundamentos-kernel-window",
        "canais-converter",
        "canais-extrair",
        "filtros-aplicar",
        "bordas-classicas",
        "bordas-avancadas",
        "morfologia-aplicar",
        "histograma-intensidade",
        "histograma-rgb",
        "histograma-canal",
        "histograma-normalizado",
        "histograma-cumulativo",
        "histograma-hsv",
        "histograma-2d",
        "histograma-transformar",
        "transformacao-geometrica",
        "contornos-detectar",
        "contornos-aproximar",
        "contornos-metricas",
        "segmentacao-limiar",
        "segmentacao-watershed",
        "segmentacao-kmeans",
        "segmentacao-grabcut",
        "segmentacao-snakes",
        "segmentacao-level-set",
    }

    tecnicas = [tecnica for aba in catalog.values() for tecnica in aba if tecnica["id"] in ids]
    assert {tecnica["id"] for tecnica in tecnicas} == ids
    for tecnica in tecnicas:
        assert tecnica.get("notacao") is not None
        assert isinstance(tecnica.get("referencias"), list)
        assert len(tecnica["referencias"]) > 0


def test_edge_detectors_are_not_duplicated_in_filters_catalog():
    response = client.get('/api/v1/techniques')
    assert response.status_code == 200
    catalog = response.json()
    filtros = next(item for item in catalog["filtros"] if item["id"] == "filtros-aplicar")
    filtros_classicos = {
        "roberts",
        "prewitt",
        "sobel",
        "scharr",
        "laplacian",
        "log",
        "dog",
    }
    assert set(filtros["parametros"]["filter_id"]["opcoes"]).isdisjoint(filtros_classicos)
    assert "sigma2" not in filtros["parametros"]

    bordas = {
        opcao
        for item_id in ("bordas-classicas", "bordas-avancadas")
        for item in catalog["bordas"]
        if item["id"] == item_id
        for opcao in item["parametros"]["method"]["opcoes"]
    }
    assert filtros_classicos <= bordas


def test_geometric_matrix_coefficients_have_distinct_help_in_each_language():
    response = client.get('/api/v1/techniques')
    assert response.status_code == 200
    transformacao = next(
        item
        for item in response.json()["transformacoes"]
        if item["id"] == "transformacao-geometrica"
    )
    coeficientes = {
        nome: parametro["textos"]
        for nome, parametro in transformacao["parametros"].items()
        if nome.startswith(("affine_", "perspective_"))
    }

    assert len(coeficientes) == 15
    for idioma in ("pt", "en", "es"):
        ajudas = [textos[idioma]["ajuda"] for textos in coeficientes.values()]
        assert all(ajudas)
        assert len(set(ajudas)) == len(ajudas)
        assert "Matriz afim" not in ajudas
        assert "Matriz perspectiva" not in ajudas


def test_non_obvious_pdi_parameters_offer_detailed_localized_help():
    response = client.get('/api/v1/techniques')
    assert response.status_code == 200
    catalog = {
        tecnica["id"]: tecnica
        for tecnicas in response.json().values()
        for tecnica in tecnicas
    }
    esperados = {
        "filtros-aplicar": {"kernel_size", "sigma", "amount", "d", "sigma_color", "sigma_space"},
        "bordas-classicas": {"kernel_size"},
        "bordas-avancadas": {"kernel_size", "sigma", "sigma2", "threshold1", "threshold2"},
        "limiarizacao-aplicar": {"method", "threshold", "max_value", "block_size", "c"},
        "histograma-intensidade": {"bins"},
        "histograma-2d": {"h_bins", "s_bins"},
        "histograma-transformar": {
            "gamma",
            "power",
            "gain",
            "clip_limit",
            "tile_grid_size",
            "lower_percentile",
            "upper_percentile",
        },
        "morfologia-aplicar": {"operation", "kernel_size", "kernel_shape"},
        "transformacao-geometrica": {"interpolation"},
        "contornos-detectar": {"mode"},
        "contornos-aproximar": {"mode", "epsilon_ratio"},
        "contornos-metricas": {"mode"},
        "segmentacao-limiar": {"method", "threshold", "max_value", "block_size", "c"},
        "segmentacao-watershed": {"marker_count", "threshold", "kernel_size"},
        "segmentacao-kmeans": {"n_clusters", "attempts", "epsilon"},
        "segmentacao-grabcut": {"rect_x", "rect_y", "rect_w", "rect_h"},
        "segmentacao-snakes": {
            "smooth_sigma",
            "alpha",
            "beta",
            "edge_weight",
            "step",
            "init_cx",
            "init_cy",
            "init_radius",
        },
        "segmentacao-level-set": {
            "smooth_sigma",
            "time_step",
            "curvature_weight",
            "lambda_in",
            "lambda_out",
            "init_cx",
            "init_cy",
            "init_radius",
        },
    }

    for tecnica_id, parametros in esperados.items():
        manifesto = catalog[tecnica_id]
        for parametro in parametros:
            for idioma in ("pt", "en", "es"):
                ajuda = manifesto["parametros"][parametro]["textos"][idioma]["ajuda"]
                assert ". " in ajuda, (tecnica_id, parametro, idioma)


def test_facade_cors_allows_vite_origin():
    response = client.options(
        '/api/v1/abas',
        headers={
            'Origin': 'http://localhost:5173',
            'Access-Control-Request-Method': 'GET',
        },
    )

    assert response.status_code == 200
    assert response.headers['access-control-allow-origin'] == 'http://localhost:5173'


def test_cors_origins_can_be_configured_by_environment(monkeypatch):
    monkeypatch.setenv(
        'PDI_CORS_ORIGENS',
        'https://pdi.example.com, https://app.example.com',
    )

    assert origens_cors() == [
        'https://pdi.example.com',
        'https://app.example.com',
    ]


def test_versioned_openapi_matches_running_app():
    openapi_path = Path(__file__).parents[1] / 'openapi.json'
    versioned = json.loads(openapi_path.read_text(encoding='utf-8'))

    assert versioned == app.openapi()


def test_facade_examples_and_assets_are_served():
    examples = client.get('/api/v1/examples')
    assert examples.status_code == 200
    example = examples.json()[0]
    assert 'imagem' in example['arquivos']

    caminho = example['arquivos']['imagem']
    assert not caminho.startswith('/')
    asset = client.get(f'/api/v1/assets/{caminho}')
    assert asset.status_code == 200
    assert asset.headers['content-type'].startswith('image/png')


def test_facade_run_accepts_imagem_field_and_returns_data_url():
    payload = _build_test_png()
    response = client.post(
        '/api/v1/techniques/canais-converter/run',
        data={'parametros': '{"target":"gray"}', 'detalhar': 'false'},
        files={'imagem': ('sample.png', payload, 'image/png')},
    )

    assert response.status_code == 200
    body = response.json()
    assert body['tecnica'] == 'canais-converter'
    assert body['saidas']['Imagem'].startswith('data:image/png;base64,')
    assert 'Visualizacao' not in body['saidas']
    assert 'from google.colab import files' in body['codigo']
    assert "target = 'gray'" in body['codigo']
    compile(body['codigo'], '<canais-converter>', 'exec')


def test_facade_histogram_returns_visualization_only_for_declared_outputs():
    response = client.post(
        '/api/v1/techniques/histograma-intensidade/run',
        data={'parametros': '{"bins":32}'},
        files={'imagem': ('sample.png', _build_test_png(), 'image/png')},
    )

    assert response.status_code == 200
    saidas = response.json()['saidas']
    assert saidas['Visualizacao'].startswith('data:image/png;base64,')
    assert saidas['Medidas']['bins'] == 32


@pytest.mark.parametrize(
    ("tecnica_id", "parametros"),
    [
        ("contornos-detectar", '{"mode":"contours"}'),
        ("contornos-aproximar", '{"mode":"contours","epsilon_ratio":0.02}'),
        ("contornos-metricas", '{"mode":"external"}'),
    ],
)
def test_facade_contours_return_visualization(tecnica_id: str, parametros: str):
    response = client.post(
        f"/api/v1/techniques/{tecnica_id}/run",
        data={"parametros": parametros},
        files={"imagem": ("sample.png", _build_test_png(), "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["saidas"]["Imagem"].startswith("data:image/png;base64,")


@pytest.mark.parametrize(
    ("tecnica_id", "parametros"),
    [
        ("contornos-detectar", '{"mode":"contours"}'),
        ("contornos-aproximar", '{"mode":"contours","epsilon_ratio":0.02}'),
        ("contornos-metricas", '{"mode":"external"}'),
    ],
)
def test_facade_contours_return_visualization(tecnica_id: str, parametros: str):
    response = client.post(
        f"/api/v1/techniques/{tecnica_id}/run",
        data={"parametros": parametros},
        files={"imagem": ("sample.png", _build_test_png(), "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["saidas"]["Imagem"].startswith("data:image/png;base64,")


def test_facade_segmentation_returns_mask_output():
    response = client.post(
        '/api/v1/techniques/segmentacao-grabcut/run',
        files={'imagem': ('sample.png', _build_test_png(), 'image/png')},
    )

    assert response.status_code == 200
    saidas = response.json()['saidas']
    assert saidas['Mascara'].startswith('data:image/png;base64,')
    assert 'Imagem' not in saidas


def test_facade_run_accepts_legacy_file_field():
    payload = _build_test_png()
    response = client.post(
        '/api/v1/techniques/filtros-aplicar/run',
        data={'parametros': '{"filter_id":"gaussian"}'},
        files={'file': ('sample.png', payload, 'image/png')},
    )

    assert response.status_code == 200
    assert response.json()['saidas']['Imagem'].startswith('data:image/png;base64,')


def test_facade_run_accepts_webp_content_type():
    response = client.post(
        '/api/v1/techniques/filtros-aplicar/run',
        data={'parametros': '{"filter_id":"gaussian"}'},
        files={'imagem': ('sample.webp', _build_test_png(), 'image/webp')},
    )

    assert response.status_code == 200
    assert response.json()['saidas']['Imagem'].startswith('data:image/png;base64,')


def test_facade_run_returns_standard_error_shape():
    missing = client.post('/api/v1/techniques/nao-existe/run')
    assert missing.status_code == 404
    assert missing.json()['codigo'] == 'TECNICA_NAO_ENCONTRADA'

    invalid_params = client.post(
        '/api/v1/techniques/canais-converter/run',
        data={'parametros': '{invalid json}'},
        files={'imagem': ('sample.png', _build_test_png(), 'image/png')},
    )
    assert invalid_params.status_code == 422
    assert invalid_params.json()['codigo'] == 'PARAMETRO_INVALIDO'


@pytest.mark.parametrize('tecnica_id', sorted(TECNICAS))
def test_every_manifest_executes_with_its_defaults(tecnica_id: str):
    response = client.post(
        f'/api/v1/techniques/{tecnica_id}/run',
        files={'imagem': ('sample.png', _build_test_png(), 'image/png')},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body['tecnica'] == tecnica_id
    assert body['saidas']
    assert 'from google.colab import files' in body['codigo']
    compile(body['codigo'], f'<{tecnica_id}>', 'exec')

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, NoReturn

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import FileResponse

from app.api.facade_errors import FacadeAPIError
from app.schemas.pdi_facade import (
    Aba,
    Aviso,
    CodigoErro,
    Erro,
    EtapaInterna,
    Exemplo,
    InfoEntrada,
    ManifestoPublico,
    Notacao,
    Parametro,
    Referencia,
    RespostaExecucao,
    Saidas,
    Textos,
    TextosExemplo,
    TextosNotacao,
    TextosParametro,
    Tipo,
)
from app.services.image_processing.channels import convert_color_space_from_bytes, extract_channel_from_bytes
from app.services.image_processing.codigo_python import codigo_python
from app.services.image_processing.contours import (
    approximate_contours_from_bytes,
    contour_metrics_from_bytes,
    detect_contours_from_bytes,
    draw_approximated_contours_from_bytes,
    draw_contour_metrics_from_bytes,
    draw_detected_contours_from_bytes,
)
from app.services.image_processing.edges import apply_advanced_edges_from_bytes, apply_classical_edges_from_bytes
from app.services.image_processing.errors import (
    EmptyFileError,
    InvalidImageError,
    InvalidImageSizeError,
    UnsupportedContentTypeError,
)
from app.services.image_processing.filters import apply_filter_from_bytes
from app.services.image_processing.fundamentals import image_metadata_from_bytes, kernel_window_from_bytes
from app.services.image_processing.geometric_transformations import apply_geometric_transform_from_bytes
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
from app.services.image_processing.io_utils import decode_image
from app.services.image_processing.morphology import apply_morphology_from_bytes
from app.services.image_processing.segmentation import (
    apply_grabcut_segmentation_from_bytes,
    apply_kmeans_segmentation_from_bytes,
    apply_level_set_segmentation_from_bytes,
    apply_snakes_segmentation_from_bytes,
    apply_threshold_segmentation_from_bytes,
    apply_watershed_segmentation_from_bytes,
)
from app.services.image_processing.thresholding import apply_threshold_from_bytes

router = APIRouter(tags=["PDI Facade"])

BASE_DIR = Path(__file__).resolve().parents[2]
ASSETS_DIR = BASE_DIR / "app" / "static" / "assets"
EXAMPLES_DIR = ASSETS_DIR / "examples"
ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/heic",
    "image/heif",
}


@dataclass(slots=True)
class TecnicaDef:
    manifesto: ManifestoPublico
    executar: Callable[[bytes, dict[str, Any]], Saidas]


TRADUCOES_PT_EN_ES: dict[str, tuple[str, str]] = {
    "Fundamentos": ("Fundamentals", "Fundamentos"),
    "Medições e inspeção.": ("Measurement and inspection.", "Mediciones e inspección."),
    "Canais": ("Channels", "Canales"),
    "Conversão de espaço e extração.": ("Color-space conversion and extraction.", "Conversión de espacio y extracción."),
    "Filtros": ("Filters", "Filtros"),
    "Suavização e realce.": ("Smoothing and enhancement.", "Suavizado y realce."),
    "Suavização, realce e filtros não lineares.": (
        "Smoothing, enhancement, and nonlinear filters.",
        "Suavizado, realce y filtros no lineales.",
    ),
    "Bordas": ("Edges", "Bordes"),
    "Detecção de bordas.": ("Edge detection.", "Detección de bordes."),
    "Histograma": ("Histogram", "Histograma"),
    "Análise de distribuição.": ("Distribution analysis.", "Análisis de distribución."),
    "Morfologia": ("Morphology", "Morfología"),
    "Operações morfológicas.": ("Morphological operations.", "Operaciones morfológicas."),
    "Transformações": ("Transformations", "Transformaciones"),
    "Transformações geométricas.": ("Geometric transformations.", "Transformaciones geométricas."),
    "Contornos": ("Contours", "Contornos"),
    "Extração e métricas.": ("Extraction and measurements.", "Extracción y métricas."),
    "Segmentação": ("Segmentation", "Segmentación"),
    "Métodos de segmentação.": ("Segmentation methods.", "Métodos de segmentación."),
    "Metadados da imagem": ("Image metadata", "Metadatos de la imagen"),
    "Retorna medidas básicas da entrada.": ("Returns basic input measurements.", "Devuelve medidas básicas de la entrada."),
    "Janela do kernel": ("Kernel window", "Ventana del núcleo"),
    "Inspeciona uma janela local da imagem.": ("Inspects a local image window.", "Inspecciona una ventana local de la imagen."),
    "Conversão de espaço de cor": ("Color-space conversion", "Conversión de espacio de color"),
    "Converte a imagem para outro espaço de cor.": ("Converts the image to another color space.", "Convierte la imagen a otro espacio de color."),
    "Extração de canal": ("Channel extraction", "Extracción de canal"),
    "Extrai um canal específico.": ("Extracts one specific channel.", "Extrae un canal específico."),
    "Aplica filtros lineares e não lineares.": ("Applies linear and nonlinear filters.", "Aplica filtros lineales y no lineales."),
    "Bordas clássicas": ("Classical edges", "Bordes clásicos"),
    "Roberts, Prewitt, Sobel, Scharr e Laplaciano.": ("Roberts, Prewitt, Sobel, Scharr, and Laplacian.", "Roberts, Prewitt, Sobel, Scharr y Laplaciano."),
    "Bordas avançadas": ("Advanced edges", "Bordes avanzados"),
    "Canny, LoG, DoG e zero-crossing.": ("Canny, LoG, DoG, and zero-crossing.", "Canny, LoG, DoG y cruce por cero."),
    "Limiarização": ("Thresholding", "Umbralización"),
    "Limiarização clássica e adaptativa.": ("Classical and adaptive thresholding.", "Umbralización clásica y adaptativa."),
    "Histograma de intensidade": ("Intensity histogram", "Histograma de intensidad"),
    "Contagens no canal de cinza.": ("Counts in the grayscale channel.", "Conteos en el canal gris."),
    "Histograma por canal RGB.": ("Histogram for each RGB channel.", "Histograma por canal RGB."),
    "Histograma por canal": ("Histogram by channel", "Histograma por canal"),
    "Histograma de um canal selecionado.": ("Histogram of a selected channel.", "Histograma de un canal seleccionado."),
    "Histograma normalizado": ("Normalized histogram", "Histograma normalizado"),
    "Histograma em probabilidade.": ("Histogram expressed as probabilities.", "Histograma expresado como probabilidades."),
    "Histograma cumulativo": ("Cumulative histogram", "Histograma acumulativo"),
    "Acumulado da intensidade.": ("Cumulative intensity counts.", "Conteos acumulados de intensidad."),
    "Histograma conjunto HxS.": ("Joint H×S histogram.", "Histograma conjunto H×S."),
    "Transformação de histograma": ("Histogram transformation", "Transformación de histograma"),
    "Equalização e transformações de contraste.": ("Equalization and contrast transformations.", "Ecualización y transformaciones de contraste."),
    "Operações morfológicas clássicas.": ("Classical morphological operations.", "Operaciones morfológicas clásicas."),
    "Transformação geométrica": ("Geometric transformation", "Transformación geométrica"),
    "Translação, rotação, escala e afins.": ("Translation, rotation, scaling, and affine transforms.", "Traslación, rotación, escala y transformaciones afines."),
    "Detecção de contornos": ("Contour detection", "Detección de contornos"),
    "Extrai as bordas da máscara binária e separa contornos externos, internos e hierárquicos.": ("Extracts edges from the binary mask and separates external, internal and hierarchical contours.", "Extrae los bordes de la máscara binaria y separa contornos externos, internos y jerárquicos."),
    "Aproximação de contornos": ("Contour approximation", "Aproximación de contornos"),
    "Transforma contornos detalhados em polígonos próximos, controlando o nível de simplificação pelo epsilon.": ("Transforms detailed contours into nearby polygons, controlling the simplification level with epsilon.", "Transforma contornos detallados en polígonos cercanos, controlando el nivel de simplificación mediante epsilon."),
    "Métricas de contornos": ("Contour measurements", "Métricas de contornos"),
    "Calcula área, perímetro, caixa envolvente, centróide e outras medidas geométricas de cada contorno.": ("Calculates area, perimeter, bounding box, centroid and other geometric measurements for each contour.", "Calcula área, perímetro, caja envolvente, centroide y otras medidas geométricas de cada contorno."),
    "Segmentação por limiar": ("Threshold segmentation", "Segmentación por umbral"),
    "Segmentação por limiar global e adaptativo.": ("Global and adaptive threshold segmentation.", "Segmentación por umbral global y adaptativo."),
    "Segmentação por watershed.": ("Watershed segmentation.", "Segmentación por watershed."),
    "Segmentação por agrupamento.": ("Clustering segmentation.", "Segmentación por agrupamiento."),
    "GrabCut separa o objeto do fundo a partir de um retângulo inicial que deve cercar o objeto e incluir parte do fundo. Ajuste x, y, largura e altura para enquadrar o objeto inteiro, use Iterações de 1 a 10 e prefira fundos visualmente diferentes. Branco marca o objeto; preto, o fundo.": ("GrabCut separates the object from the background using an initial rectangle that should surround the object and include some background. Adjust x, y, width and height to frame the whole object, try 1 to 10 iterations and prefer a background visually different from the object. White marks the object; black, the background.", "GrabCut separa el objeto del fondo mediante un rectángulo inicial que debe rodear al objeto e incluir parte del fondo. Ajusta x, y, ancho y alto para encuadrar todo el objeto, prueba entre 1 y 10 iteraciones y prefiere fondos visualmente diferentes. El blanco marca el objeto; el negro, el fondo."),
    "Snakes": ("Snakes", "Contornos activos"),
    "Contorno ativo clássico.": ("Classical active contour.", "Contorno activo clásico."),
    "Segmentação por level set.": ("Level-set segmentation.", "Segmentación por conjunto de nivel."),
    "Método": ("Method", "Método"),
    "Modo": ("Mode", "Modo"),
    "Filtro": ("Filter", "Filtro"),
    "Canal": ("Channel", "Canal"),
    "Destino": ("Target", "Destino"),
    "Operação": ("Operation", "Operación"),
    "Iterações": ("Iterations", "Iteraciones"),
    "Parâmetros": ("Parameters", "Parámetros"),
    "3, 4 ou 5": ("3, 4, or 5", "3, 4 o 5"),
    "Coordenada x da janela": ("Window x coordinate", "Coordenada x de la ventana"),
    "Coordenada y da janela": ("Window y coordinate", "Coordenada y de la ventana"),
    "Espaço de cor de saída": ("Output color space", "Espacio de color de salida"),
    "Canal para extração": ("Channel to extract", "Canal a extraer"),
    "Método de filtragem": ("Filtering method", "Método de filtrado"),
    "Tamanho ímpar >= 3": ("Odd size >= 3", "Tamaño impar >= 3"),
    "Desvio padrão": ("Standard deviation", "Desviación estándar"),
    "Segundo sigma": ("Second sigma", "Segundo sigma"),
    "Ganho do unsharp": ("Unsharp gain", "Ganancia de realce"),
    "Janela do bilateral": ("Bilateral window", "Ventana bilateral"),
    "Dispersão de cor": ("Color dispersion", "Dispersión de color"),
    "Dispersão espacial": ("Spatial dispersion", "Dispersión espacial"),
    "Operador de borda": ("Edge operator", "Operador de borde"),
    "Detector avançado": ("Advanced detector", "Detector avanzado"),
    "Limiar inferior": ("Lower threshold", "Umbral inferior"),
    "Limiar superior": ("Upper threshold", "Umbral superior"),
    "Método de limiarização": ("Thresholding method", "Método de umbralización"),
    "Limiar": ("Threshold", "Umbral"),
    "Valor máximo": ("Maximum value", "Valor máximo"),
    "Janela ímpar >= 3": ("Odd window >= 3", "Ventana impar >= 3"),
    "Constante da adaptação": ("Adaptation constant", "Constante de adaptación"),
    "Quantidade de bins": ("Number of bins", "Cantidad de intervalos"),
    "Canal para análise": ("Channel to analyze", "Canal a analizar"),
    "Bins de matiz": ("Hue bins", "Intervalos de matiz"),
    "Bins de saturação": ("Saturation bins", "Intervalos de saturación"),
    "Tipo de transformação": ("Transformation type", "Tipo de transformación"),
    "Expoente": ("Exponent", "Exponente"),
    "Ganho": ("Gain", "Ganancia"),
    "CLAHE clip": ("CLAHE clip limit", "Límite de recorte CLAHE"),
    "Grade CLAHE": ("CLAHE grid", "Cuadrícula CLAHE"),
    "Percentil baixo": ("Lower percentile", "Percentil inferior"),
    "Percentil alto": ("Upper percentile", "Percentil superior"),
    "Operação morfológica": ("Morphological operation", "Operación morfológica"),
    "Forma do kernel": ("Kernel shape", "Forma del núcleo"),
    "Número de iterações": ("Number of iterations", "Número de iteraciones"),
    "Tipo de interpolação": ("Interpolation type", "Tipo de interpolación"),
    "Deslocamento x": ("X displacement", "Desplazamiento x"),
    "Deslocamento y": ("Y displacement", "Desplazamiento y"),
    "Rotação em graus": ("Rotation in degrees", "Rotación en grados"),
    "Escala em x": ("X scale", "Escala en x"),
    "Escala em y": ("Y scale", "Escala en y"),
    "Eixo de reflexão": ("Reflection axis", "Eje de reflexión"),
    "Cisalhamento x": ("X shear", "Cizallamiento x"),
    "Cisalhamento y": ("Y shear", "Cizallamiento y"),
    "Matriz afim": ("Affine matrix", "Matriz afín"),
    "Matriz perspectiva": ("Perspective matrix", "Matriz de perspectiva"),
    "Modo de recuperação": ("Retrieval mode", "Modo de recuperación"),
    "Razão da aproximação": ("Approximation ratio", "Razón de aproximación"),
    "Método de segmentação": ("Segmentation method", "Método de segmentación"),
    "Constante": ("Constant", "Constante"),
    "Quantidade de marcadores": ("Number of markers", "Cantidad de marcadores"),
    "Quantidade de clusters": ("Number of clusters", "Cantidad de grupos"),
    "Iterações máximas": ("Maximum iterations", "Iteraciones máximas"),
    "Tentativas": ("Attempts", "Intentos"),
    "Critério de parada": ("Stopping criterion", "Criterio de parada"),
    "Iterações do GrabCut": ("GrabCut iterations", "Iteraciones de GrabCut"),
    "x do retângulo": ("Rectangle x", "x del rectángulo"),
    "y do retângulo": ("Rectangle y", "y del rectángulo"),
    "largura do retângulo": ("Rectangle width", "ancho del rectángulo"),
    "altura do retângulo": ("Rectangle height", "alto del rectángulo"),
    "Suavização": ("Smoothing", "Suavizado"),
    "Elasticidade": ("Elasticity", "Elasticidad"),
    "Rigidez": ("Stiffness", "Rigidez"),
    "Peso da borda": ("Edge weight", "Peso del borde"),
    "Passo": ("Step", "Paso"),
    "Centro inicial x": ("Initial center x", "Centro inicial x"),
    "Centro inicial y": ("Initial center y", "Centro inicial y"),
    "Raio inicial": ("Initial radius", "Radio inicial"),
    "Passo temporal": ("Time step", "Paso temporal"),
    "Peso da curvatura": ("Curvature weight", "Peso de la curvatura"),
    "Peso interno": ("Internal weight", "Peso interno"),
    "Peso externo": ("External weight", "Peso externo"),
}


def _traduzir(texto: str) -> tuple[str, str, str]:
    ingles, espanhol = TRADUCOES_PT_EN_ES.get(texto, (texto, texto))
    return texto, ingles, espanhol


def _textos(nome: str, descricao: str) -> dict[str, Textos]:
    _, nome_en, nome_es = _traduzir(nome)
    _, descricao_en, descricao_es = _traduzir(descricao)
    return {
        "pt": Textos(nome=nome, descricao=descricao),
        "en": Textos(nome=nome_en, descricao=descricao_en),
        "es": Textos(nome=nome_es, descricao=descricao_es),
    }


def _textos_parametro(nome: str, ajuda: str, opcoes: dict[str, str] | None = None) -> dict[str, TextosParametro]:
    _, nome_en, nome_es = _traduzir(nome)
    _, ajuda_en, ajuda_es = _traduzir(ajuda)
    return {
        "pt": TextosParametro(nome=nome, ajuda=ajuda, opcoes=opcoes),
        "en": TextosParametro(nome=nome_en, ajuda=ajuda_en, opcoes=opcoes),
        "es": TextosParametro(nome=nome_es, ajuda=ajuda_es, opcoes=opcoes),
    }


def _textos_notacao(
    legenda_pt: list[str],
    legenda_en: list[str],
    legenda_es: list[str],
    nota_pt: str | None = None,
    nota_en: str | None = None,
    nota_es: str | None = None,
) -> dict[str, TextosNotacao]:
    return {
        "pt": TextosNotacao(legenda=legenda_pt, nota=nota_pt),
        "en": TextosNotacao(legenda=legenda_en, nota=nota_en),
        "es": TextosNotacao(legenda=legenda_es, nota=nota_es),
    }


def _notacao(
    latex: str,
    legenda_pt: list[str],
    legenda_en: list[str],
    legenda_es: list[str],
    nota_pt: str | None = None,
    nota_en: str | None = None,
    nota_es: str | None = None,
) -> Notacao:
    return Notacao(
        latex=latex,
        textos=_textos_notacao(legenda_pt, legenda_en, legenda_es, nota_pt, nota_en, nota_es),
    )


def _referencia(
    tipo: str,
    titulo: str,
    onde: str,
    ano: int,
    autores: list[str] | None = None,
    secao: str | None = None,
    url: str | None = None,
) -> Referencia:
    return Referencia(
        tipo=tipo,
        titulo=titulo,
        onde=onde,
        ano=ano,
        autores=autores,
        secao=secao,
        url=url,
    )


def _parametro_enum(nome: str, ajuda: str, padrao: str, opcoes: list[str]) -> Parametro:
    return Parametro(
        tipo="enum",
        padrao=padrao,
        opcoes=opcoes,
        textos=_textos_parametro(nome, ajuda, {str(valor): str(valor) for valor in opcoes}),
    )


def _parametro_int(nome: str, ajuda: str, padrao: int, minimo: int | None = None, maximo: int | None = None) -> Parametro:
    return Parametro(
        tipo="int",
        padrao=padrao,
        min=minimo,
        max=maximo,
        passo=1,
        textos=_textos_parametro(nome, ajuda),
    )


def _parametro_coeficiente(
    nome: str,
    padrao: float,
    ajuda_pt: str,
    ajuda_en: str,
    ajuda_es: str,
) -> Parametro:
    return Parametro(
        tipo="float",
        padrao=padrao,
        textos={
            "pt": TextosParametro(nome=nome, ajuda=ajuda_pt),
            "en": TextosParametro(nome=nome, ajuda=ajuda_en),
            "es": TextosParametro(nome=nome, ajuda=ajuda_es),
        },
    )


def _parametro_float(
    nome: str,
    ajuda: str,
    padrao: float,
    minimo: float | None = None,
    maximo: float | None = None,
    passo: float | None = None,
) -> Parametro:
    return Parametro(
        tipo="float",
        padrao=padrao,
        min=minimo,
        max=maximo,
        passo=passo,
        textos=_textos_parametro(nome, ajuda),
    )


def _com_ajuda(
    parametro: Parametro,
    ajuda_pt: str,
    ajuda_en: str,
    ajuda_es: str,
) -> Parametro:
    parametro.textos["pt"].ajuda = ajuda_pt
    parametro.textos["en"].ajuda = ajuda_en
    parametro.textos["es"].ajuda = ajuda_es
    return parametro


def _parametro_bins() -> Parametro:
    return _com_ajuda(
        _parametro_int("Bins", "Quantidade de bins", 256, 2, 512),
        "Agrupa níveis de intensidade para formar o histograma. Poucos bins escondem detalhes; muitos deixam o gráfico mais irregular.",
        "Groups intensity levels into histogram bins. Few bins hide detail; many make the plot less smooth.",
        "Agrupa niveles de intensidad en intervalos. Pocos ocultan detalle; muchos hacen el gráfico menos uniforme.",
    )


def _data_url_png(image_bytes: bytes) -> str:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _sanitize_number(value: Any) -> bool | int | float | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return None


def _measure_map(payload: Any) -> dict[str, bool | int | float | None]:
    if isinstance(payload, dict):
        measures: dict[str, bool | int | float | None] = {}
        for key, value in payload.items():
            if isinstance(value, (dict, list, tuple)):
                continue
            sanitized = _sanitize_number(value)
            if sanitized is not None or isinstance(value, (bool, int, float)):
                measures[key] = sanitized
        return measures
    return {}


def _histogram_outputs(payload: dict[str, Any]) -> Saidas:
    series = payload.get("channels")
    if isinstance(series, dict):
        matrices = [series[key] for key in sorted(series)]
    elif "counts" in payload and isinstance(payload["counts"], list):
        counts = payload["counts"]
        if counts and isinstance(counts[0], list):
            width = len(counts)
            height = len(counts[0])
            matrix = np.array(counts, dtype=np.float32)
            maximum = float(matrix.max()) if matrix.size else 0.0
            normalized = np.zeros_like(matrix, dtype=np.uint8)
            if maximum > 0:
                normalized = np.uint8(np.clip(matrix * (255.0 / maximum), 0, 255))
            heatmap = cv2.resize(normalized, (height * 4, width * 4), interpolation=cv2.INTER_NEAREST)
            colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_TURBO)
            _, encoded = cv2.imencode(".png", colored)
            return Saidas(
                Visualizacao=_data_url_png(encoded.tobytes()),
                Medidas={
                    "bins_h": width,
                    "bins_s": height,
                    "contagem_total": float(matrix.sum()),
                    "contagem_maxima": maximum,
                },
            )
        matrices = [counts]
    else:
        matrices = []

    width, height = 480, 240
    graph = np.full((height, width, 3), 255, dtype=np.uint8)
    colors = [(0, 0, 0), (0, 0, 255), (0, 128, 0), (255, 0, 0)]
    for series_index, values in enumerate(matrices):
        if not values:
            continue
        values_array = np.array(values, dtype=np.float32)
        maximum = float(values_array.max())
        if maximum <= 0:
            continue
        points = []
        divisor = max(1, len(values_array) - 1)
        for index, value in enumerate(values_array):
            x = 1 + int(index * (width - 2) / divisor)
            y = height - 1 - int(float(value) * (height - 2) / maximum)
            points.append((x, y))
        cv2.polylines(graph, [np.array(points, dtype=np.int32)], False, colors[series_index % len(colors)], 2)
    _, encoded = cv2.imencode(".png", graph)
    all_values = np.concatenate([np.array(values, dtype=np.float32) for values in matrices]) if matrices else np.array([])
    return Saidas(
        Visualizacao=_data_url_png(encoded.tobytes()),
        Medidas={
            "bins": len(matrices[0]) if matrices else 0,
            "series": len(matrices),
            "contagem_total": float(all_values.sum()),
            "contagem_maxima": float(all_values.max()) if all_values.size else 0.0,
        },
    )


def _kernel_window_outputs(payload: dict[str, Any]) -> Saidas:
    imagem = payload.get("window_image_base64")
    return Saidas(
        Medidas=_measure_map(payload),
        Visualizacao=f"data:image/png;base64,{imagem}" if isinstance(imagem, str) else None,
    )


def _contour_metric_map(payload: dict[str, Any]) -> dict[str, bool | int | float | None]:
    metrics = payload.get("metrics")
    if not isinstance(metrics, list):
        return _measure_map(payload)
    areas = [float(item["area"]) for item in metrics if isinstance(item, dict) and "area" in item]
    perimeters = [
        float(item["perimeter"])
        for item in metrics
        if isinstance(item, dict) and "perimeter" in item
    ]
    return {
        "contornos": len(metrics),
        "area_total": sum(areas),
        "area_maxima": max(areas, default=0.0),
        "perimetro_total": sum(perimeters),
        "perimetro_maximo": max(perimeters, default=0.0),
    }


def _contours_from_payload(payload: dict[str, Any]) -> list[list[tuple[float, float]]]:
    if "contours" in payload:
        contours = payload["contours"]
        return [[(float(x), float(y)) for x, y in contour["points"]] for contour in contours]
    if "approximations" in payload:
        approximations = payload["approximations"]
        return [[(float(x), float(y)) for x, y in contour["points"]] for contour in approximations]
    return []


def _ensure_example_assets() -> None:
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    gradiente_path = EXAMPLES_DIR / "gradiente.png"
    if not gradiente_path.exists():
        height, width = 160, 160
        x = np.linspace(0, 255, width, dtype=np.uint8)
        y = np.linspace(0, 255, height, dtype=np.uint8)
        xx, yy = np.meshgrid(x, y)
        image = np.dstack((xx, yy, ((xx.astype(np.uint16) + yy.astype(np.uint16)) // 2).astype(np.uint8)))
        ok, encoded = cv2.imencode(".png", image)
        if ok:
            gradiente_path.write_bytes(encoded.tobytes())

    formas_path = EXAMPLES_DIR / "formas.png"
    if not formas_path.exists():
        image = np.zeros((160, 160, 3), dtype=np.uint8)
        cv2.rectangle(image, (15, 15), (80, 80), (255, 255, 255), -1)
        cv2.circle(image, (110, 110), 30, (200, 200, 200), -1)
        ok, encoded = cv2.imencode(".png", image)
        if ok:
            formas_path.write_bytes(encoded.tobytes())


ABAS: list[Aba] = [
    Aba(id="fundamentos", ordem=1, icone="book-open", textos=_textos("Fundamentos", "Medições e inspeção.")),
    Aba(id="canais", ordem=2, icone="layers", textos=_textos("Canais", "Conversão de espaço e extração.")),
    Aba(id="filtros", ordem=3, icone="sliders-horizontal", textos=_textos("Filtros", "Suavização e realce.")),
    Aba(id="bordas", ordem=4, icone="scan-line", textos=_textos("Bordas", "Detecção de bordas.")),
    Aba(id="histograma", ordem=5, icone="chart-column", textos=_textos("Histograma", "Análise de distribuição.")),
    Aba(id="morfologia", ordem=6, icone="shapes", textos=_textos("Morfologia", "Operações morfológicas.")),
    Aba(id="transformacoes", ordem=7, icone="rotate-cw", textos=_textos("Transformações", "Transformações geométricas.")),
    Aba(id="contornos", ordem=8, icone="spline", textos=_textos("Contornos", "Extração e métricas.")),
    Aba(id="segmentacao", ordem=9, icone="scissors", textos=_textos("Segmentação", "Métodos de segmentação.")),
]


EXEMPLOS: list[Exemplo] = [
    Exemplo(
        id="sintetico-gradiente",
        abas=[aba.id for aba in ABAS],
        arquivos={"imagem": "examples/gradiente.png"},
        licenca="CC0-1.0",
        credito="Imagem sintética local",
        textos={
            "pt": TextosExemplo(licenca="CC0-1.0", credito="Imagem sintética local"),
            "en": TextosExemplo(licenca="CC0-1.0", credito="Local synthetic image"),
            "es": TextosExemplo(licenca="CC0-1.0", credito="Imagen sintética local"),
        },
    ),
    Exemplo(
        id="sintetico-formas",
        abas=["contornos", "segmentacao", "morfologia"],
        arquivos={"imagem": "examples/formas.png"},
        licenca="CC0-1.0",
        credito="Imagem sintética local",
        textos={
            "pt": TextosExemplo(licenca="CC0-1.0", credito="Imagem sintética local"),
            "en": TextosExemplo(licenca="CC0-1.0", credito="Local synthetic image"),
            "es": TextosExemplo(licenca="CC0-1.0", credito="Imagen sintética local"),
        },
    ),
]
EXEMPLOS_MAP = {item.id: item for item in EXEMPLOS}

REFS_FUNDAMENTOS = [
    _referencia(
        tipo="livro",
        titulo="Digital Image Processing",
        onde="4th ed., Pearson",
        ano=2018,
        autores=["GONZALEZ, R. C.", "WOODS, R. E."],
        secao="2.4",
    ),
    _referencia(
        tipo="livro",
        titulo="Computer Vision: Algorithms and Applications",
        onde="2nd ed., Springer",
        ano=2022,
        autores=["SZELISKI, R."],
        secao="3.1",
    ),
]

REFS_CANAIS = [
    _referencia(
        tipo="livro",
        titulo="Digital Image Processing",
        onde="4th ed., Pearson",
        ano=2018,
        autores=["GONZALEZ, R. C.", "WOODS, R. E."],
        secao="6.2",
    ),
    _referencia(
        tipo="livro",
        titulo="Computer Vision: Algorithms and Applications",
        onde="2nd ed., Springer",
        ano=2022,
        autores=["SZELISKI, R."],
        secao="2.1",
    ),
]

REFS_HISTOGRAMA = [
    _referencia(
        tipo="livro",
        titulo="Digital Image Processing",
        onde="4th ed., Pearson",
        ano=2018,
        autores=["GONZALEZ, R. C.", "WOODS, R. E."],
        secao="3.3",
    ),
    _referencia(
        tipo="artigo",
        titulo="Adaptive Histogram Equalization and Its Variations",
        onde="Computer Vision, Graphics, and Image Processing, 39(3), 355-368",
        ano=1987,
        autores=["PIZER, S. M.", "AMBURN, E. P.", "AUSTIN, J. D."],
        url="https://doi.org/10.1016/S0734-189X(87)80186-X",
    ),
]

REFS_FILTROS = [
    _referencia(
        tipo="livro",
        titulo="Digital Image Processing",
        onde="4th ed., Pearson",
        ano=2018,
        autores=["GONZALEZ, R. C.", "WOODS, R. E."],
        secao="3.5",
    ),
    _referencia(
        tipo="livro",
        titulo="Computer Vision: Algorithms and Applications",
        onde="2nd ed., Springer",
        ano=2022,
        autores=["SZELISKI, R."],
        secao="3.2",
    ),
]

REFS_BORDAS = [
    _referencia(
        tipo="artigo",
        titulo="A Computational Approach to Edge Detection",
        onde="IEEE Transactions on Pattern Analysis and Machine Intelligence, 8(6), 679-698",
        ano=1986,
        autores=["CANNY, J."],
        url="https://doi.org/10.1109/TPAMI.1986.4767851",
    ),
    _referencia(
        tipo="livro",
        titulo="Digital Image Processing",
        onde="4th ed., Pearson",
        ano=2018,
        autores=["GONZALEZ, R. C.", "WOODS, R. E."],
        secao="10.2",
    ),
]

REFS_MORFOLOGIA = [
    _referencia(
        tipo="livro",
        titulo="Image Analysis and Mathematical Morphology",
        onde="Academic Press",
        ano=1982,
        autores=["SERRA, J."],
        secao="3",
    ),
    _referencia(
        tipo="livro",
        titulo="Digital Image Processing",
        onde="4th ed., Pearson",
        ano=2018,
        autores=["GONZALEZ, R. C.", "WOODS, R. E."],
        secao="9.2",
    ),
]

REFS_TRANSFORMACOES = [
    _referencia(
        tipo="livro",
        titulo="Digital Image Processing",
        onde="4th ed., Pearson",
        ano=2018,
        autores=["GONZALEZ, R. C.", "WOODS, R. E."],
        secao="2.4",
    ),
    _referencia(
        tipo="livro",
        titulo="Computer Vision: Algorithms and Applications",
        onde="2nd ed., Springer",
        ano=2022,
        autores=["SZELISKI, R."],
        secao="3.6",
    ),
]

REFS_CONTORNOS = [
    _referencia(
        tipo="artigo",
        titulo="Topological Structural Analysis of Digitized Binary Images by Border Following",
        onde="Computer Vision, Graphics, and Image Processing, 30(1), 32-46",
        ano=1985,
        autores=["SUZUKI, S.", "ABE, K."],
        url="https://doi.org/10.1016/0734-189X(85)90016-7",
    ),
    _referencia(
        tipo="livro",
        titulo="Digital Image Processing",
        onde="4th ed., Pearson",
        ano=2018,
        autores=["GONZALEZ, R. C.", "WOODS, R. E."],
        secao="11.2",
    ),
]

REFS_SEGMENTACAO = [
    _referencia(
        tipo="artigo",
        titulo="Interactive Foreground Extraction using Iterated Graph Cuts",
        onde="ACM Transactions on Graphics, 23(3), 309-314",
        ano=2004,
        autores=["ROTHER, C.", "KOLMOGOROV, V.", "BLAKE, A."],
        url="https://doi.org/10.1145/1015706.1015720",
    ),
    _referencia(
        tipo="livro",
        titulo="Digital Image Processing",
        onde="4th ed., Pearson",
        ano=2018,
        autores=["GONZALEZ, R. C.", "WOODS, R. E."],
        secao="10.3",
    ),
]


TECNICAS: dict[str, TecnicaDef] = {
    "fundamentos-metadata": TecnicaDef(
        manifesto=ManifestoPublico(
            id="fundamentos-metadata",
            aba="fundamentos",
            familia="fundamentos",
            textos=_textos("Metadados da imagem", "Retorna medidas básicas da entrada."),
            notacao=_notacao(
                latex="P=H\\cdot W,\\quad c=\\text{canais},\\quad \\bar I=\\frac{1}{HW}\\sum_{y=1}^{H}\\sum_{x=1}^{W}I(x,y)",
                legenda_pt=[
                    "$H, W$: altura e largura da imagem em pixels.",
                    "$P$: total de pixels da imagem.",
                    "$\\bar I$: intensidade média da imagem.",
                ],
                legenda_en=[
                    "$H, W$: image height and width in pixels.",
                    "$P$: total number of image pixels.",
                    "$\\bar I$: mean image intensity.",
                ],
                legenda_es=[
                    "$H, W$: altura y ancho de la imagen en píxeles.",
                    "$P$: cantidad total de píxeles de la imagen.",
                    "$\\bar I$: intensidad media de la imagen.",
                ],
            ),
            referencias=REFS_FUNDAMENTOS,
            no_pipeline=False,
            ordem=10,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Medidas],
            exemplos=["sintetico-gradiente"],
        ),
        executar=lambda img, _: Saidas(Medidas={k: _sanitize_number(v) for k, v in image_metadata_from_bytes(img).items()}),
    ),
    "fundamentos-kernel-window": TecnicaDef(
        manifesto=ManifestoPublico(
            id="fundamentos-kernel-window",
            aba="fundamentos",
            familia="fundamentos",
            textos=_textos("Janela do kernel", "Inspeciona uma janela local da imagem."),
            notacao=_notacao(
                latex="W_{x,y}^{(k)}=I[y:y+k,\\ x:x+k]",
                legenda_pt=[
                    "$I$: imagem de entrada.",
                    "$k$: lado da janela (3, 4 ou 5).",
                    "$W_{x,y}^{(k)}$: recorte em $(x,y)$ com tamanho $k\\times k$.",
                ],
                legenda_en=[
                    "$I$: input image.",
                    "$k$: window side (3, 4, or 5).",
                    "$W_{x,y}^{(k)}$: crop at $(x,y)$ with size $k\\times k$.",
                ],
                legenda_es=[
                    "$I$: imagen de entrada.",
                    "$k$: lado de la ventana (3, 4 o 5).",
                    "$W_{x,y}^{(k)}$: recorte en $(x,y)$ de tamaño $k\\times k$.",
                ],
            ),
            referencias=REFS_FUNDAMENTOS,
            no_pipeline=False,
            ordem=20,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Medidas, Tipo.Visualizacao],
            exemplos=["sintetico-gradiente"],
            parametros={
                "kernel_size": _parametro_int("Tamanho do kernel", "3, 4 ou 5", 3, 3, 5),
                "x": _parametro_int("X", "Coordenada x da janela", 0, 0, 200),
                "y": _parametro_int("Y", "Coordenada y da janela", 0, 0, 200),
            },
        ),
        executar=lambda img, p: _kernel_window_outputs(
            kernel_window_from_bytes(img, p["kernel_size"], p["x"], p["y"])
        ),
    ),
    "canais-converter": TecnicaDef(
        manifesto=ManifestoPublico(
            id="canais-converter",
            aba="canais",
            familia="canais",
            textos=_textos("Conversão de espaço de cor", "Converte a imagem para outro espaço de cor."),
            notacao=_notacao(
                latex="\\mathbf{p}'=T(\\mathbf{p}),\\quad Y=0.299R+0.587G+0.114B",
                legenda_pt=[
                    "$\\mathbf{p}$ e $\\mathbf{p}'$: pixel antes e depois da conversão.",
                    "$T$: transformação para o espaço de cor de destino.",
                    "$Y$: luminância aproximada no modelo YCbCr.",
                ],
                legenda_en=[
                    "$\\mathbf{p}$ and $\\mathbf{p}'$: pixel before and after conversion.",
                    "$T$: transformation to the target color space.",
                    "$Y$: approximate luminance in the YCbCr model.",
                ],
                legenda_es=[
                    "$\\mathbf{p}$ y $\\mathbf{p}'$: píxel antes y después de la conversión.",
                    "$T$: transformación al espacio de color de destino.",
                    "$Y$: luminancia aproximada en el modelo YCbCr.",
                ],
            ),
            referencias=REFS_CANAIS,
            no_pipeline=False,
            ordem=10,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Imagem],
            exemplos=["sintetico-gradiente"],
            parametros={
                "target": _parametro_enum(
                    "Destino",
                    "Espaço de cor de saída",
                    "gray",
                    ["gray", "hsv", "hsl", "hsi", "ycbcr", "cmyk"],
                )
            },
        ),
        executar=lambda img, p: Saidas(Imagem=_data_url_png(convert_color_space_from_bytes(img, p["target"]))),
    ),
    "canais-extrair": TecnicaDef(
        manifesto=ManifestoPublico(
            id="canais-extrair",
            aba="canais",
            familia="canais",
            textos=_textos("Extração de canal", "Extrai um canal específico."),
            notacao=_notacao(
                latex="I_c(x,y)=\\mathbf{p}(x,y)_c",
                legenda_pt=[
                    "$\\mathbf{p}(x,y)$: vetor de componentes do pixel.",
                    "$c$: canal escolhido (como $r$, $g$, $b$, $h$, $s$, $v$, $y$).",
                    "$I_c$: imagem escalar formada só pelo canal selecionado.",
                ],
                legenda_en=[
                    "$\\mathbf{p}(x,y)$: pixel component vector.",
                    "$c$: selected channel (such as $r$, $g$, $b$, $h$, $s$, $v$, $y$).",
                    "$I_c$: scalar image built from the selected channel only.",
                ],
                legenda_es=[
                    "$\\mathbf{p}(x,y)$: vector de componentes del píxel.",
                    "$c$: canal elegido (como $r$, $g$, $b$, $h$, $s$, $v$, $y$).",
                    "$I_c$: imagen escalar formada solo por el canal seleccionado.",
                ],
            ),
            referencias=REFS_CANAIS,
            no_pipeline=False,
            ordem=20,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Imagem],
            exemplos=["sintetico-gradiente"],
            parametros={
                "channel_id": _parametro_enum(
                    "Canal",
                    "Canal para extração",
                    "r",
                    ["r", "g", "b", "h", "s", "v", "l", "a", "b_lab", "y", "cb", "cr"],
                )
            },
        ),
        executar=lambda img, p: Saidas(Imagem=_data_url_png(extract_channel_from_bytes(img, p["channel_id"]))),
    ),
    "filtros-aplicar": TecnicaDef(
        manifesto=ManifestoPublico(
            id="filtros-aplicar",
            aba="filtros",
            familia="filtros",
            textos=_textos("Filtros", "Suavização, realce e filtros não lineares."),
            notacao=_notacao(
                latex="J(x,y)=\\sum_{i=-k}^{k}\\sum_{j=-k}^{k}W(i,j)\\,I(x+i,y+j)",
                legenda_pt=[
                    "$I$ e $J$: imagens de entrada e saída.",
                    "$W(i,j)$: peso da máscara (kernel).",
                    "$k$: raio do kernel; tamanho total $2k+1$.",
                ],
                legenda_en=[
                    "$I$ and $J$: input and output images.",
                    "$W(i,j)$: mask (kernel) weight.",
                    "$k$: kernel radius; full size $2k+1$.",
                ],
                legenda_es=[
                    "$I$ y $J$: imágenes de entrada y salida.",
                    "$W(i,j)$: peso de la máscara (kernel).",
                    "$k$: radio del kernel; tamaño total $2k+1$.",
                ],
                nota_pt="Filtros não lineares (como mediana, máximo e mínimo) não seguem essa soma, mas ainda operam na mesma vizinhança local.",
                nota_en="Nonlinear filters (such as median, max, and min) do not follow this sum, but still operate on the same local neighborhood.",
                nota_es="Los filtros no lineales (como mediana, máximo y mínimo) no siguen esta suma, pero operan en el mismo vecindario local.",
            ),
            referencias=REFS_FILTROS,
            no_pipeline=False,
            ordem=10,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Imagem],
            exemplos=["sintetico-gradiente"],
            parametros={
                "filter_id": _parametro_enum(
                    "Filtro",
                    "Método de filtragem",
                    "gaussian",
                    [
                        "mean",
                        "weighted_mean",
                        "gaussian",
                        "median",
                        "max",
                        "min",
                        "midpoint",
                        "bilateral",
                        "unsharp",
                        "high_pass",
                        "low_pass",
                    ],
                ),
                "kernel_size": _com_ajuda(
                    _parametro_int("Kernel", "Tamanho ímpar >= 3", 3, 3, 31),
                    "Define a vizinhança do filtro. Kernels maiores alteram áreas maiores e podem borrar mais detalhes.",
                    "Sets the filter neighborhood. Larger kernels affect wider areas and may blur more detail.",
                    "Define el vecindario del filtro. Núcleos mayores afectan áreas más grandes y pueden borrar más detalles.",
                ),
                "sigma": _com_ajuda(
                    _parametro_float("Sigma", "Desvio padrão", 1.2, 0.0, 20.0, 0.1),
                    "Controla a suavização gaussiana. Valores maiores suavizam mais; zero preserva a imagem.",
                    "Controls Gaussian smoothing. Larger values smooth more; zero preserves the image.",
                    "Controla el suavizado gaussiano. Valores mayores suavizan más; cero conserva la imagen.",
                ),
                "amount": _com_ajuda(
                    _parametro_float("Amount", "Ganho do unsharp", 1.0, 0.0, 10.0, 0.1),
                    "Define a intensidade do realce. Valores altos podem criar halos e ruído aparente.",
                    "Sets the sharpening strength. High values may create halos and visible noise.",
                    "Define la intensidad del realce. Valores altos pueden crear halos y ruido visible.",
                ),
                "d": _com_ajuda(
                    _parametro_int("d", "Janela do bilateral", 5, 1, 21),
                    "Define o diâmetro da vizinhança bilateral. Valores maiores suavizam uma área mais ampla.",
                    "Sets the bilateral neighborhood diameter. Larger values smooth a wider area.",
                    "Define el diámetro del vecindario bilateral. Valores mayores suavizan un área más amplia.",
                ),
                "sigma_color": _com_ajuda(
                    _parametro_float("Sigma color", "Dispersão de cor", 75.0, 0.0, 255.0, 1.0),
                    "Limita diferenças de cor entre vizinhos. Valores altos misturam cores menos semelhantes.",
                    "Limits color differences between neighbors. High values mix less similar colors.",
                    "Limita diferencias de color entre vecinos. Valores altos mezclan colores menos similares.",
                ),
                "sigma_space": _com_ajuda(
                    _parametro_float("Sigma space", "Dispersão espacial", 75.0, 0.0, 255.0, 1.0),
                    "Limita a distância de influência entre pixels. Valores altos alcançam vizinhos mais distantes.",
                    "Limits the influence distance between pixels. High values reach more distant neighbors.",
                    "Limita la distancia de influencia entre píxeles. Valores altos alcanzan vecinos más lejanos.",
                ),
            },
        ),
        executar=lambda img, p: Saidas(Imagem=_data_url_png(apply_filter_from_bytes(image_bytes=img, **p))),
    ),
    "bordas-classicas": TecnicaDef(
        manifesto=ManifestoPublico(
            id="bordas-classicas",
            aba="bordas",
            familia="bordas",
            textos=_textos("Bordas clássicas", "Roberts, Prewitt, Sobel, Scharr e Laplaciano."),
            notacao=_notacao(
                latex="\\nabla I(x,y)=\\begin{bmatrix}I_x&I_y\\end{bmatrix}^{T},\\qquad \\|\\nabla I\\|=\\sqrt{I_x^2+I_y^2}",
                legenda_pt=[
                    "$I_x$ e $I_y$: derivadas aproximadas nas direções horizontal e vertical.",
                    "$\\nabla I$: vetor de gradiente local.",
                    "$\\|\\nabla I\\|$: magnitude usada para destacar bordas.",
                ],
                legenda_en=[
                    "$I_x$ and $I_y$: derivatives approximated in horizontal and vertical directions.",
                    "$\\nabla I$: local gradient vector.",
                    "$\\|\\nabla I\\|$: magnitude used to emphasize edges.",
                ],
                legenda_es=[
                    "$I_x$ e $I_y$: derivadas aproximadas en direcciones horizontal y vertical.",
                    "$\\nabla I$: vector de gradiente local.",
                    "$\\|\\nabla I\\|$: magnitud usada para resaltar bordes.",
                ],
            ),
            referencias=REFS_BORDAS,
            no_pipeline=False,
            ordem=10,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Imagem],
            exemplos=["sintetico-formas"],
            parametros={
                "method": _parametro_enum("Método", "Operador de borda", "sobel", ["roberts", "prewitt", "sobel", "scharr", "laplacian"]),
                "kernel_size": _com_ajuda(
                    _parametro_int("Kernel", "Tamanho ímpar >= 3", 3, 3, 31),
                    "Define o suporte do operador de borda. Kernels maiores respondem a estruturas mais largas.",
                    "Sets the edge operator support. Larger kernels respond to wider structures.",
                    "Define el soporte del operador de bordes. Núcleos mayores responden a estructuras más anchas.",
                ),
            },
        ),
        executar=lambda img, p: Saidas(Imagem=_data_url_png(apply_classical_edges_from_bytes(img, **p))),
    ),
    "bordas-avancadas": TecnicaDef(
        manifesto=ManifestoPublico(
            id="bordas-avancadas",
            aba="bordas",
            familia="bordas",
            textos=_textos("Bordas avançadas", "Canny, LoG, DoG e zero-crossing."),
            notacao=_notacao(
                latex="I_G=G_\\sigma * I,\\qquad \\text{NMS}(\\|\\nabla I_G\\|),\\qquad T_{baixa}<T_{alta}",
                legenda_pt=[
                    "$G_\\sigma$: gaussiana de desvio padrão $\\sigma$ para suavização.",
                    "$\\text{NMS}$: supressão de não máximos na direção do gradiente.",
                    "$T_{baixa}$ e $T_{alta}$: limiares da histerese do Canny.",
                ],
                legenda_en=[
                    "$G_\\sigma$: Gaussian with standard deviation $\\sigma$ for smoothing.",
                    "$\\text{NMS}$: non-maximum suppression along the gradient direction.",
                    "$T_{baixa}$ and $T_{alta}$: Canny hysteresis thresholds.",
                ],
                legenda_es=[
                    "$G_\\sigma$: gaussiana de desviación estándar $\\sigma$ para suavizado.",
                    "$\\text{NMS}$: supresión de no máximos en la dirección del gradiente.",
                    "$T_{baixa}$ y $T_{alta}$: umbrales de histéresis de Canny.",
                ],
                nota_pt="LoG suaviza a imagem e aplica o Laplaciano; DoG calcula o valor absoluto da diferença entre duas suavizações gaussianas e normaliza o resultado.",
                nota_en="LoG smooths the image and applies the Laplacian; DoG takes the absolute difference between two Gaussian smoothings and normalizes the result.",
                nota_es="LoG suaviza la imagen y aplica el Laplaciano; DoG calcula el valor absoluto de la diferencia entre dos suavizados gaussianos y normaliza el resultado.",
            ),
            referencias=REFS_BORDAS,
            no_pipeline=False,
            ordem=20,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Imagem],
            exemplos=["sintetico-formas"],
            parametros={
                "method": _parametro_enum("Método", "Detector avançado", "canny", ["canny", "log", "dog", "zero_crossing"]),
                "kernel_size": _com_ajuda(
                    _parametro_int("Kernel", "Tamanho ímpar >= 3", 3, 3, 31),
                    "Define a escala do filtro de suavização. Aumente para reduzir detalhes e ruído de pequena escala.",
                    "Sets the smoothing filter scale. Increase it to reduce small-scale detail and noise.",
                    "Define la escala del filtro de suavizado. Auméntela para reducir detalles y ruido pequeños.",
                ),
                "sigma": _com_ajuda(
                    _parametro_float("Sigma", "Desvio padrão", 1.0, 0.0, 20.0, 0.1),
                    "Controla a suavização inicial. Sigma maior favorece bordas de maior escala.",
                    "Controls initial smoothing. Larger sigma favors larger-scale edges.",
                    "Controla el suavizado inicial. Sigma mayor favorece bordes de mayor escala.",
                ),
                "sigma2": _com_ajuda(
                    _parametro_float("Sigma 2", "Segundo sigma", 2.0, 0.0, 30.0, 0.1),
                    "É a escala mais larga do DoG. Deve ser maior que sigma para produzir a diferença.",
                    "It is the wider DoG scale. It must be larger than sigma to produce the difference.",
                    "Es la escala más amplia de DoG. Debe ser mayor que sigma para producir la diferencia.",
                ),
                "threshold1": _com_ajuda(
                    _parametro_float("Threshold 1", "Limiar inferior", 50.0, 0.0, 255.0, 1.0),
                    "Baixa o mínimo para manter conexões entre bordas. Valores menores tendem a aceitar mais bordas fracas.",
                    "Sets the minimum for connected edges. Lower values tend to accept more weak edges.",
                    "Define el mínimo para bordes conectados. Valores menores suelen aceptar más bordes débiles.",
                ),
                "threshold2": _com_ajuda(
                    _parametro_float("Threshold 2", "Limiar superior", 150.0, 0.0, 255.0, 1.0),
                    "Marca bordas fortes do Canny. Valores maiores tornam o resultado mais seletivo.",
                    "Marks strong Canny edges. Larger values make the result more selective.",
                    "Marca bordes fuertes de Canny. Valores mayores vuelven el resultado más selectivo.",
                ),
            },
        ),
        executar=lambda img, p: Saidas(Imagem=_data_url_png(apply_advanced_edges_from_bytes(img, **p))),
    ),
    "limiarizacao-aplicar": TecnicaDef(
        manifesto=ManifestoPublico(
            id="limiarizacao-aplicar",
            aba="segmentacao",
            familia="limiarizacao",
            textos=_textos("Limiarização", "Limiarização clássica e adaptativa."),
            no_pipeline=False,
            ordem=10,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Imagem],
            exemplos=["sintetico-formas"],
            parametros={
                "method": _com_ajuda(
                    _parametro_enum(
                        "Método",
                        "Método de limiarização",
                        "binary",
                        [
                        "binary",
                        "binary_inverse",
                        "trunc",
                        "to_zero",
                        "to_zero_inverse",
                        "otsu",
                        "triangle",
                        "adaptive_mean",
                        "adaptive_gaussian",
                        ],
                    ),
                    "Escolha como o limite será aplicado. Métodos globais usam um único limiar; adaptativos calculam limiares locais.",
                    "Choose how the threshold is applied. Global methods use one threshold; adaptive methods calculate local thresholds.",
                    "Elija cómo se aplica el umbral. Los métodos globales usan uno; los adaptativos calculan umbrales locales.",
                ),
                "threshold": _com_ajuda(
                    _parametro_float("Threshold", "Limiar", 127.0, 0.0, 255.0, 1.0),
                    "Separa pixels de acordo com sua intensidade. Valores altos exigem pixels mais claros para serem selecionados.",
                    "Separates pixels by intensity. Higher values require brighter pixels to be selected.",
                    "Separa píxeles según su intensidad. Valores altos exigen píxeles más claros para seleccionarlos.",
                ),
                "max_value": _com_ajuda(
                    _parametro_float("Max value", "Valor máximo", 255.0, 0.0, 255.0, 1.0),
                    "É o valor atribuído aos pixels que passam no limiar. Em máscaras binárias, 255 representa branco.",
                    "It is the value assigned to pixels that pass the threshold. In binary masks, 255 means white.",
                    "Es el valor asignado a los píxeles que superan el umbral. En máscaras binarias, 255 representa blanco.",
                ),
                "block_size": _com_ajuda(
                    _parametro_int("Block size", "Janela ímpar >= 3", 11, 3, 101),
                    "Define a vizinhança usada para estimar cada limiar local. Janelas grandes lidam melhor com variações lentas.",
                    "Sets the neighborhood used to estimate each local threshold. Large windows handle slow variations better.",
                    "Define el vecindario usado para estimar cada umbral local. Ventanas grandes manejan mejor variaciones lentas.",
                ),
                "c": _com_ajuda(
                    _parametro_float("C", "Constante da adaptação", 2.0, -255.0, 255.0, 0.1),
                    "É subtraída da média ou gaussiana local. Aumente para tornar o limiar mais rigoroso.",
                    "It is subtracted from the local mean or Gaussian estimate. Increase it for a stricter threshold.",
                    "Se resta de la media o estimación gaussiana local. Auméntela para un umbral más estricto.",
                ),
            },
        ),
        executar=lambda img, p: Saidas(Imagem=_data_url_png(apply_threshold_from_bytes(img, **p))),
    ),
    "histograma-intensidade": TecnicaDef(
        manifesto=ManifestoPublico(
            id="histograma-intensidade",
            aba="histograma",
            familia="histograma",
            textos=_textos("Histograma de intensidade", "Contagens no canal de cinza."),
            notacao=_notacao(
                latex="h(i)=\\#\\{(x,y)\\mid I(x,y)=i\\}",
                legenda_pt=[
                    "$I(x,y)$: intensidade do pixel em tons de cinza.",
                    "$i$: nível de intensidade do bin.",
                    "$h(i)$: número de pixels com intensidade $i$.",
                ],
                legenda_en=[
                    "$I(x,y)$: grayscale intensity at pixel $(x,y)$.",
                    "$i$: intensity level of the bin.",
                    "$h(i)$: number of pixels with intensity $i$.",
                ],
                legenda_es=[
                    "$I(x,y)$: intensidad en escala de grises del píxel $(x,y)$.",
                    "$i$: nivel de intensidad del intervalo.",
                    "$h(i)$: cantidad de píxeles con intensidad $i$.",
                ],
            ),
            referencias=REFS_HISTOGRAMA,
            no_pipeline=False,
            ordem=10,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Medidas, Tipo.Visualizacao],
            exemplos=["sintetico-gradiente"],
            parametros={"bins": _parametro_bins()},
        ),
        executar=lambda img, p: _histogram_outputs(histogram_intensity_from_bytes(img, p["bins"])),
    ),
    "histograma-rgb": TecnicaDef(
        manifesto=ManifestoPublico(
            id="histograma-rgb",
            aba="histograma",
            familia="histograma",
            textos=_textos("Histograma RGB", "Histograma por canal RGB."),
            notacao=_notacao(
                latex="h_r(i),\\ h_g(i),\\ h_b(i)",
                legenda_pt=[
                    "$h_r, h_g, h_b$: histogramas dos canais vermelho, verde e azul.",
                    "$i$: nível de intensidade no intervalo $[0,255]$.",
                    "Cada canal é contado separadamente para comparar distribuição de cor.",
                ],
                legenda_en=[
                    "$h_r, h_g, h_b$: histograms of red, green, and blue channels.",
                    "$i$: intensity level in $[0,255]$.",
                    "Each channel is counted independently to compare color distribution.",
                ],
                legenda_es=[
                    "$h_r, h_g, h_b$: histogramas de los canales rojo, verde y azul.",
                    "$i$: nivel de intensidad en $[0,255]$.",
                    "Cada canal se cuenta por separado para comparar la distribución de color.",
                ],
            ),
            referencias=REFS_HISTOGRAMA,
            no_pipeline=False,
            ordem=20,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Medidas, Tipo.Visualizacao],
            exemplos=["sintetico-gradiente"],
            parametros={"bins": _parametro_bins()},
        ),
        executar=lambda img, p: _histogram_outputs(histogram_rgb_from_bytes(img, p["bins"])),
    ),
    "histograma-canal": TecnicaDef(
        manifesto=ManifestoPublico(
            id="histograma-canal",
            aba="histograma",
            familia="histograma",
            textos=_textos("Histograma por canal", "Histograma de um canal selecionado."),
            notacao=_notacao(
                latex="h_c(i)=\\#\\{(x,y)\\mid I_c(x,y)=i\\}",
                legenda_pt=[
                    "$c$: canal escolhido para análise.",
                    "$I_c$: imagem escalar do canal $c$.",
                    "$h_c(i)$: contagem de pixels do canal $c$ no nível $i$.",
                ],
                legenda_en=[
                    "$c$: selected channel for analysis.",
                    "$I_c$: scalar image of channel $c$.",
                    "$h_c(i)$: pixel count of channel $c$ at level $i$.",
                ],
                legenda_es=[
                    "$c$: canal seleccionado para el análisis.",
                    "$I_c$: imagen escalar del canal $c$.",
                    "$h_c(i)$: conteo de píxeles del canal $c$ en el nivel $i$.",
                ],
            ),
            referencias=REFS_HISTOGRAMA,
            no_pipeline=False,
            ordem=30,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Medidas, Tipo.Visualizacao],
            exemplos=["sintetico-gradiente"],
            parametros={
                "channel_id": _parametro_enum("Canal", "Canal para análise", "r", ["r", "g", "b", "h", "s", "v", "l", "a", "b_lab", "y", "cb", "cr"]),
                "bins": _parametro_bins(),
            },
        ),
        executar=lambda img, p: _histogram_outputs(
            histogram_channel_from_bytes(img, p["channel_id"], p["bins"])
        ),
    ),
    "histograma-normalizado": TecnicaDef(
        manifesto=ManifestoPublico(
            id="histograma-normalizado",
            aba="histograma",
            familia="histograma",
            textos=_textos("Histograma normalizado", "Histograma em probabilidade."),
            notacao=_notacao(
                latex="p(i)=\\frac{h(i)}{N},\\quad \\sum_i p(i)=1",
                legenda_pt=[
                    "$h(i)$: contagem do histograma no bin $i$.",
                    "$N$: total de pixels da imagem.",
                    "$p(i)$: probabilidade de ocorrência do nível $i$.",
                ],
                legenda_en=[
                    "$h(i)$: histogram count at bin $i$.",
                    "$N$: total number of image pixels.",
                    "$p(i)$: occurrence probability of level $i$.",
                ],
                legenda_es=[
                    "$h(i)$: conteo del histograma en el intervalo $i$.",
                    "$N$: total de píxeles de la imagen.",
                    "$p(i)$: probabilidad de ocurrencia del nivel $i$.",
                ],
            ),
            referencias=REFS_HISTOGRAMA,
            no_pipeline=False,
            ordem=40,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Medidas, Tipo.Visualizacao],
            exemplos=["sintetico-gradiente"],
            parametros={"bins": _parametro_bins()},
        ),
        executar=lambda img, p: _histogram_outputs(histogram_normalized_from_bytes(img, p["bins"])),
    ),
    "histograma-cumulativo": TecnicaDef(
        manifesto=ManifestoPublico(
            id="histograma-cumulativo",
            aba="histograma",
            familia="histograma",
            textos=_textos("Histograma cumulativo", "Acumulado da intensidade."),
            notacao=_notacao(
                latex="H_c(i)=\\sum_{j=0}^{i}h(j)",
                legenda_pt=[
                    "$h(j)$: contagem no nível $j$.",
                    "$H_c(i)$: total acumulado até o nível $i$.",
                    "$H_c$ cresce monotonicamente e termina em $N$.",
                ],
                legenda_en=[
                    "$h(j)$: count at level $j$.",
                    "$H_c(i)$: cumulative total up to level $i$.",
                    "$H_c$ is monotonic and ends at $N$.",
                ],
                legenda_es=[
                    "$h(j)$: conteo en el nivel $j$.",
                    "$H_c(i)$: total acumulado hasta el nivel $i$.",
                    "$H_c$ crece de forma monótona y termina en $N$.",
                ],
            ),
            referencias=REFS_HISTOGRAMA,
            no_pipeline=False,
            ordem=50,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Medidas, Tipo.Visualizacao],
            exemplos=["sintetico-gradiente"],
            parametros={"bins": _parametro_bins()},
        ),
        executar=lambda img, p: _histogram_outputs(histogram_cumulative_from_bytes(img, p["bins"])),
    ),
    "histograma-hsv": TecnicaDef(
        manifesto=ManifestoPublico(
            id="histograma-hsv",
            aba="histograma",
            familia="histograma",
            textos=_textos("Histograma HSV", "Histograma por canal HSV."),
            notacao=_notacao(
                latex="h_H(i),\\ h_S(i),\\ h_V(i)",
                legenda_pt=[
                    "$h_H, h_S, h_V$: histogramas de matiz, saturação e valor.",
                    "$H$: ângulo de cor; $S$: pureza; $V$: brilho.",
                    "A separação facilita analisar cor e iluminação em eixos distintos.",
                ],
                legenda_en=[
                    "$h_H, h_S, h_V$: hue, saturation, and value histograms.",
                    "$H$: color angle; $S$: purity; $V$: brightness.",
                    "Separation helps analyze color and illumination on distinct axes.",
                ],
                legenda_es=[
                    "$h_H, h_S, h_V$: histogramas de matiz, saturación y valor.",
                    "$H$: ángulo de color; $S$: pureza; $V$: brillo.",
                    "La separación ayuda a analizar color e iluminación en ejes distintos.",
                ],
            ),
            referencias=REFS_HISTOGRAMA,
            no_pipeline=False,
            ordem=60,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Medidas, Tipo.Visualizacao],
            exemplos=["sintetico-gradiente"],
            parametros={"bins": _parametro_bins()},
        ),
        executar=lambda img, p: _histogram_outputs(histogram_hsv_from_bytes(img, p["bins"])),
    ),
    "histograma-2d": TecnicaDef(
        manifesto=ManifestoPublico(
            id="histograma-2d",
            aba="histograma",
            familia="histograma",
            textos=_textos("Histograma 2D", "Histograma conjunto HxS."),
            notacao=_notacao(
                latex="h_{HS}(u,v)=\\#\\{(x,y)\\mid H(x,y)=u,\\ S(x,y)=v\\}",
                legenda_pt=[
                    "$u, v$: bins de matiz e saturação.",
                    "$h_{HS}(u,v)$: frequência conjunta dos pares $(H,S)$.",
                    "Representa distribuição de cor em duas dimensões.",
                ],
                legenda_en=[
                    "$u, v$: hue and saturation bins.",
                    "$h_{HS}(u,v)$: joint frequency of $(H,S)$ pairs.",
                    "Represents color distribution in two dimensions.",
                ],
                legenda_es=[
                    "$u, v$: intervalos de matiz y saturación.",
                    "$h_{HS}(u,v)$: frecuencia conjunta de pares $(H,S)$.",
                    "Representa la distribución de color en dos dimensiones.",
                ],
            ),
            referencias=REFS_HISTOGRAMA,
            no_pipeline=False,
            ordem=70,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Medidas, Tipo.Visualizacao],
            exemplos=["sintetico-gradiente"],
            parametros={
                "h_bins": _com_ajuda(
                    _parametro_int("H bins", "Bins de matiz", 32, 2, 180),
                    "Agrupa os tons de cor no eixo horizontal. Mais bins distinguem matizes próximas.",
                    "Groups color hues on the horizontal axis. More bins distinguish nearby hues.",
                    "Agrupa tonos de color en el eje horizontal. Más intervalos distinguen matices cercanos.",
                ),
                "s_bins": _com_ajuda(
                    _parametro_int("S bins", "Bins de saturação", 32, 2, 256),
                    "Agrupa a intensidade da cor no eixo vertical. Mais bins preservam diferenças sutis de saturação.",
                    "Groups color intensity on the vertical axis. More bins preserve subtle saturation differences.",
                    "Agrupa la intensidad del color en el eje vertical. Más intervalos conservan diferencias sutiles de saturación.",
                ),
            },
        ),
        executar=lambda img, p: _histogram_outputs(
            histogram_2d_from_bytes(img, p["h_bins"], p["s_bins"])
        ),
    ),
    "histograma-transformar": TecnicaDef(
        manifesto=ManifestoPublico(
            id="histograma-transformar",
            aba="histograma",
            familia="histograma",
            textos=_textos("Transformação de histograma", "Equalização e transformações de contraste."),
            notacao=_notacao(
                latex="s=T(r),\\quad s_k=(L-1)\\sum_{j=0}^{k}p_r(r_j)",
                legenda_pt=[
                    "$r$ e $s$: intensidades de entrada e saída.",
                    "$T$: transformação monotônica aplicada ao histograma.",
                    "$s_k$: forma discreta da equalização por CDF.",
                ],
                legenda_en=[
                    "$r$ and $s$: input and output intensities.",
                    "$T$: monotonic transform applied to the histogram.",
                    "$s_k$: discrete CDF-based equalization form.",
                ],
                legenda_es=[
                    "$r$ y $s$: intensidades de entrada y salida.",
                    "$T$: transformación monótona aplicada al histograma.",
                    "$s_k$: forma discreta de ecualización por CDF.",
                ],
            ),
            referencias=REFS_HISTOGRAMA,
            no_pipeline=False,
            ordem=80,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Imagem],
            exemplos=["sintetico-gradiente"],
            parametros={
                "transform_id": _parametro_enum("Transformação", "Tipo de transformação", "equalization", ["equalization", "clahe", "histogram_stretching", "contrast_stretching", "gamma", "log", "power_law"]),
                "gamma": _com_ajuda(
                    _parametro_float("Gamma", "Gamma", 1.0, 0.01, 10.0, 0.01),
                    "Realça tons escuros com valores abaixo de 1. Valores acima de 1 escurecem tons médios.",
                    "Brightens dark tones below 1. Values above 1 darken midtones.",
                    "Aclara tonos oscuros con valores menores que 1. Valores mayores que 1 oscurecen tonos medios.",
                ),
                "power": _com_ajuda(
                    _parametro_float("Power", "Expoente", 1.0, 0.01, 10.0, 0.01),
                    "Aplica uma potência à intensidade normalizada. Valores diferentes de 1 curvam o contraste.",
                    "Applies a power to normalized intensity. Values other than 1 reshape contrast.",
                    "Aplica una potencia a la intensidad normalizada. Valores distintos de 1 modifican el contraste.",
                ),
                "gain": _com_ajuda(
                    _parametro_float("Gain", "Ganho", 1.0, 0.01, 10.0, 0.01),
                    "Multiplica a transformação logarítmica. Um ganho maior expande tons claros e pode saturar o resultado.",
                    "Multiplies the logarithmic transform. Higher gain expands bright tones and may saturate the result.",
                    "Multiplica la transformación logarítmica. Una ganancia mayor expande tonos claros y puede saturar.",
                ),
                "clip_limit": _com_ajuda(
                    _parametro_float("Clip limit", "CLAHE clip", 2.0, 0.01, 20.0, 0.1),
                    "Limita o aumento de contraste em cada bloco. Valores altos reforçam mais ruído.",
                    "Limits contrast growth in each tile. Higher values amplify more noise.",
                    "Limita el aumento de contraste en cada bloque. Valores altos amplifican más ruido.",
                ),
                "tile_grid_size": _com_ajuda(
                    _parametro_int("Tile", "Grade CLAHE", 8, 2, 64),
                    "Divide a imagem em blocos locais. Blocos menores adaptam o contraste a regiões mais específicas.",
                    "Divides the image into local tiles. Smaller tiles adapt contrast to more specific regions.",
                    "Divide la imagen en bloques locales. Bloques menores adaptan el contraste a regiones más específicas.",
                ),
                "lower_percentile": _com_ajuda(
                    _parametro_float("Percentil inferior", "Percentil baixo", 2.0, 0.0, 100.0, 0.1),
                    "Ignora a fração mais escura ao medir a faixa. Aumente para reduzir a influência de sombras extremas.",
                    "Ignores the darkest fraction when measuring the range. Increase it to reduce extreme shadows.",
                    "Ignora la fracción más oscura al medir el rango. Auméntelo para reducir sombras extremas.",
                ),
                "upper_percentile": _com_ajuda(
                    _parametro_float("Percentil superior", "Percentil alto", 98.0, 0.0, 100.0, 0.1),
                    "Ignora a fração mais clara ao medir a faixa. Diminua para reduzir a influência de destaques extremos.",
                    "Ignores the brightest fraction when measuring the range. Decrease it to reduce extreme highlights.",
                    "Ignora la fracción más clara al medir el rango. Disminúyalo para reducir reflejos extremos.",
                ),
            },
        ),
        executar=lambda img, p: Saidas(Imagem=_data_url_png(apply_histogram_transform_from_bytes(image_bytes=img, **p))),
    ),
    "morfologia-aplicar": TecnicaDef(
        manifesto=ManifestoPublico(
            id="morfologia-aplicar",
            aba="morfologia",
            familia="morfologia",
            textos=_textos("Morfologia", "Operações morfológicas clássicas."),
            notacao=_notacao(
                latex="A\\ominus B=\\{z\\mid B_z\\subseteq A\\},\\qquad A\\oplus B=\\{z\\mid (\\hat B)_z\\cap A\\neq\\varnothing\\}",
                legenda_pt=[
                    "$A$: conjunto de pixels do objeto (imagem binária).",
                    "$B$: elemento estruturante (kernel morfológico).",
                    "$\\ominus$ e $\\oplus$: erosão e dilatação.",
                ],
                legenda_en=[
                    "$A$: set of object pixels (binary image).",
                    "$B$: structuring element (morphological kernel).",
                    "$\\ominus$ and $\\oplus$: erosion and dilation.",
                ],
                legenda_es=[
                    "$A$: conjunto de píxeles del objeto (imagen binaria).",
                    "$B$: elemento estructurante (kernel morfológico).",
                    "$\\ominus$ y $\\oplus$: erosión y dilatación.",
                ],
                nota_pt="Abertura e fechamento são composições: abertura = erosão seguida de dilatação; fechamento = dilatação seguida de erosão.",
                nota_en="Opening and closing are compositions: opening = erosion followed by dilation; closing = dilation followed by erosion.",
                nota_es="La apertura y el cierre son composiciones: apertura = erosión seguida de dilatación; cierre = dilatación seguida de erosión.",
            ),
            referencias=REFS_MORFOLOGIA,
            no_pipeline=False,
            ordem=10,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Imagem],
            exemplos=["sintetico-formas"],
            parametros={
                "operation": _com_ajuda(
                    _parametro_enum("Operação", "Operação morfológica", "erosion", ["erosion", "dilation", "opening", "closing", "morphological_gradient", "top_hat", "black_hat"]),
                    "Escolha o efeito morfológico. Opening remove pontos claros; closing preenche lacunas; hats isolam detalhes.",
                    "Choose the morphological effect. Opening removes bright points; closing fills gaps; hats isolate details.",
                    "Elija el efecto morfológico. Apertura elimina puntos claros; cierre rellena huecos; hats aíslan detalles.",
                ),
                "kernel_size": _com_ajuda(
                    _parametro_int("Kernel", "Tamanho ímpar >= 3", 3, 3, 31),
                    "Define o tamanho do elemento estruturante. Kernels maiores alteram objetos e lacunas maiores.",
                    "Sets the structuring element size. Larger kernels affect larger objects and gaps.",
                    "Define el tamaño del elemento estructurante. Núcleos mayores afectan objetos y huecos mayores.",
                ),
                "kernel_shape": _com_ajuda(
                    _parametro_enum("Shape", "Forma do kernel", "rect", ["rect", "ellipse", "cross"]),
                    "Define quais vizinhos pertencem ao elemento. A elipse é isotrópica; a cruz respeita eixos principais.",
                    "Defines which neighbors belong to the element. An ellipse is isotropic; a cross follows the main axes.",
                    "Define qué vecinos pertenecen al elemento. La elipse es isotrópica; la cruz sigue los ejes principales.",
                ),
                "iterations": _parametro_int("Iterações", "Número de iterações", 1, 1, 20),
            },
        ),
        executar=lambda img, p: Saidas(Imagem=_data_url_png(apply_morphology_from_bytes(img, **p))),
    ),
    "transformacao-geometrica": TecnicaDef(
        manifesto=ManifestoPublico(
            id="transformacao-geometrica",
            aba="transformacoes",
            familia="transformacoes",
            textos=_textos("Transformação geométrica", "Translação, rotação, escala e afins."),
            notacao=_notacao(
                latex="\\begin{bmatrix}x'\\\\y'\\\\1\\end{bmatrix}=\\mathbf{H}\\begin{bmatrix}x\\\\y\\\\1\\end{bmatrix}",
                legenda_pt=[
                    "$\\mathbf{H}$: matriz da transformação (afim ou projetiva).",
                    "$(x,y)$ e $(x',y')$: coordenadas antes e depois da transformação.",
                    "Translação, rotação, escala e cisalhamento são casos particulares de $\\mathbf{H}$.",
                ],
                legenda_en=[
                    "$\\mathbf{H}$: transformation matrix (affine or projective).",
                    "$(x,y)$ and $(x',y')$: coordinates before and after the transform.",
                    "Translation, rotation, scaling, and shear are special cases of $\\mathbf{H}$.",
                ],
                legenda_es=[
                    "$\\mathbf{H}$: matriz de transformación (afín o proyectiva).",
                    "$(x,y)$ y $(x',y')$: coordenadas antes y después de la transformación.",
                    "Traslación, rotación, escala y cizallamiento son casos particulares de $\\mathbf{H}$.",
                ],
            ),
            referencias=REFS_TRANSFORMACOES,
            no_pipeline=False,
            ordem=10,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Imagem],
            exemplos=["sintetico-formas"],
            parametros={
                "transform_id": _parametro_enum("Transformação", "Tipo de transformação", "rotate", ["translate", "rotate", "scale", "reflect", "shear", "affine", "perspective"]),
                "interpolation": _com_ajuda(
                    _parametro_enum("Interpolação", "Tipo de interpolação", "bilinear", ["nearest", "bilinear", "bicubic", "lanczos"]),
                    "Estima pixels que caem entre posições inteiras. Nearest preserva rótulos; bicubic e Lanczos priorizam nitidez.",
                    "Estimates pixels falling between integer positions. Nearest preserves labels; bicubic and Lanczos favor sharpness.",
                    "Estima píxeles entre posiciones enteras. Nearest conserva etiquetas; bicúbica y Lanczos favorecen nitidez.",
                ),
                "tx": _parametro_float("tx", "Deslocamento x", 0.0, -500.0, 500.0, 1.0),
                "ty": _parametro_float("ty", "Deslocamento y", 0.0, -500.0, 500.0, 1.0),
                "angle": _parametro_float("Ângulo", "Rotação em graus", 0.0, -360.0, 360.0, 1.0),
                "scale_x": _parametro_float("Scale x", "Escala em x", 1.0, 0.01, 5.0, 0.01),
                "scale_y": _parametro_float("Scale y", "Escala em y", 1.0, 0.01, 5.0, 0.01),
                "reflect_axis": _parametro_enum("Eixo", "Eixo de reflexão", "x", ["x", "y", "both"]),
                "shear_x": _parametro_float("Shear x", "Cisalhamento x", 0.0, -2.0, 2.0, 0.01),
                "shear_y": _parametro_float("Shear y", "Cisalhamento y", 0.0, -2.0, 2.0, 0.01),
                "affine_a00": _parametro_coeficiente(
                    "a00", 1.0,
                    "Multiplica x na nova coordenada horizontal x'.",
                    "Multiplies x in the new horizontal coordinate x'.",
                    "Multiplica x en la nueva coordenada horizontal x'.",
                ),
                "affine_a01": _parametro_coeficiente(
                    "a01", 0.0,
                    "Controla a influência de y sobre x'; produz cisalhamento horizontal.",
                    "Controls how y affects x'; it produces horizontal shear.",
                    "Controla la influencia de y sobre x'; produce cizallamiento horizontal.",
                ),
                "affine_a02": _parametro_coeficiente(
                    "a02", 0.0,
                    "Soma um deslocamento horizontal à imagem.",
                    "Adds a horizontal displacement to the image.",
                    "Suma un desplazamiento horizontal a la imagen.",
                ),
                "affine_a10": _parametro_coeficiente(
                    "a10", 0.0,
                    "Controla a influência de x sobre y'; produz cisalhamento vertical.",
                    "Controls how x affects y'; it produces vertical shear.",
                    "Controla la influencia de x sobre y'; produce cizallamiento vertical.",
                ),
                "affine_a11": _parametro_coeficiente(
                    "a11", 1.0,
                    "Multiplica y na nova coordenada vertical y'.",
                    "Multiplies y in the new vertical coordinate y'.",
                    "Multiplica y en la nueva coordenada vertical y'.",
                ),
                "affine_a12": _parametro_coeficiente(
                    "a12", 0.0,
                    "Soma um deslocamento vertical à imagem.",
                    "Adds a vertical displacement to the image.",
                    "Suma un desplazamiento vertical a la imagen.",
                ),
                "perspective_p00": _parametro_coeficiente(
                    "p00", 1.0,
                    "Pondera x no numerador da coordenada x'.",
                    "Weights x in the numerator of coordinate x'.",
                    "Pondera x en el numerador de la coordenada x'.",
                ),
                "perspective_p01": _parametro_coeficiente(
                    "p01", 0.0,
                    "Pondera y no numerador da coordenada x'.",
                    "Weights y in the numerator of coordinate x'.",
                    "Pondera y en el numerador de la coordenada x'.",
                ),
                "perspective_p02": _parametro_coeficiente(
                    "p02", 0.0,
                    "Soma uma parcela constante ao numerador de x'.",
                    "Adds a constant term to the numerator of x'.",
                    "Suma un término constante al numerador de x'.",
                ),
                "perspective_p10": _parametro_coeficiente(
                    "p10", 0.0,
                    "Pondera x no numerador da coordenada y'.",
                    "Weights x in the numerator of coordinate y'.",
                    "Pondera x en el numerador de la coordenada y'.",
                ),
                "perspective_p11": _parametro_coeficiente(
                    "p11", 1.0,
                    "Pondera y no numerador da coordenada y'.",
                    "Weights y in the numerator of coordinate y'.",
                    "Pondera y en el numerador de la coordenada y'.",
                ),
                "perspective_p12": _parametro_coeficiente(
                    "p12", 0.0,
                    "Soma uma parcela constante ao numerador de y'.",
                    "Adds a constant term to the numerator of y'.",
                    "Suma un término constante al numerador de y'.",
                ),
                "perspective_p20": _parametro_coeficiente(
                    "p20", 0.0,
                    "Faz o divisor variar com x e cria deformação perspectiva horizontal.",
                    "Makes the divisor vary with x and creates horizontal perspective distortion.",
                    "Hace variar el divisor con x y crea distorsión de perspectiva horizontal.",
                ),
                "perspective_p21": _parametro_coeficiente(
                    "p21", 0.0,
                    "Faz o divisor variar com y e cria deformação perspectiva vertical.",
                    "Makes the divisor vary with y and creates vertical perspective distortion.",
                    "Hace variar el divisor con y y crea distorsión de perspectiva vertical.",
                ),
                "perspective_p22": _parametro_coeficiente(
                    "p22", 1.0,
                    "Define o termo constante do divisor; valores próximos de zero ampliam a perspectiva.",
                    "Sets the divisor's constant term; values near zero amplify the perspective.",
                    "Define el término constante del divisor; valores cercanos a cero amplifican la perspectiva.",
                ),
            },
        ),
        executar=lambda img, p: Saidas(Imagem=_data_url_png(apply_geometric_transform_from_bytes(image_bytes=img, **p))),
    ),
    "contornos-detectar": TecnicaDef(
        manifesto=ManifestoPublico(
            id="contornos-detectar",
            aba="contornos",
            familia="contornos",
            textos=_textos("Detecção de contornos", "Extrai as bordas da máscara binária e separa contornos externos, internos e hierárquicos."),
            notacao=_notacao(
                latex="C=\\{(x_i,y_i)\\}_{i=1}^{n}",
                legenda_pt=[
                    "$C$: sequência ordenada de pontos do contorno.",
                    "$n$: número de pontos da fronteira detectada.",
                    "O modo de recuperação define quais fronteiras entram em $C$.",
                ],
                legenda_en=[
                    "$C$: ordered sequence of contour points.",
                    "$n$: number of detected boundary points.",
                    "The retrieval mode determines which boundaries are included in $C$.",
                ],
                legenda_es=[
                    "$C$: secuencia ordenada de puntos del contorno.",
                    "$n$: número de puntos de la frontera detectada.",
                    "El modo de recuperación define qué fronteras entran en $C$.",
                ],
            ),
            referencias=REFS_CONTORNOS,
            no_pipeline=False,
            ordem=10,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Imagem, Tipo.Contornos, Tipo.Medidas],
            exemplos=["sintetico-formas"],
            parametros={
                "mode": _com_ajuda(
                    _parametro_enum("Modo", "Modo de recuperação", "contours", ["contours", "external", "internal", "hierarchical"]),
                    "Define quais fronteiras são devolvidas. External ignora furos; hierarchical preserva relações entre contornos.",
                    "Defines which boundaries are returned. External ignores holes; hierarchical preserves contour relations.",
                    "Define qué fronteras se devuelven. External ignora huecos; hierarchical conserva relaciones entre contornos.",
                )
            },
        ),
        executar=lambda img, p: (lambda payload: Saidas(Imagem=_data_url_png(draw_detected_contours_from_bytes(img, p["mode"])), Contornos=_contours_from_payload(payload), Medidas=_measure_map(payload)))(detect_contours_from_bytes(img, p["mode"])),
    ),
    "contornos-aproximar": TecnicaDef(
        manifesto=ManifestoPublico(
            id="contornos-aproximar",
            aba="contornos",
            familia="contornos",
            textos=_textos("Aproximação de contornos", "Transforma contornos detalhados em polígonos próximos, controlando o nível de simplificação pelo epsilon."),
            notacao=_notacao(
                latex="\\epsilon = \\rho\\,P,\\qquad C\\rightarrow \\tilde C",
                legenda_pt=[
                    "$P$: perímetro do contorno original.",
                    "$\\rho$: razão $\\text{epsilon\\_ratio}$ escolhida.",
                    "$\\tilde C$: polígono aproximado após simplificação.",
                ],
                legenda_en=[
                    "$P$: perimeter of the original contour.",
                    "$\\rho$: selected $\\text{epsilon\\_ratio}$ value.",
                    "$\\tilde C$: approximated polygon after simplification.",
                ],
                legenda_es=[
                    "$P$: perímetro del contorno original.",
                    "$\\rho$: razón $\\text{epsilon\\_ratio}$ elegida.",
                    "$\\tilde C$: polígono aproximado tras la simplificación.",
                ],
            ),
            referencias=REFS_CONTORNOS,
            no_pipeline=False,
            ordem=20,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Imagem, Tipo.Contornos, Tipo.Medidas],
            exemplos=["sintetico-formas"],
            parametros={
                "mode": _com_ajuda(
                    _parametro_enum("Modo", "Modo de recuperação", "contours", ["contours", "external", "internal", "hierarchical"]),
                    "Define quais fronteiras serão aproximadas. External processa somente os contornos externos.",
                    "Defines which boundaries will be approximated. External processes only outer contours.",
                    "Define qué fronteras se aproximarán. External procesa solo los contornos externos.",
                ),
                "epsilon_ratio": _com_ajuda(
                    _parametro_float("Epsilon", "Razão da aproximação", 0.02, 0.0001, 1.0, 0.001),
                    "É a tolerância relativa ao perímetro. Valores maiores removem mais vértices e simplificam a forma.",
                    "It is the tolerance relative to the perimeter. Larger values remove more vertices and simplify the shape.",
                    "Es la tolerancia relativa al perímetro. Valores mayores eliminan más vértices y simplifican la forma.",
                ),
            },
        ),
        executar=lambda img, p: (lambda payload: Saidas(Imagem=_data_url_png(draw_approximated_contours_from_bytes(img, p["mode"], p["epsilon_ratio"])), Contornos=_contours_from_payload(payload), Medidas=_measure_map(payload)))(approximate_contours_from_bytes(img, p["mode"], p["epsilon_ratio"])),
    ),
    "contornos-metricas": TecnicaDef(
        manifesto=ManifestoPublico(
            id="contornos-metricas",
            aba="contornos",
            familia="contornos",
            textos=_textos("Métricas de contornos", "Calcula área, perímetro, caixa envolvente, centróide e outras medidas geométricas de cada contorno."),
            notacao=_notacao(
                latex="A=\\sum_{(x,y)\\in R}1,\\qquad P=\\sum_i\\|p_{i+1}-p_i\\|",
                legenda_pt=[
                    "$A$: área da região delimitada pelo contorno.",
                    "$P$: perímetro estimado pela soma dos segmentos da borda.",
                    "$R$: conjunto de pixels internos ao contorno.",
                ],
                legenda_en=[
                    "$A$: area of the region enclosed by the contour.",
                    "$P$: perimeter estimated by summing boundary segments.",
                    "$R$: set of pixels inside the contour.",
                ],
                legenda_es=[
                    "$A$: área de la región delimitada por el contorno.",
                    "$P$: perímetro estimado por la suma de segmentos de borde.",
                    "$R$: conjunto de píxeles internos al contorno.",
                ],
            ),
            referencias=REFS_CONTORNOS,
            no_pipeline=False,
            ordem=30,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Imagem, Tipo.Medidas],
            exemplos=["sintetico-formas"],
            parametros={
                "mode": _com_ajuda(
                    _parametro_enum("Modo", "Modo de recuperação", "contours", ["contours", "external", "internal", "hierarchical"]),
                    "Define quais fronteiras entram nas métricas. External mede apenas os contornos externos.",
                    "Defines which boundaries enter the measurements. External measures only outer contours.",
                    "Define qué fronteras entran en las métricas. External mide solo los contornos externos.",
                )
            },
        ),
        executar=lambda img, p: Saidas(
            Imagem=_data_url_png(draw_contour_metrics_from_bytes(img, p["mode"])),
            Medidas=_contour_metric_map(contour_metrics_from_bytes(img, p["mode"])),
        ),
    ),
    "segmentacao-limiar": TecnicaDef(
        manifesto=ManifestoPublico(
            id="segmentacao-limiar",
            aba="segmentacao",
            familia="segmentacao",
            textos=_textos("Segmentação por limiar", "Segmentação por limiar global e adaptativo."),
            notacao=_notacao(
                latex="M(x,y)=\\mathbb{1}[I(x,y)\\ge\\tau]",
                legenda_pt=[
                    "$\\tau$: limiar de decisão.",
                    "$\\mathbb{1}[\\cdot]$: função indicadora binária.",
                    "$M$: máscara de segmentação resultante.",
                ],
                legenda_en=[
                    "$\\tau$: decision threshold.",
                    "$\\mathbb{1}[\\cdot]$: binary indicator function.",
                    "$M$: resulting segmentation mask.",
                ],
                legenda_es=[
                    "$\\tau$: umbral de decisión.",
                    "$\\mathbb{1}[\\cdot]$: función indicadora binaria.",
                    "$M$: máscara de segmentación resultante.",
                ],
            ),
            referencias=REFS_SEGMENTACAO,
            no_pipeline=False,
            ordem=20,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Imagem],
            exemplos=["sintetico-formas"],
            parametros={
                "method": _com_ajuda(
                    _parametro_enum("Método", "Método de segmentação", "binary", ["binary", "binary_inverse", "otsu", "triangle", "adaptive_mean", "adaptive_gaussian"]),
                    "Escolha o cálculo do limiar. Otsu e Triangle estimam valores globais; os métodos adaptativos usam vizinhanças.",
                    "Choose how the threshold is calculated. Otsu and Triangle estimate global values; adaptive methods use neighborhoods.",
                    "Elija cómo se calcula el umbral. Otsu y Triangle estiman valores globales; los adaptativos usan vecindarios.",
                ),
                "threshold": _com_ajuda(
                    _parametro_float("Threshold", "Limiar", 127.0, 0.0, 255.0, 1.0),
                    "Separa objeto e fundo nos métodos manuais. Aumente para exigir intensidades mais claras.",
                    "Separates object and background in manual methods. Increase it to require brighter intensities.",
                    "Separa objeto y fondo en métodos manuales. Auméntelo para exigir intensidades más claras.",
                ),
                "max_value": _com_ajuda(
                    _parametro_float("Max value", "Valor máximo", 255.0, 0.0, 255.0, 1.0),
                    "É o valor da classe selecionada no resultado. Use 255 para uma máscara binária convencional.",
                    "It is the selected class value in the result. Use 255 for a conventional binary mask.",
                    "Es el valor de la clase seleccionada. Use 255 para una máscara binaria convencional.",
                ),
                "block_size": _com_ajuda(
                    _parametro_int("Block size", "Janela ímpar >= 3", 11, 3, 101),
                    "Define a escala local dos limiares adaptativos. Janelas pequenas seguem detalhes; grandes suportam iluminação gradual.",
                    "Sets the local scale of adaptive thresholds. Small windows follow detail; large windows handle gradual lighting.",
                    "Define la escala local de los umbrales adaptativos. Ventanas pequeñas siguen detalles; grandes manejan luz gradual.",
                ),
                "c": _com_ajuda(
                    _parametro_float("C", "Constante", 2.0, -255.0, 255.0, 0.1),
                    "Ajusta o limiar local após o cálculo da média. Valores maiores selecionam menos pixels.",
                    "Adjusts the local threshold after the mean is calculated. Larger values select fewer pixels.",
                    "Ajusta el umbral local tras calcular la media. Valores mayores seleccionan menos píxeles.",
                ),
            },
        ),
        executar=lambda img, p: Saidas(Imagem=_data_url_png(apply_threshold_segmentation_from_bytes(img, **p))),
    ),
    "segmentacao-watershed": TecnicaDef(
        manifesto=ManifestoPublico(
            id="segmentacao-watershed",
            aba="segmentacao",
            familia="segmentacao",
            textos=_textos("Watershed", "Segmentação por watershed."),
            notacao=_notacao(
                latex="\\nabla I\\ \\Rightarrow\\ \\text{bacias e divisores}",
                legenda_pt=[
                    "$\\nabla I$: relevo de gradiente da imagem.",
                    "Marcadores iniciam bacias que crescem até se encontrar.",
                    "As linhas de encontro definem as fronteiras segmentadas.",
                ],
                legenda_en=[
                    "$\\nabla I$: gradient landscape of the image.",
                    "Markers initialize basins that grow until they meet.",
                    "Meeting lines define the segmented boundaries.",
                ],
                legenda_es=[
                    "$\\nabla I$: relieve de gradiente de la imagen.",
                    "Los marcadores inician cuencas que crecen hasta encontrarse.",
                    "Las líneas de encuentro definen las fronteras segmentadas.",
                ],
            ),
            referencias=REFS_SEGMENTACAO,
            no_pipeline=False,
            ordem=30,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Imagem],
            exemplos=["sintetico-formas"],
            parametros={
                "marker_count": _com_ajuda(
                    _parametro_int("Marcadores", "Quantidade de marcadores", 3, 2, 10),
                    "Define o número mínimo de sementes iniciais. Aumente quando a imagem tem várias regiões de interesse.",
                    "Sets the minimum number of initial seeds. Increase it when the image has several regions of interest.",
                    "Define el número mínimo de semillas iniciales. Auméntelo si la imagen tiene varias regiones de interés.",
                ),
                "threshold": _com_ajuda(
                    _parametro_float("Threshold", "Limiar", 127.0, 0.0, 255.0, 1.0),
                    "Separa a região inicial usada pelo watershed. Ajuste conforme a iluminação e o contraste da imagem.",
                    "Separates the initial region used by watershed. Adjust it to the image lighting and contrast.",
                    "Separa la región inicial usada por watershed. Ajústelo según la iluminación y el contraste.",
                ),
                "kernel_size": _com_ajuda(
                    _parametro_int("Kernel", "Tamanho ímpar >= 3", 5, 3, 31),
                    "Suaviza a entrada antes de formar marcadores. Valores altos removem ruído, mas podem unir regiões próximas.",
                    "Smooths the input before building markers. Higher values remove noise but may join nearby regions.",
                    "Suaviza la entrada antes de crear marcadores. Valores altos eliminan ruido, pero pueden unir regiones cercanas.",
                ),
            },
        ),
        executar=lambda img, p: Saidas(Imagem=_data_url_png(apply_watershed_segmentation_from_bytes(img, **p))),
    ),
    "segmentacao-kmeans": TecnicaDef(
        manifesto=ManifestoPublico(
            id="segmentacao-kmeans",
            aba="segmentacao",
            familia="segmentacao",
            textos=_textos("K-means", "Segmentação por agrupamento."),
            notacao=_notacao(
                latex="\\min_{\\{\\mu_k\\}}\\sum_{k=1}^{K}\\sum_{x\\in C_k}\\|x-\\mu_k\\|^2",
                legenda_pt=[
                    "$K$: número de clusters.",
                    "$\\mu_k$: centróide do cluster $k$.",
                    "$C_k$: conjunto de pixels atribuídos ao cluster $k$.",
                ],
                legenda_en=[
                    "$K$: number of clusters.",
                    "$\\mu_k$: centroid of cluster $k$.",
                    "$C_k$: set of pixels assigned to cluster $k$.",
                ],
                legenda_es=[
                    "$K$: número de clústeres.",
                    "$\\mu_k$: centroide del clúster $k$.",
                    "$C_k$: conjunto de píxeles asignados al clúster $k$.",
                ],
            ),
            referencias=REFS_SEGMENTACAO,
            no_pipeline=False,
            ordem=40,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Imagem],
            exemplos=["sintetico-formas"],
            parametros={
                "n_clusters": _com_ajuda(
                    _parametro_int("Clusters", "Quantidade de clusters", 3, 2, 8),
                    "Define quantos grupos de cor serão formados. Mais grupos representam detalhes, mas tornam a segmentação menos compacta.",
                    "Sets how many color groups are formed. More groups represent detail but make segmentation less compact.",
                    "Define cuántos grupos de color se forman. Más grupos representan detalle, pero vuelven la segmentación menos compacta.",
                ),
                "max_iter": _parametro_int("Max iter", "Iterações máximas", 10, 1, 100),
                "attempts": _com_ajuda(
                    _parametro_int("Attempts", "Tentativas", 5, 1, 20),
                    "Repete o K-means com inicializações diferentes. Mais tentativas tendem a encontrar um agrupamento melhor.",
                    "Repeats K-means with different initializations. More attempts tend to find a better grouping.",
                    "Repite K-means con inicializaciones diferentes. Más intentos tienden a hallar un mejor agrupamiento.",
                ),
                "epsilon": _com_ajuda(
                    _parametro_float("Epsilon", "Critério de parada", 1.0, 0.1, 10.0, 0.1),
                    "Interrompe quando o deslocamento dos centróides fica menor que este valor. Valores pequenos podem exigir mais cálculo.",
                    "Stops when centroid movement is below this value. Smaller values may require more computation.",
                    "Detiene cuando el movimiento de centroides queda bajo este valor. Valores pequeños pueden exigir más cálculo.",
                ),
            },
        ),
        executar=lambda img, p: Saidas(Imagem=_data_url_png(apply_kmeans_segmentation_from_bytes(img, **p))),
    ),
    "segmentacao-grabcut": TecnicaDef(
        manifesto=ManifestoPublico(
            id="segmentacao-grabcut",
            aba="segmentacao",
            familia="segmentacao",
            textos=_textos("GrabCut", "GrabCut separa o objeto do fundo a partir de um retângulo inicial que deve cercar o objeto e incluir parte do fundo. Ajuste x, y, largura e altura para enquadrar o objeto inteiro, use Iterações de 1 a 10 e prefira fundos visualmente diferentes. Branco marca o objeto; preto, o fundo."),
            notacao=_notacao(
                latex="E(L,\\theta)=U(L,\\theta,Z)+V(L,Z)",
                legenda_pt=[
                    "$L$: rótulos de primeiro plano/fundo por pixel.",
                    "$U$: termo de dados (modelos de cor).",
                    "$V$: termo de suavidade entre vizinhos.",
                ],
                legenda_en=[
                    "$L$: foreground/background labels per pixel.",
                    "$U$: data term (color models).",
                    "$V$: smoothness term between neighbors.",
                ],
                legenda_es=[
                    "$L$: etiquetas de primer plano/fondo por píxel.",
                    "$U$: término de datos (modelos de color).",
                    "$V$: término de suavidad entre vecinos.",
                ],
            ),
            referencias=REFS_SEGMENTACAO,
            no_pipeline=False,
            ordem=50,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Mascara],
            exemplos=["sintetico-formas"],
            parametros={
                "iterations": _parametro_int("Iterações", "Iterações do GrabCut", 5, 1, 20),
                "rect_x": _com_ajuda(
                    _parametro_int("Rect x", "x do retângulo", 0, 0, None),
                    "Define a posição horizontal da região inicial. Deixe todos os valores do retângulo em zero para usar o centro.",
                    "Sets the initial region's horizontal position. Leave all rectangle values at zero to use the center.",
                    "Define la posición horizontal inicial. Deje todos los valores del rectángulo en cero para usar el centro.",
                ),
                "rect_y": _com_ajuda(
                    _parametro_int("Rect y", "y do retângulo", 0, 0, None),
                    "Define a posição vertical da região inicial. O retângulo deve conter o objeto de interesse.",
                    "Sets the initial region's vertical position. The rectangle should contain the object of interest.",
                    "Define la posición vertical inicial. El rectángulo debe contener el objeto de interés.",
                ),
                "rect_w": _com_ajuda(
                    _parametro_int("Rect w", "largura do retângulo", 0, 0, None),
                    "Define a largura da região inicial. Um retângulo muito amplo inclui mais fundo.",
                    "Sets the initial region width. A very wide rectangle includes more background.",
                    "Define el ancho de la región inicial. Un rectángulo muy ancho incluye más fondo.",
                ),
                "rect_h": _com_ajuda(
                    _parametro_int("Rect h", "altura do retângulo", 0, 0, None),
                    "Define a altura da região inicial. Um retângulo muito alto inclui mais fundo.",
                    "Sets the initial region height. A very tall rectangle includes more background.",
                    "Define el alto de la región inicial. Un rectángulo muy alto incluye más fondo.",
                ),
            },
        ),
        executar=lambda img, p: Saidas(Mascara=_data_url_png(apply_grabcut_segmentation_from_bytes(img, p["iterations"], _rect_or_none(p)))),
    ),
    "segmentacao-snakes": TecnicaDef(
        manifesto=ManifestoPublico(
            id="segmentacao-snakes",
            aba="segmentacao",
            familia="segmentacao",
            textos=_textos("Snakes", "Contorno ativo clássico."),
            notacao=_notacao(
                latex="E_{snake}=\\int (\\alpha\\|v'(s)\\|^2+\\beta\\|v''(s)\\|^2+E_{img}(v(s)))\\,ds",
                legenda_pt=[
                    "$v(s)$: curva paramétrica do contorno.",
                    "$\\alpha$ e $\\beta$: pesos de elasticidade e rigidez.",
                    "$E_{img}$: termo de atração às bordas da imagem.",
                ],
                legenda_en=[
                    "$v(s)$: contour parametric curve.",
                    "$\\alpha$ and $\\beta$: elasticity and rigidity weights.",
                    "$E_{img}$: attraction term to image edges.",
                ],
                legenda_es=[
                    "$v(s)$: curva paramétrica del contorno.",
                    "$\\alpha$ y $\\beta$: pesos de elasticidad y rigidez.",
                    "$E_{img}$: término de atracción a bordes de la imagen.",
                ],
            ),
            referencias=REFS_SEGMENTACAO,
            no_pipeline=False,
            ordem=60,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Mascara],
            exemplos=["sintetico-formas"],
            parametros={
                "iterations": _parametro_int("Iterações", "Número de iterações", 120, 10, 500),
                "points_count": _parametro_int("Pontos", "Pontos do contorno", 120, 20, 300),
                "smooth_sigma": _com_ajuda(
                    _parametro_float("Sigma", "Suavização", 1.2, 0.0, 10.0, 0.1),
                    "Suaviza a imagem antes de calcular a força externa. Aumente para reduzir atração por ruído.",
                    "Smooths the image before computing the external force. Increase it to reduce attraction from noise.",
                    "Suaviza la imagen antes de calcular la fuerza externa. Auméntelo para reducir atracción por ruido.",
                ),
                "alpha": _com_ajuda(
                    _parametro_float("Alpha", "Elasticidade", 0.1, 0.0, 2.0, 0.01),
                    "Resiste a estiramentos entre pontos do contorno. Valores altos deixam a curva mais estável.",
                    "Resists stretching between contour points. Higher values make the curve more stable.",
                    "Resiste estiramientos entre puntos del contorno. Valores altos vuelven la curva más estable.",
                ),
                "beta": _com_ajuda(
                    _parametro_float("Beta", "Rigidez", 0.2, 0.0, 2.0, 0.01),
                    "Resiste à curvatura brusca do contorno. Valores altos favorecem formas mais suaves.",
                    "Resists abrupt contour curvature. Higher values favor smoother shapes.",
                    "Resiste la curvatura brusca del contorno. Valores altos favorecen formas más suaves.",
                ),
                "edge_weight": _com_ajuda(
                    _parametro_float("Edge weight", "Peso da borda", 1.5, 0.0, 10.0, 0.01),
                    "Controla a atração do contorno às bordas. Valores altos também podem prender o contorno em ruído.",
                    "Controls contour attraction to edges. Higher values may also trap the contour in noise.",
                    "Controla la atracción del contorno hacia bordes. Valores altos también pueden atraparlo en ruido.",
                ),
                "step": _com_ajuda(
                    _parametro_float("Step", "Passo", 0.25, 0.01, 1.0, 0.01),
                    "Controla o movimento por iteração. Passos pequenos são mais estáveis; passos grandes podem oscilar.",
                    "Controls movement per iteration. Small steps are steadier; large steps may oscillate.",
                    "Controla el movimiento por iteración. Pasos pequeños son más estables; grandes pueden oscilar.",
                ),
                "init_cx": _com_ajuda(
                    _parametro_float("Centro x", "Centro inicial x", 0.0, 0.0, 200.0, 0.1),
                    "Posição inicial horizontal do círculo. Defina centro e raio juntos; use os três em zero para o centro padrão.",
                    "Initial horizontal circle position. Set center and radius together; use all three as zero for the default center.",
                    "Posición horizontal inicial del círculo. Defina centro y radio juntos; use los tres en cero para el centro predeterminado.",
                ),
                "init_cy": _com_ajuda(
                    _parametro_float("Centro y", "Centro inicial y", 0.0, 0.0, 200.0, 0.1),
                    "Posição inicial vertical do círculo. Defina centro e raio juntos; use os três em zero para o centro padrão.",
                    "Initial vertical circle position. Set center and radius together; use all three as zero for the default center.",
                    "Posición vertical inicial del círculo. Defina centro y radio juntos; use los tres en cero para el centro predeterminado.",
                ),
                "init_radius": _com_ajuda(
                    _parametro_float("Raio", "Raio inicial", 0.0, 0.0, 200.0, 0.1),
                    "Raio inicial em pixels. Defina centro e raio juntos; use os três em zero para 30% do menor lado.",
                    "Initial radius in pixels. Set center and radius together; use all three as zero for 30% of the shorter side.",
                    "Radio inicial en píxeles. Defina centro y radio juntos; use los tres en cero para 30% del lado menor.",
                ),
            },
        ),
        executar=lambda img, p: Saidas(Mascara=_data_url_png(apply_snakes_segmentation_from_bytes(image_bytes=img, **_snakes_params(p)))),
    ),
    "segmentacao-level-set": TecnicaDef(
        manifesto=ManifestoPublico(
            id="segmentacao-level-set",
            aba="segmentacao",
            familia="segmentacao",
            textos=_textos("Level set", "Segmentação por level set."),
            notacao=_notacao(
                latex="\\frac{\\partial\\phi}{\\partial t}=\\mu\\kappa\\|\\nabla\\phi\\|+\\lambda_{in}(I-c_{in})^2-\\lambda_{out}(I-c_{out})^2",
                legenda_pt=[
                    "$\\phi$: função level set cuja isolinha define o contorno.",
                    "$\\kappa$: curvatura local do contorno.",
                    "$c_{in}, c_{out}$: médias de intensidade dentro e fora da curva.",
                ],
                legenda_en=[
                    "$\\phi$: level-set function whose isoline defines the contour.",
                    "$\\kappa$: local contour curvature.",
                    "$c_{in}, c_{out}$: mean intensities inside and outside the curve.",
                ],
                legenda_es=[
                    "$\\phi$: función level set cuya isolínea define el contorno.",
                    "$\\kappa$: curvatura local del contorno.",
                    "$c_{in}, c_{out}$: medias de intensidad dentro y fuera de la curva.",
                ],
            ),
            referencias=REFS_SEGMENTACAO,
            no_pipeline=False,
            ordem=70,
            entradas={"imagem": Tipo.Imagem},
            saidas=[Tipo.Mascara],
            exemplos=["sintetico-formas"],
            parametros={
                "iterations": _parametro_int("Iterações", "Número de iterações", 180, 10, 600),
                "smooth_sigma": _com_ajuda(
                    _parametro_float("Sigma", "Suavização", 1.0, 0.0, 10.0, 0.1),
                    "Suaviza as diferenças internas de intensidade. Valores altos reduzem a sensibilidade ao ruído.",
                    "Smooths internal intensity differences. Higher values reduce sensitivity to noise.",
                    "Suaviza diferencias internas de intensidad. Valores altos reducen la sensibilidad al ruido.",
                ),
                "time_step": _com_ajuda(
                    _parametro_float("Time step", "Passo temporal", 0.2, 0.01, 1.0, 0.01),
                    "Controla a velocidade da evolução da curva. Passos maiores convergem rápido, mas podem ficar instáveis.",
                    "Controls curve evolution speed. Larger steps converge faster but may become unstable.",
                    "Controla la velocidad de evolución. Pasos mayores convergen rápido, pero pueden ser inestables.",
                ),
                "curvature_weight": _com_ajuda(
                    _parametro_float("Curvature", "Peso da curvatura", 0.25, 0.0, 2.0, 0.01),
                    "Penaliza irregularidades da fronteira. Valores altos favorecem contornos mais suaves.",
                    "Penalizes boundary irregularities. Higher values favor smoother contours.",
                    "Penaliza irregularidades del borde. Valores altos favorecen contornos más suaves.",
                ),
                "lambda_in": _com_ajuda(
                    _parametro_float("Lambda in", "Peso interno", 1.0, 0.0, 5.0, 0.01),
                    "Pondera o desvio às intensidades médias dentro da curva. Aumente para ajustar melhor o interior.",
                    "Weights deviation from mean intensity inside the curve. Increase it to fit the interior more strongly.",
                    "Pondera la desviación de la intensidad media interior. Auméntelo para ajustar mejor el interior.",
                ),
                "lambda_out": _com_ajuda(
                    _parametro_float("Lambda out", "Peso externo", 1.0, 0.0, 5.0, 0.01),
                    "Pondera o desvio às intensidades médias fora da curva. Aumente para ajustar melhor o fundo.",
                    "Weights deviation from mean intensity outside the curve. Increase it to fit the background more strongly.",
                    "Pondera la desviación de la intensidad media exterior. Auméntelo para ajustar mejor el fondo.",
                ),
                "init_cx": _com_ajuda(
                    _parametro_float("Centro x", "Centro inicial x", 0.0, 0.0, 200.0, 0.1),
                    "Posição inicial horizontal da função level set. Use centro e raio juntos; os três em zero ativam o padrão.",
                    "Initial horizontal level-set position. Set center and radius together; all three zero values activate the default.",
                    "Posición horizontal inicial de level set. Defina centro y radio juntos; tres ceros activan el valor predeterminado.",
                ),
                "init_cy": _com_ajuda(
                    _parametro_float("Centro y", "Centro inicial y", 0.0, 0.0, 200.0, 0.1),
                    "Posição inicial vertical da função level set. Use centro e raio juntos; os três em zero ativam o padrão.",
                    "Initial vertical level-set position. Set center and radius together; all three zero values activate the default.",
                    "Posición vertical inicial de level set. Defina centro y radio juntos; tres ceros activan el valor predeterminado.",
                ),
                "init_radius": _com_ajuda(
                    _parametro_float("Raio", "Raio inicial", 0.0, 0.0, 200.0, 0.1),
                    "Raio inicial em pixels. Use centro e raio juntos; os três em zero usam 25% do menor lado.",
                    "Initial radius in pixels. Set center and radius together; all three zero values use 25% of the shorter side.",
                    "Radio inicial en píxeles. Defina centro y radio juntos; tres ceros usan 25% del lado menor.",
                ),
            },
        ),
        executar=lambda img, p: Saidas(Mascara=_data_url_png(apply_level_set_segmentation_from_bytes(image_bytes=img, **_level_set_params(p)))),
    ),
}


def _rect_or_none(parametros: dict[str, Any]) -> tuple[int, int, int, int] | None:
    keys = ["rect_x", "rect_y", "rect_w", "rect_h"]
    values = [parametros.get(key) for key in keys]
    if all(value in (None, 0) for value in values):
        return None
    if any(value is None for value in values):
        raise FacadeAPIError(
            status_code=422,
            codigo=CodigoErro.PARAMETRO_INVALIDO,
            detalhes={"parametro": "rect", "mensagem": "rect_x, rect_y, rect_w e rect_h devem ser enviados juntos"},
        )
    return int(values[0]), int(values[1]), int(values[2]), int(values[3])


def _snakes_params(parametros: dict[str, Any]) -> dict[str, Any]:
    values = [parametros.get("init_cx"), parametros.get("init_cy"), parametros.get("init_radius")]
    init_circle: tuple[float, float, float] | None = None
    if not all(value in (None, 0, 0.0) for value in values):
        if any(value is None for value in values):
            raise FacadeAPIError(
                status_code=422,
                codigo=CodigoErro.PARAMETRO_INVALIDO,
                detalhes={"parametro": "init_circle", "mensagem": "init_cx, init_cy e init_radius devem ser enviados juntos"},
            )
        init_circle = (float(values[0]), float(values[1]), float(values[2]))

    return {
        "iterations": parametros["iterations"],
        "points_count": parametros["points_count"],
        "smooth_sigma": parametros["smooth_sigma"],
        "alpha": parametros["alpha"],
        "beta": parametros["beta"],
        "edge_weight": parametros["edge_weight"],
        "step": parametros["step"],
        "init_circle": init_circle,
    }


def _level_set_params(parametros: dict[str, Any]) -> dict[str, Any]:
    values = [parametros.get("init_cx"), parametros.get("init_cy"), parametros.get("init_radius")]
    init_circle: tuple[float, float, float] | None = None
    if not all(value in (None, 0, 0.0) for value in values):
        if any(value is None for value in values):
            raise FacadeAPIError(
                status_code=422,
                codigo=CodigoErro.PARAMETRO_INVALIDO,
                detalhes={"parametro": "init_circle", "mensagem": "init_cx, init_cy e init_radius devem ser enviados juntos"},
            )
        init_circle = (float(values[0]), float(values[1]), float(values[2]))

    return {
        "iterations": parametros["iterations"],
        "smooth_sigma": parametros["smooth_sigma"],
        "time_step": parametros["time_step"],
        "curvature_weight": parametros["curvature_weight"],
        "lambda_in": parametros["lambda_in"],
        "lambda_out": parametros["lambda_out"],
        "init_circle": init_circle,
    }


def _erro(status_code: int, codigo: CodigoErro, detalhes: dict[str, Any]) -> NoReturn:
    raise FacadeAPIError(status_code=status_code, codigo=codigo, detalhes=detalhes)


def _coerce_param(name: str, definition: Parametro, value: Any) -> int | float | str | bool | None:
    if value is None:
        return None

    if definition.tipo == "enum":
        if value not in (definition.opcoes or []):
            _erro(
                422,
                CodigoErro.PARAMETRO_INVALIDO,
                {
                    "parametro": name,
                    "valor": value,
                    "motivo": "opcao_invalida",
                    "opcoes": definition.opcoes,
                },
            )
        return str(value)

    if definition.tipo == "int":
        if isinstance(value, bool) or (
            isinstance(value, float) and not value.is_integer()
        ):
            _erro(422, CodigoErro.PARAMETRO_INVALIDO, {"parametro": name, "valor": value})
        try:
            coerced = int(value)
        except (TypeError, ValueError):
            _erro(422, CodigoErro.PARAMETRO_INVALIDO, {"parametro": name, "valor": value})
        if (definition.min is not None and coerced < definition.min) or (
            definition.max is not None and coerced > definition.max
        ):
            _erro(
                422,
                CodigoErro.PARAMETRO_INVALIDO,
                {
                    "parametro": name,
                    "valor": value,
                    "motivo": "fora_da_faixa",
                    "min": definition.min,
                    "max": definition.max,
                },
            )
        return coerced

    if definition.tipo == "float":
        try:
            coerced = float(value)
        except (TypeError, ValueError):
            _erro(422, CodigoErro.PARAMETRO_INVALIDO, {"parametro": name, "valor": value})
        if (definition.min is not None and coerced < definition.min) or (
            definition.max is not None and coerced > definition.max
        ):
            _erro(
                422,
                CodigoErro.PARAMETRO_INVALIDO,
                {
                    "parametro": name,
                    "valor": value,
                    "motivo": "fora_da_faixa",
                    "min": definition.min,
                    "max": definition.max,
                },
            )
        return coerced

    if definition.tipo == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.lower().strip()
            if normalized in {"true", "1"}:
                return True
            if normalized in {"false", "0"}:
                return False
        _erro(422, CodigoErro.PARAMETRO_INVALIDO, {"parametro": name, "valor": value})

    return value


def _merge_parametros(tecnica: TecnicaDef, parametros_json: dict[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(parametros_json.keys()) - set(tecnica.manifesto.parametros.keys()))
    if unknown:
        _erro(422, CodigoErro.PARAMETRO_INVALIDO, {"parametro": unknown[0], "mensagem": "parâmetro desconhecido"})

    resolved: dict[str, Any] = {}
    for name, definition in tecnica.manifesto.parametros.items():
        provided = parametros_json.get(name, definition.padrao)
        resolved[name] = _coerce_param(name, definition, provided)
    return resolved


def _asset_path_from_url(asset_url: str) -> Path:
    relative = asset_url.removeprefix("/api/v1/assets/")
    path = (ASSETS_DIR / relative).resolve()
    assets_root = ASSETS_DIR.resolve()
    if assets_root not in path.parents and path != assets_root:
        _erro(404, CodigoErro.ENTRADA_FALTANDO, {"asset": relative})
    if not path.exists() or not path.is_file():
        _erro(404, CodigoErro.ENTRADA_FALTANDO, {"asset": relative})
    return path


def _read_example_bytes(exemplo_id: str) -> bytes:
    exemplo = EXEMPLOS_MAP.get(exemplo_id)
    if exemplo is None:
        _erro(422, CodigoErro.PARAMETRO_INVALIDO, {"parametro": "exemplo", "valor": exemplo_id})
    asset_url = exemplo.arquivos.get("imagem")
    if not asset_url:
        _erro(422, CodigoErro.ENTRADA_FALTANDO, {"entrada": "imagem"})
    return _asset_path_from_url(asset_url).read_bytes()


async def _extract_image_bytes(
    tecnica: TecnicaDef,
    imagem: UploadFile | None,
    file: UploadFile | None,
    exemplo: str | None,
) -> tuple[bytes, str]:
    upload = imagem or file

    if upload is not None:
        if upload.content_type not in ALLOWED_CONTENT_TYPES:
            raise UnsupportedContentTypeError()
        image_bytes = await upload.read()
        if not image_bytes:
            raise EmptyFileError()
        if len(image_bytes) > 5 * 1024 * 1024:
            _erro(
                413,
                CodigoErro.ARQUIVO_GRANDE_DEMAIS,
                {"maximo_bytes": 5 * 1024 * 1024},
            )
        return image_bytes, "imagem"

    if isinstance(exemplo, str) and exemplo.strip():
        return _read_example_bytes(exemplo.strip()), "imagem"

    _erro(422, CodigoErro.ENTRADA_FALTANDO, {"entrada": "imagem"})


def _parse_parametros(raw: str | None) -> dict[str, Any]:
    if raw is None or raw.strip() == "":
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        _erro(422, CodigoErro.PARAMETRO_INVALIDO, {"parametro": "parametros", "erro": str(exc)})
    if not isinstance(payload, dict):
        _erro(422, CodigoErro.PARAMETRO_INVALIDO, {"parametro": "parametros", "erro": "JSON deve ser objeto"})
    return payload


def _build_input_info(image_bytes: bytes) -> InfoEntrada:
    image = decode_image(image_bytes)
    height, width = image.shape[:2]
    return InfoEntrada(original=(width, height), usada=(width, height), redimensionada=False)


_ensure_example_assets()


@router.get("/abas", response_model=list[Aba])
def listar_abas() -> list[Aba]:
    return sorted(ABAS, key=lambda aba: aba.ordem)


@router.get("/techniques", response_model=dict[str, list[ManifestoPublico]])
def listar_tecnicas() -> dict[str, list[ManifestoPublico]]:
    grouped: dict[str, list[ManifestoPublico]] = {aba.id: [] for aba in ABAS}
    for definition in TECNICAS.values():
        grouped.setdefault(definition.manifesto.aba, []).append(definition.manifesto)
    for key in grouped:
        grouped[key] = sorted(grouped[key], key=lambda item: item.ordem)
    return grouped


@router.get("/examples", response_model=list[Exemplo], responses={422: {"model": Erro}})
def listar_exemplos(aba: str | None = None) -> list[Exemplo]:
    if aba is None:
        return EXEMPLOS

    aba_ids = {item.id for item in ABAS}
    if aba not in aba_ids:
        _erro(422, CodigoErro.PARAMETRO_INVALIDO, {"parametro": "aba", "valor": aba})
    return [item for item in EXEMPLOS if aba in item.abas]


@router.get("/assets/{caminho:path}")
def obter_asset(caminho: str):
    target = (ASSETS_DIR / caminho).resolve()
    root = ASSETS_DIR.resolve()
    if root not in target.parents and target != root:
        _erro(404, CodigoErro.ENTRADA_FALTANDO, {"asset": caminho})
    if not target.exists() or not target.is_file():
        _erro(404, CodigoErro.ENTRADA_FALTANDO, {"asset": caminho})
    return FileResponse(target)


@router.post(
    "/techniques/{id}/run",
    response_model=RespostaExecucao,
    response_model_exclude_none=True,
    responses={
        404: {"model": Erro},
        413: {"model": Erro},
        415: {"model": Erro},
        422: {"model": Erro},
        500: {"model": Erro},
    },
)
async def executar_tecnica(
    id: str,
    imagem: UploadFile | None = File(default=None),
    file: UploadFile | None = File(default=None),
    exemplo: str | None = Form(default=None),
    detalhar: str = Form(default="false"),
    parametros: str | None = Form(default=None),
):
    tecnica = TECNICAS.get(id)
    if tecnica is None:
        _erro(404, CodigoErro.TECNICA_NAO_ENCONTRADA, {"tecnica": id})

    if detalhar not in {"true", "false"}:
        _erro(422, CodigoErro.PARAMETRO_INVALIDO, {"parametro": "detalhar", "valor": detalhar})

    start = time.perf_counter()
    try:
        image_bytes, entry_name = await _extract_image_bytes(tecnica, imagem, file, exemplo)
        parametros_json = _parse_parametros(parametros)
        parametros_resolvidos = _merge_parametros(tecnica, parametros_json)
        saidas = tecnica.executar(image_bytes, parametros_resolvidos)
        tempo_ms = int((time.perf_counter() - start) * 1000)
        return RespostaExecucao(
            tecnica=id,
            entradas={entry_name: _build_input_info(image_bytes)},
            saidas=saidas,
            codigo=codigo_python(id, parametros_resolvidos),
            tempo_ms=tempo_ms,
            avisos=[],
            etapas_internas=[] if detalhar == "true" else [],
        )
    except FacadeAPIError:
        raise
    except UnsupportedContentTypeError as exc:
        _erro(415, CodigoErro.TIPO_NAO_SUPORTADO, {"mensagem": str(exc)})
    except EmptyFileError as exc:
        _erro(422, CodigoErro.ENTRADA_FALTANDO, {"mensagem": str(exc), "entrada": "imagem"})
    except InvalidImageSizeError as exc:
        image = decode_image(image_bytes)
        height, width = image.shape[:2]
        if height < 50 or width < 50:
            _erro(
                422,
                CodigoErro.IMAGEM_PEQUENA_DEMAIS,
                {"mensagem": str(exc), "minimo": 50},
            )
        _erro(
            422,
            CodigoErro.PIXELS_DEMAIS,
            {"mensagem": str(exc), "max_px": 200, "largura": width, "altura": height},
        )
    except InvalidImageError as exc:
        _erro(422, CodigoErro.PARAMETRO_INVALIDO, {"mensagem": str(exc), "entrada": "imagem"})
    except ValueError as exc:
        _erro(422, CodigoErro.PARAMETRO_INVALIDO, {"mensagem": str(exc)})
    except Exception as exc:
        _erro(500, CodigoErro.ERRO_INTERNO, {"mensagem": str(exc)})

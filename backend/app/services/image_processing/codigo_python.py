from typing import Any


_CABECALHO = """import cv2
import numpy as np
from google.colab import files
from google.colab.patches import cv2_imshow

def mostrar(output):
    if output.ndim == 3 and output.shape[2] == 4:
        cv2_imshow(output[:, :, :3])
        cv2_imshow(output[:, :, 3])
    else:
        cv2_imshow(output)

uploaded = files.upload()
nome_arquivo = next(iter(uploaded))
dados = np.frombuffer(uploaded[nome_arquivo], dtype=np.uint8)
img = cv2.imdecode(dados, cv2.IMREAD_COLOR)
assert img is not None, "Não foi possível ler a imagem."
"""


def _mostrar_imagem() -> str:
    return "\nmostrar(output)\n"


def _fundamentos_metadata(_: dict[str, Any]) -> str:
    return """
height, width = img.shape[:2]
channels = img.shape[2] if len(img.shape) == 3 else 1
print({
    "width": width,
    "height": height,
    "channels": channels,
    "total_pixels": width * height,
})
"""


def _fundamentos_kernel(p: dict[str, Any]) -> str:
    return f"""
kernel_size = {p["kernel_size"]!r}
x = {p["x"]!r}
y = {p["y"]!r}
window = img[y:y + kernel_size, x:x + kernel_size]
print(window.tolist())
cv2_imshow(window)
"""


def _escolher(mapa: dict[str, str], chave: str, rotulo: str) -> str:
    trecho = mapa.get(chave)
    if trecho is None:
        raise ValueError(f"{rotulo} inválido para geração de código: {chave}")
    return trecho


def _canais_converter(p: dict[str, Any]) -> str:
    target = p["target"]
    corpo = _escolher(
        {
            "gray": "output = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)",
            "hsv": "output = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)",
            "hsl": "output = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)",
            "hsi": """
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
r, g, b = cv2.split(rgb)
intensity = (r + g + b) / 3.0
minimum = np.minimum(np.minimum(r, g), b)
saturation = np.where(intensity > 1e-6, 1.0 - minimum / np.maximum(intensity, 1e-6), 0.0)
denominator = np.sqrt((r - g) ** 2 + (r - b) * (g - b)) + 1e-8
theta = np.arccos(np.clip((0.5 * ((r - g) + (r - b))) / denominator, -1.0, 1.0))
hue = np.where(b <= g, theta, 2.0 * np.pi - theta)
output = np.dstack((
    np.clip(hue / (2.0 * np.pi) * 255.0, 0, 255),
    np.clip(saturation * 255.0, 0, 255),
    np.clip(intensity * 255.0, 0, 255),
)).astype(np.uint8)""",
            "ycbcr": """
y, cr, cb = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb))
output = cv2.merge((y, cb, cr))""",
            "cmyk": """
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
r, g, b = cv2.split(rgb)
k = 1.0 - np.maximum(np.maximum(r, g), b)
denominator = np.where(1.0 - k < 1e-6, 1.0, 1.0 - k)
c = np.where(1.0 - k < 1e-6, 0.0, (1.0 - r - k) / denominator)
m = np.where(1.0 - k < 1e-6, 0.0, (1.0 - g - k) / denominator)
y = np.where(1.0 - k < 1e-6, 0.0, (1.0 - b - k) / denominator)
output = np.clip(np.dstack((c, m, y, k)) * 255.0, 0, 255).astype(np.uint8)""",
        },
        target,
        "target",
    )
    return f"""
target = {target!r}
{corpo}
{_mostrar_imagem()}"""


def _canais_extrair(p: dict[str, Any]) -> str:
    channel_id = p["channel_id"]
    corpo = _escolher(
        {
            "r": "output = img[:, :, 2]",
            "g": "output = img[:, :, 1]",
            "b": "output = img[:, :, 0]",
            "h": "output = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 0]",
            "s": "output = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]",
            "v": "output = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]",
            "l": "output = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]",
            "a": "output = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 1]",
            "b_lab": "output = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 2]",
            "y": "output = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 0]",
            "cr": "output = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 1]",
            "cb": "output = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 2]",
        },
        channel_id,
        "channel_id",
    )
    return f"""
channel_id = {channel_id!r}
{corpo}
{_mostrar_imagem()}"""


def _filtros(p: dict[str, Any]) -> str:
    filter_id = p["filter_id"]
    kernel_size = p["kernel_size"]
    sigma = p["sigma"]
    sigma2 = p.get("sigma2", 2.4)
    amount = p["amount"]
    d = p["d"]
    sigma_color = p["sigma_color"]
    sigma_space = p["sigma_space"]
    gaussian_helper = f"""
def gaussian(source, deviation):
    if deviation == 0:
        return source.copy()
    return cv2.GaussianBlur(source, ({kernel_size!r}, {kernel_size!r}), deviation)
"""
    corpo = _escolher(
        {
            "mean": f"output = cv2.blur(img, ({kernel_size!r}, {kernel_size!r}))",
            "weighted_mean": (
                "output = img.copy()"
                if sigma == 0
                else f"""
vector = cv2.getGaussianKernel({kernel_size!r}, {sigma!r})
output = cv2.filter2D(img, -1, vector @ vector.T)"""
            ),
            "gaussian": gaussian_helper + f"output = gaussian(img, {sigma!r})",
            "laplacian": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
output = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_32F, ksize={kernel_size!r}))""",
            "sobel": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize={kernel_size!r})
dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize={kernel_size!r})
output = cv2.convertScaleAbs(cv2.magnitude(dx, dy))""",
            "scharr": """
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
dx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
dy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
output = cv2.convertScaleAbs(cv2.magnitude(dx, dy))""",
            "prewitt": """
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
dx = cv2.filter2D(gray, cv2.CV_32F, np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]]))
dy = cv2.filter2D(gray, cv2.CV_32F, np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]]))
output = cv2.convertScaleAbs(cv2.magnitude(dx, dy))""",
            "roberts": """
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
dx = cv2.filter2D(gray, cv2.CV_32F, np.array([[1, 0], [0, -1]]))
dy = cv2.filter2D(gray, cv2.CV_32F, np.array([[0, 1], [-1, 0]]))
output = cv2.convertScaleAbs(cv2.magnitude(dx, dy))""",
            "median": f"output = cv2.medianBlur(img, {kernel_size!r})",
            "max": f"""
kernel = np.ones(({kernel_size!r}, {kernel_size!r}), dtype=np.uint8)
output = cv2.dilate(img, kernel)""",
            "min": f"""
kernel = np.ones(({kernel_size!r}, {kernel_size!r}), dtype=np.uint8)
output = cv2.erode(img, kernel)""",
            "midpoint": f"""
kernel = np.ones(({kernel_size!r}, {kernel_size!r}), dtype=np.uint8)
maximum = cv2.dilate(img, kernel)
minimum = cv2.erode(img, kernel)
output = ((maximum.astype(np.float32) + minimum.astype(np.float32)) / 2.0).astype(np.uint8)""",
            "bilateral": f"output = cv2.bilateralFilter(img, {d!r}, {sigma_color!r}, {sigma_space!r})",
            "unsharp": gaussian_helper + f"""
blurred = gaussian(img, {sigma!r})
output = cv2.addWeighted(img, {1.0 + amount!r}, blurred, {-amount!r}, 0)""",
            "high_pass": gaussian_helper + f"output = cv2.absdiff(img, gaussian(img, {sigma!r}))",
            "low_pass": gaussian_helper + f"output = gaussian(img, {sigma!r})",
            "dog": gaussian_helper + f"""
a = gaussian(img.astype(np.float32), {sigma!r})
b = gaussian(img.astype(np.float32), {sigma2!r})
difference = np.abs(b - a)
output = cv2.normalize(difference, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)""",
            "log": gaussian_helper + f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
output = cv2.convertScaleAbs(
    cv2.Laplacian(gaussian(gray, {sigma!r}), cv2.CV_32F, ksize={kernel_size!r})
)""",
        },
        filter_id,
        "filter_id",
    )
    return f"""
filter_id = {filter_id!r}
{corpo}
{_mostrar_imagem()}"""


def _bordas_classicas(p: dict[str, Any]) -> str:
    filtros = dict(p)
    filtros.update(
        filter_id=p["method"],
        sigma=1.2,
        sigma2=2.4,
        amount=1.0,
        d=5,
        sigma_color=75.0,
        sigma_space=75.0,
    )
    return _filtros(filtros)


def _bordas_avancadas(p: dict[str, Any]) -> str:
    method = p["method"]
    kernel_size = p["kernel_size"]
    sigma = p["sigma"]
    sigma2 = p["sigma2"]
    threshold1 = p["threshold1"]
    threshold2 = p["threshold2"]
    corpo = _escolher(
        {
            "canny": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
output = cv2.Canny(blurred, {threshold1!r}, {threshold2!r})""",
            "log": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred = gray.copy() if {sigma!r} == 0 else cv2.GaussianBlur(
    gray, ({kernel_size!r}, {kernel_size!r}), {sigma!r}
)
output = cv2.convertScaleAbs(cv2.Laplacian(blurred, cv2.CV_32F, ksize={kernel_size!r}))""",
            "dog": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
a = gray.copy().astype(np.float32) if {sigma!r} == 0 else cv2.GaussianBlur(
    gray.astype(np.float32), ({kernel_size!r}, {kernel_size!r}), {sigma!r}
)
b = gray.copy().astype(np.float32) if {sigma2!r} == 0 else cv2.GaussianBlur(
    gray.astype(np.float32), ({kernel_size!r}, {kernel_size!r}), {sigma2!r}
)
output = cv2.convertScaleAbs(b - a)""",
            "zero_crossing": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred = gray.copy() if {sigma!r} == 0 else cv2.GaussianBlur(
    gray, ({kernel_size!r}, {kernel_size!r}), {sigma!r}
)
response = cv2.Laplacian(blurred, cv2.CV_32F, ksize={kernel_size!r})
padded = np.pad(response, 1, mode="edge")
center = padded[1:-1, 1:-1]
crossings = np.zeros(center.shape, dtype=bool)
for dy, dx in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
    neighbor = padded[1 + dy:1 + dy + center.shape[0], 1 + dx:1 + dx + center.shape[1]]
    crossings |= center * neighbor < 0
output = crossings.astype(np.uint8) * 255""",
        },
        method,
        "method",
    )
    return f"""
method = {method!r}
{corpo}
{_mostrar_imagem()}"""


def _limiar(p: dict[str, Any]) -> str:
    method = p["method"]
    threshold = p["threshold"]
    max_value = p["max_value"]
    block_size = p["block_size"]
    c = p["c"]
    corpo = _escolher(
        {
            "adaptive_mean": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
output = cv2.adaptiveThreshold(
    gray, {max_value!r}, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, {block_size!r}, {c!r}
)""",
            "adaptive_gaussian": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
output = cv2.adaptiveThreshold(
    gray, {max_value!r}, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, {block_size!r}, {c!r}
)""",
            "local": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
output = cv2.adaptiveThreshold(
    gray, {max_value!r}, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, {block_size!r}, {c!r}
)""",
            "simple": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, output = cv2.threshold(gray, {threshold!r}, {max_value!r}, cv2.THRESH_BINARY)""",
            "binary": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, output = cv2.threshold(gray, {threshold!r}, {max_value!r}, cv2.THRESH_BINARY)""",
            "binary_inverse": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, output = cv2.threshold(gray, {threshold!r}, {max_value!r}, cv2.THRESH_BINARY_INV)""",
            "trunc": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, output = cv2.threshold(gray, {threshold!r}, {max_value!r}, cv2.THRESH_TRUNC)""",
            "to_zero": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, output = cv2.threshold(gray, {threshold!r}, {max_value!r}, cv2.THRESH_TOZERO)""",
            "to_zero_inverse": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, output = cv2.threshold(gray, {threshold!r}, {max_value!r}, cv2.THRESH_TOZERO_INV)""",
            "otsu": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, output = cv2.threshold(gray, 0, {max_value!r}, cv2.THRESH_BINARY + cv2.THRESH_OTSU)""",
            "triangle": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, output = cv2.threshold(gray, 0, {max_value!r}, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)""",
        },
        method,
        "method",
    )
    return f"""
method = {method!r}
{corpo}
{_mostrar_imagem()}"""


def _histograma(p: dict[str, Any], tipo: str) -> str:
    if tipo == "intensidade":
        corpo = "series = {'Cinza': cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)}"
    elif tipo == "rgb":
        corpo = "series = {'R': img[:, :, 2], 'G': img[:, :, 1], 'B': img[:, :, 0]}"
    elif tipo == "hsv":
        corpo = """
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
series = {"H": hsv[:, :, 0], "S": hsv[:, :, 1], "V": hsv[:, :, 2]}
faixas = {"H": (0, 180), "S": (0, 256), "V": (0, 256)}"""
    elif tipo == "normalizado":
        corpo = """
series = {"Probabilidade": cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)}
normalizar = True"""
    elif tipo == "cumulativo":
        corpo = """
series = {"Cumulativo": cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)}
acumular = True"""
    else:
        corpo = f"""
channel_id = {p["channel_id"]!r}
if channel_id in {{"r", "g", "b"}}:
    matrix = img[:, :, {{"r": 2, "g": 1, "b": 0}}[channel_id]]
elif channel_id in {{"h", "s", "v"}}:
    matrix = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, {{"h": 0, "s": 1, "v": 2}}[channel_id]]
elif channel_id in {{"l", "a", "b_lab"}}:
    matrix = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, {{"l": 0, "a": 1, "b_lab": 2}}[channel_id]]
else:
    matrix = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, {{"y": 0, "cr": 1, "cb": 2}}[channel_id]]
series = {{channel_id: matrix}}"""
    if tipo == "hsv":
        faixa = 'faixas[nome]'
    else:
        faixa = "(0, 256)"
    return f"""
import matplotlib.pyplot as plt

bins = {p["bins"]!r}
normalizar = {tipo == "normalizado"!r}
acumular = {tipo == "cumulativo"!r}
{corpo}
for nome, matrix in series.items():
    counts, edges = np.histogram(matrix, bins=bins, range={faixa})
    if normalizar:
        counts = counts / max(counts.sum(), 1)
    if acumular:
        counts = np.cumsum(counts)
    plt.plot(edges[:-1], counts, label=nome)
plt.legend()
plt.xlabel("Intensidade")
plt.ylabel("Frequência")
plt.show()
"""


def _histograma_canal(p: dict[str, Any]) -> str:
    channel_id = p["channel_id"]
    serie = _escolher(
        {
            "r": "series = {'r': img[:, :, 2]}",
            "g": "series = {'g': img[:, :, 1]}",
            "b": "series = {'b': img[:, :, 0]}",
            "h": "series = {'h': cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 0]}",
            "s": "series = {'s': cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]}",
            "v": "series = {'v': cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]}",
            "l": "series = {'l': cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]}",
            "a": "series = {'a': cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 1]}",
            "b_lab": "series = {'b_lab': cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 2]}",
            "y": "series = {'y': cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 0]}",
            "cr": "series = {'cr': cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 1]}",
            "cb": "series = {'cb': cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 2]}",
        },
        channel_id,
        "channel_id",
    )
    faixa = "(0, 180)" if channel_id == "h" else "(0, 256)"
    return f"""
import matplotlib.pyplot as plt

bins = {p["bins"]!r}
channel_id = {channel_id!r}
{serie}
for nome, matrix in series.items():
    counts, edges = np.histogram(matrix, bins=bins, range={faixa})
    plt.plot(edges[:-1], counts, label=nome)
plt.legend()
plt.xlabel("Intensidade")
plt.ylabel("Frequência")
plt.show()
"""


def _histograma_2d(p: dict[str, Any]) -> str:
    return f"""
import matplotlib.pyplot as plt

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
hist = cv2.calcHist([hsv], [0, 1], None, [{p["h_bins"]!r}, {p["s_bins"]!r}], [0, 180, 0, 256])
plt.imshow(hist.T, origin="lower", aspect="auto", cmap="hot")
plt.xlabel("Matiz")
plt.ylabel("Saturação")
plt.colorbar()
plt.show()
"""


def _histograma_transformar(p: dict[str, Any]) -> str:
    transform_id = p["transform_id"]
    corpo = _escolher(
        {
            "equalization": """
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
output = cv2.equalizeHist(gray)""",
            "clahe": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
output = cv2.createCLAHE(
    clipLimit={p["clip_limit"]!r},
    tileGridSize=({p["tile_grid_size"]!r}, {p["tile_grid_size"]!r}),
).apply(gray)""",
            "histogram_stretching": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
low = np.percentile(gray, {p["lower_percentile"]!r})
high = np.percentile(gray, {p["upper_percentile"]!r})
output = gray.copy() if high <= low else np.clip(
    (gray.astype(np.float32) - low) * (255.0 / (high - low)), 0, 255
).astype(np.uint8)""",
            "contrast_stretching": """
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
output = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)""",
            "gamma": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
output = np.clip((gray.astype(np.float32) / 255.0) ** {p["gamma"]!r} * 255.0, 0, 255).astype(np.uint8)""",
            "log": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
scaled = {p["gain"]!r} * np.log1p(gray.astype(np.float32))
output = np.clip(scaled / np.log1p(255.0) * 255.0, 0, 255).astype(np.uint8)""",
            "power_law": f"""
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
output = np.clip((gray.astype(np.float32) / 255.0) ** {p["power"]!r} * 255.0, 0, 255).astype(np.uint8)""",
        },
        transform_id,
        "transform_id",
    )
    return f"""
transform_id = {transform_id!r}
{corpo}
{_mostrar_imagem()}"""


def _morfologia(p: dict[str, Any]) -> str:
    operation = p["operation"]
    shape = _escolher(
        {
            "rect": "cv2.MORPH_RECT",
            "ellipse": "cv2.MORPH_ELLIPSE",
            "cross": "cv2.MORPH_CROSS",
        },
        p["kernel_shape"],
        "kernel_shape",
    )
    kernel = f"cv2.getStructuringElement({shape}, ({p['kernel_size']!r}, {p['kernel_size']!r}))"
    iterations = p["iterations"]
    corpo = _escolher(
        {
            "erosion": f"""
kernel = {kernel}
output = cv2.erode(img, kernel, iterations={iterations!r})""",
            "dilation": f"""
kernel = {kernel}
output = cv2.dilate(img, kernel, iterations={iterations!r})""",
            "opening": f"""
kernel = {kernel}
output = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel, iterations={iterations!r})""",
            "closing": f"""
kernel = {kernel}
output = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations={iterations!r})""",
            "morphological_gradient": f"""
kernel = {kernel}
output = cv2.morphologyEx(img, cv2.MORPH_GRADIENT, kernel, iterations={iterations!r})""",
            "top_hat": f"""
kernel = {kernel}
output = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel, iterations={iterations!r})""",
            "black_hat": f"""
kernel = {kernel}
output = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, kernel, iterations={iterations!r})""",
        },
        operation,
        "operation",
    )
    return f"""
operation = {operation!r}
{corpo}
{_mostrar_imagem()}"""


def _transformacao(p: dict[str, Any]) -> str:
    transform_id = p["transform_id"]
    interpolation = _escolher(
        {
            "nearest": "cv2.INTER_NEAREST",
            "bilinear": "cv2.INTER_LINEAR",
            "bicubic": "cv2.INTER_CUBIC",
            "lanczos": "cv2.INTER_LANCZOS4",
        },
        p["interpolation"],
        "interpolation",
    )
    corpo = _escolher(
        {
            "translate": f"""
height, width = img.shape[:2]
matrix = np.float32([[1, 0, {p["tx"]!r}], [0, 1, {p["ty"]!r}]])
output = cv2.warpAffine(img, matrix, (width, height), flags={interpolation})""",
            "rotate": f"""
height, width = img.shape[:2]
matrix = cv2.getRotationMatrix2D((width / 2, height / 2), {p["angle"]!r}, 1.0)
output = cv2.warpAffine(img, matrix, (width, height), flags={interpolation})""",
            "scale": f"""
height, width = img.shape[:2]
sx, sy = {p["scale_x"]!r}, {p["scale_y"]!r}
matrix = np.float32([[sx, 0, (1 - sx) * width / 2], [0, sy, (1 - sy) * height / 2]])
output = cv2.warpAffine(img, matrix, (width, height), flags={interpolation})""",
            "reflect": f"""
axis = {{"x": 0, "y": 1, "both": -1}}[{p["reflect_axis"]!r}]
output = cv2.flip(img, axis)""",
            "shear": f"""
height, width = img.shape[:2]
matrix = np.float32([[1, {p["shear_x"]!r}, 0], [{p["shear_y"]!r}, 1, 0]])
output = cv2.warpAffine(img, matrix, (width, height), flags={interpolation})""",
            "affine": f"""
height, width = img.shape[:2]
matrix = np.float32([
    [{p["affine_a00"]!r}, {p["affine_a01"]!r}, {p["affine_a02"]!r}],
    [{p["affine_a10"]!r}, {p["affine_a11"]!r}, {p["affine_a12"]!r}],
])
output = cv2.warpAffine(img, matrix, (width, height), flags={interpolation})""",
            "perspective": f"""
height, width = img.shape[:2]
matrix = np.float32([
    [{p["perspective_p00"]!r}, {p["perspective_p01"]!r}, {p["perspective_p02"]!r}],
    [{p["perspective_p10"]!r}, {p["perspective_p11"]!r}, {p["perspective_p12"]!r}],
    [{p["perspective_p20"]!r}, {p["perspective_p21"]!r}, {p["perspective_p22"]!r}],
])
output = cv2.warpPerspective(img, matrix, (width, height), flags={interpolation})""",
        },
        transform_id,
        "transform_id",
    )
    return f"""
transform_id = {transform_id!r}
{corpo}
{_mostrar_imagem()}"""


def _contornos(p: dict[str, Any], operacao: str) -> str:
    if operacao == "aproximar":
        corpo = f"""
epsilon_ratio = {p["epsilon_ratio"]!r}
result = []
for index, contour in enumerate(contours):
    epsilon = epsilon_ratio * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    result.append({{"index": index, "epsilon": epsilon, "points": approx.reshape(-1, 2).tolist()}})
print(result)"""
    elif operacao == "metricas":
        corpo = """
metrics = []
for index, contour in enumerate(contours):
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    moments = cv2.moments(contour)
    centroid = {
        "x": moments["m10"] / moments["m00"] if moments["m00"] else None,
        "y": moments["m01"] / moments["m00"] if moments["m00"] else None,
    }
    metrics.append({"index": index, "area": area, "perimeter": perimeter, "centroid": centroid})
print(metrics)"""
    else:
        corpo = """
print([{"index": i, "points": c.reshape(-1, 2).tolist()} for i, c in enumerate(contours)])"""
    retrieval = _escolher(
        {
            "contours": "cv2.RETR_LIST",
            "external": "cv2.RETR_EXTERNAL",
            "internal": "cv2.RETR_CCOMP",
            "hierarchical": "cv2.RETR_TREE",
        },
        p["mode"],
        "mode",
    )
    filtrar_internos = """
contours = [c for i, c in enumerate(contours) if hierarchy is not None and hierarchy[0][i][3] != -1]
""" if p["mode"] == "internal" else ""
    return f"""
mode = {p["mode"]!r}
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
contours, hierarchy = cv2.findContours(binary, {retrieval}, cv2.CHAIN_APPROX_SIMPLE)
{filtrar_internos}
visualization = img.copy()
cv2.drawContours(visualization, contours, -1, (0, 255, 0), 2)
cv2_imshow(visualization)
{corpo}
"""


def _segmentacao_limiar(p: dict[str, Any]) -> str:
    return _limiar(p)


def _watershed(p: dict[str, Any]) -> str:
    return f"""
marker_count = {p["marker_count"]!r}
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, ({p["kernel_size"]!r}, {p["kernel_size"]!r}), 0)
_, binary = cv2.threshold(blurred, {p["threshold"]!r}, 255, cv2.THRESH_BINARY)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
_, sure_fg = cv2.threshold(distance, 0.35 * distance.max(), 255, 0)
sure_fg = np.uint8(sure_fg)
unknown = cv2.subtract(binary, sure_fg)
_, markers = cv2.connectedComponents(sure_fg)
markers = markers.astype(np.int32) + 1
markers[unknown == 255] = 0
if markers.max() < marker_count:
    seed_mask = np.zeros_like(gray, dtype=np.uint8)
    for index in range(marker_count):
        y = int((index + 0.5) * gray.shape[0] / marker_count)
        x = int((index + 0.5) * gray.shape[1] / marker_count)
        cv2.circle(seed_mask, (x, y), max(2, min(gray.shape) // 20), 255, -1)
    _, seed_markers = cv2.connectedComponents(seed_mask)
    markers = seed_markers.astype(np.int32) + 1
    markers[unknown == 255] = 0
cv2.watershed(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), markers)
normalized = markers - markers.min()
scale = max(1, markers.max() - markers.min())
output = np.uint8(np.clip(normalized / scale * 255, 0, 255))
{_mostrar_imagem()}"""


def _kmeans(p: dict[str, Any]) -> str:
    return f"""
pixels = img.reshape((-1, 3)).astype(np.float32)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, {p["max_iter"]!r}, {p["epsilon"]!r})
_, labels, _ = cv2.kmeans(
    pixels, {p["n_clusters"]!r}, None, criteria, {p["attempts"]!r}, cv2.KMEANS_PP_CENTERS
)
labels = labels.reshape(img.shape[:2])
output = np.uint8(labels / max(1, {p["n_clusters"]!r} - 1) * 255)
{_mostrar_imagem()}"""


def _grabcut(p: dict[str, Any]) -> str:
    x, y, w, h = (p[key] for key in ("rect_x", "rect_y", "rect_w", "rect_h"))
    custom = w > 0 and h > 0
    return f"""
height, width = img.shape[:2]
rect = {None if not custom else (x, y, w, h)!r}
if rect is None:
    padding = max(10, min(width, height) // 10)
    rect = (width // 4, height // 4, width - 2 * padding, height - 2 * padding)
mask = np.full((height, width), cv2.GC_BGD, dtype=np.uint8)
x, y, w, h = rect
mask[y:y + h, x:x + w] = cv2.GC_PR_FGD
cv2.grabCut(
    img, mask, rect, np.zeros((1, 65), np.float64),
    np.zeros((1, 65), np.float64), {p["iterations"]!r}, cv2.GC_INIT_WITH_RECT
)
output = np.where((mask == cv2.GC_BGD) | (mask == cv2.GC_PR_BGD), 0, 255).astype(np.uint8)
{_mostrar_imagem()}"""


def _snakes(p: dict[str, Any]) -> str:
    usar_padrao = all(p[name] == 0 for name in ("init_cx", "init_cy", "init_radius"))
    return f"""
height, width = img.shape[:2]
center_x = width / 2.0 if {usar_padrao!r} else {p["init_cx"]!r}
center_y = height / 2.0 if {usar_padrao!r} else {p["init_cy"]!r}
radius = 0.3 * min(width, height) if {usar_padrao!r} else {p["init_radius"]!r}
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
if {p["smooth_sigma"]!r} > 0:
    gray = cv2.GaussianBlur(gray, (0, 0), {p["smooth_sigma"]!r})
edges = cv2.Canny(gray, 50, 150)
distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
distance = cv2.normalize(distance, None, 0.0, 1.0, cv2.NORM_MINMAX)
potential = cv2.GaussianBlur(-distance, (0, 0), 1.0)
grad_y, grad_x = np.gradient(potential)
angles = np.linspace(0, 2.0 * np.pi, {p["points_count"]!r}, endpoint=False)
contour = np.stack(
    [center_x + radius * np.cos(angles), center_y + radius * np.sin(angles)], axis=1
).astype(np.float32)
for _ in range({p["iterations"]!r}):
    previous = np.roll(contour, 1, axis=0)
    next_points = np.roll(contour, -1, axis=0)
    previous2 = np.roll(contour, 2, axis=0)
    next2 = np.roll(contour, -2, axis=0)
    second = previous - 2.0 * contour + next_points
    fourth = previous2 - 4.0 * previous + 6.0 * contour - 4.0 * next_points + next2
    xs = np.clip(np.rint(contour[:, 0]).astype(np.int32), 0, width - 1)
    ys = np.clip(np.rint(contour[:, 1]).astype(np.int32), 0, height - 1)
    external = np.stack([grad_x[ys, xs], grad_y[ys, xs]], axis=1)
    contour += {p["step"]!r} * (
        {p["alpha"]!r} * second - {p["beta"]!r} * fourth + {p["edge_weight"]!r} * external
    )
    contour[:, 0] = np.clip(contour[:, 0], 0, width - 1)
    contour[:, 1] = np.clip(contour[:, 1], 0, height - 1)
output = np.zeros((height, width), dtype=np.uint8)
cv2.fillPoly(output, [np.rint(contour).astype(np.int32)], 255)
{_mostrar_imagem()}"""


def _level_set(p: dict[str, Any]) -> str:
    usar_padrao = all(p[name] == 0 for name in ("init_cx", "init_cy", "init_radius"))
    return f"""
height, width = img.shape[:2]
center_x = width / 2.0 if {usar_padrao!r} else {p["init_cx"]!r}
center_y = height / 2.0 if {usar_padrao!r} else {p["init_cy"]!r}
radius = 0.25 * min(width, height) if {usar_padrao!r} else {p["init_radius"]!r}
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
if {p["smooth_sigma"]!r} > 0:
    gray = cv2.GaussianBlur(gray, (0, 0), {p["smooth_sigma"]!r})
ys, xs = np.meshgrid(np.arange(width), np.arange(height))
phi = np.sqrt((ys - center_x) ** 2 + (xs - center_y) ** 2) - radius
for _ in range({p["iterations"]!r}):
    inside = phi <= 0
    outside = ~inside
    c_in = float(gray[inside].mean()) if inside.any() else float(gray.mean())
    c_out = float(gray[outside].mean()) if outside.any() else float(gray.mean())
    data = {p["lambda_in"]!r} * (gray - c_in) ** 2 - {p["lambda_out"]!r} * (gray - c_out) ** 2
    phi_y, phi_x = np.gradient(phi)
    norm = np.sqrt(phi_x ** 2 + phi_y ** 2) + 1e-8
    nx, ny = phi_x / norm, phi_y / norm
    curvature = np.gradient(nx, axis=1) + np.gradient(ny, axis=0)
    phi = np.clip(
        phi + {p["time_step"]!r} * (data + {p["curvature_weight"]!r} * curvature),
        -20.0,
        20.0,
    )
output = np.where(phi <= 0, 255, 0).astype(np.uint8)
output = cv2.morphologyEx(output, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
{_mostrar_imagem()}"""


_GERADORES = {
    "fundamentos-metadata": _fundamentos_metadata,
    "fundamentos-kernel-window": _fundamentos_kernel,
    "canais-converter": _canais_converter,
    "canais-extrair": _canais_extrair,
    "filtros-aplicar": _filtros,
    "bordas-classicas": _bordas_classicas,
    "bordas-avancadas": _bordas_avancadas,
    "limiarizacao-aplicar": _limiar,
    "histograma-intensidade": lambda p: _histograma(p, "intensidade"),
    "histograma-rgb": lambda p: _histograma(p, "rgb"),
    "histograma-canal": _histograma_canal,
    "histograma-normalizado": lambda p: _histograma(p, "normalizado"),
    "histograma-cumulativo": lambda p: _histograma(p, "cumulativo"),
    "histograma-hsv": lambda p: _histograma(p, "hsv"),
    "histograma-2d": _histograma_2d,
    "histograma-transformar": _histograma_transformar,
    "morfologia-aplicar": _morfologia,
    "transformacao-geometrica": _transformacao,
    "contornos-detectar": lambda p: _contornos(p, "detectar"),
    "contornos-aproximar": lambda p: _contornos(p, "aproximar"),
    "contornos-metricas": lambda p: _contornos(p, "metricas"),
    "segmentacao-limiar": _segmentacao_limiar,
    "segmentacao-watershed": _watershed,
    "segmentacao-kmeans": _kmeans,
    "segmentacao-grabcut": _grabcut,
    "segmentacao-snakes": _snakes,
    "segmentacao-level-set": _level_set,
}


def codigo_python(tecnica: str, parametros: dict[str, Any]) -> str:
    gerador = _GERADORES.get(tecnica)
    if gerador is None:
        raise ValueError(f"Código equivalente não definido para {tecnica}")
    return (_CABECALHO + gerador(parametros)).strip() + "\n"

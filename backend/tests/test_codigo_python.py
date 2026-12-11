from app.services.image_processing.codigo_python import codigo_python


def _assert_codigo_atomico(
    tecnica: str,
    parametros: dict[str, object],
    obrigatorios: list[str],
    proibidos: list[str],
) -> None:
    codigo = codigo_python(tecnica, parametros)
    compile(codigo, f"<{tecnica}>", "exec")
    for trecho in obrigatorios:
        assert trecho in codigo
    for trecho in proibidos:
        assert trecho not in codigo


def test_codigo_atomico_em_todas_as_abas_pdi() -> None:
    casos = [
        (
            "fundamentos-kernel-window",
            {"kernel_size": 3, "x": 1, "y": 2},
            ["window = img[y:y + kernel_size, x:x + kernel_size]"],
            ['if mode == "full"', "if mode =="],
        ),
        (
            "canais-converter",
            {"target": "gray"},
            ["target = 'gray'", "cv2.COLOR_BGR2GRAY"],
            ["if target ==", "cv2.COLOR_BGR2HSV", "target == 'hsi'"],
        ),
        (
            "canais-extrair",
            {"channel_id": "cb"},
            ["channel_id = 'cb'", "cv2.COLOR_BGR2YCrCb"],
            ["if channel_id in", "cv2.COLOR_BGR2HSV", "cv2.COLOR_BGR2LAB"],
        ),
        (
            "filtros-aplicar",
            {
                "filter_id": "gaussian",
                "kernel_size": 5,
                "sigma": 1.2,
                "sigma2": 2.4,
                "amount": 1.0,
                "d": 5,
                "sigma_color": 75.0,
                "sigma_space": 75.0,
            },
            ["filter_id = 'gaussian'", "output = gaussian(img, 1.2)"],
            ["if filter_id", "filter_id == 'sobel'", "filter_id == 'median'"],
        ),
        (
            "bordas-avancadas",
            {
                "method": "canny",
                "kernel_size": 3,
                "sigma": 1.0,
                "sigma2": 2.0,
                "threshold1": 40.0,
                "threshold2": 120.0,
            },
            ["method = 'canny'", "output = cv2.Canny(blurred, 40.0, 120.0)"],
            ["if method ==", "zero_crossing", "cv2.Laplacian(blurred, cv2.CV_32F"],
        ),
        (
            "limiarizacao-aplicar",
            {"method": "otsu", "threshold": 127.0, "max_value": 255.0, "block_size": 11, "c": 2.0},
            ["method = 'otsu'", "cv2.THRESH_BINARY + cv2.THRESH_OTSU"],
            ["if method in", "adaptiveThreshold", "tipos = {"],
        ),
        (
            "histograma-transformar",
            {
                "transform_id": "gamma",
                "gamma": 0.8,
                "power": 1.5,
                "gain": 1.2,
                "clip_limit": 2.0,
                "tile_grid_size": 8,
                "lower_percentile": 2.0,
                "upper_percentile": 98.0,
            },
            ["transform_id = 'gamma'", "** 0.8 * 255.0"],
            ["if transform_id ==", "createCLAHE", "equalizeHist"],
        ),
        (
            "morfologia-aplicar",
            {"operation": "erosion", "kernel_size": 3, "kernel_shape": "rect", "iterations": 2},
            ["operation = 'erosion'", "cv2.erode(img, kernel, iterations=2)"],
            ["if operation ==", "cv2.MORPH_BLACKHAT", "cv2.dilate("],
        ),
        (
            "transformacao-geometrica",
            {
                "transform_id": "rotate",
                "interpolation": "bilinear",
                "tx": 0.0,
                "ty": 0.0,
                "angle": 35.0,
                "scale_x": 1.0,
                "scale_y": 1.0,
                "reflect_axis": "x",
                "shear_x": 0.0,
                "shear_y": 0.0,
                "affine_a00": 1.0,
                "affine_a01": 0.0,
                "affine_a02": 0.0,
                "affine_a10": 0.0,
                "affine_a11": 1.0,
                "affine_a12": 0.0,
                "perspective_p00": 1.0,
                "perspective_p01": 0.0,
                "perspective_p02": 0.0,
                "perspective_p10": 0.0,
                "perspective_p11": 1.0,
                "perspective_p12": 0.0,
                "perspective_p20": 0.0,
                "perspective_p21": 0.0,
                "perspective_p22": 1.0,
            },
            ["transform_id = 'rotate'", "cv2.getRotationMatrix2D"],
            ["if transform_id ==", "warpPerspective", "cv2.flip("],
        ),
        (
            "contornos-detectar",
            {"mode": "external"},
            ["mode = 'external'", "cv2.RETR_EXTERNAL"],
            ["if mode == 'internal'", "cv2.RETR_TREE", "mode == 'internal'"],
        ),
        (
            "segmentacao-limiar",
            {
                "method": "adaptive_gaussian",
                "threshold": 127.0,
                "max_value": 255.0,
                "block_size": 11,
                "c": 1.5,
            },
            ["method = 'adaptive_gaussian'", "cv2.ADAPTIVE_THRESH_GAUSSIAN_C"],
            ["if method in", "cv2.THRESH_OTSU", "tipos = {"],
        ),
    ]

    for tecnica, parametros, obrigatorios, proibidos in casos:
        _assert_codigo_atomico(tecnica, parametros, obrigatorios, proibidos)


def test_codigo_gerado_preserva_parametros_de_alta_prioridade() -> None:
    cb = codigo_python("canais-extrair", {"channel_id": "cb"})
    cr = codigo_python("canais-extrair", {"channel_id": "cr"})
    assert "COLOR_BGR2YCrCb)[:, :, 2]" in cb
    assert "COLOR_BGR2YCrCb)[:, :, 1]" in cr

    hue = codigo_python("histograma-canal", {"channel_id": "h", "bins": 64})
    assert "range=(0, 180)" in hue
    hsv = codigo_python("histograma-hsv", {"bins": 64})
    assert 'faixas = {"H": (0, 180), "S": (0, 256), "V": (0, 256)}' in hsv

    watershed = codigo_python(
        "segmentacao-watershed",
        {"marker_count": 5, "kernel_size": 5, "threshold": 127.0},
    )
    assert "if markers.max() < marker_count:" in watershed
    assert "for index in range(marker_count):" in watershed

    parametros = {
        "iterations": 120,
        "points_count": 120,
        "smooth_sigma": 1.2,
        "alpha": 0.1,
        "beta": 0.2,
        "edge_weight": 1.5,
        "step": 0.25,
        "init_cx": 0.0,
        "init_cy": 10.0,
        "init_radius": 0.0,
    }
    snakes = codigo_python("segmentacao-snakes", parametros)
    assert "if False else 0.0" in snakes
    assert "if False else 10.0" in snakes
    assert "if False else 0.0" in snakes

    level_set = codigo_python(
        "segmentacao-level-set",
        {
            "iterations": 180,
            "smooth_sigma": 1.0,
            "time_step": 0.2,
            "curvature_weight": 0.25,
            "lambda_in": 1.0,
            "lambda_out": 1.0,
            "init_cx": 0.0,
            "init_cy": 10.0,
            "init_radius": 0.0,
        },
    )
    assert "if False else 0.0" in level_set
    assert "if False else 10.0" in level_set

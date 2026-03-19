"""
Módulo de predição de saliência visual (atenção).

Abordagem inspirada em modelos de eye-tracking:
- Detecta regiões semânticas (texto, faces, objetos)
- Gera blobs gaussianos focais (como fixações oculares reais)
- Pesa por hierarquia visual (texto grande > texto pequeno)
- Produz resultado similar a dados reais de eye-tracking
"""

import cv2
import numpy as np


def compute_saliency(image: np.ndarray) -> np.ndarray:
    """
    Calcula o mapa de saliência de uma imagem simulando eye-tracking.

    Args:
        image: Imagem BGR (formato OpenCV), shape (H, W, 3)

    Returns:
        Mapa de saliência normalizado [0, 1], shape (H, W)
    """
    h, w = image.shape[:2]

    # Canais de atenção
    text_sal = _text_hierarchy(image)       # Texto com peso por tamanho
    face_sal = _face_map(image)             # Faces e olhos
    object_sal = _object_regions(image)     # Regiões de objetos/produto
    center_bias = _center_bias(h, w)        # Bias natural do olhar
    contrast_sal = _focal_contrast(image)   # Contraste focal (não bordas)

    # Pesos calibrados para simular eye-tracking
    combined = (
        0.35 * text_sal +       # Texto é o maior atrator em anúncios
        0.25 * face_sal +       # Faces são muito fortes
        0.15 * object_sal +     # Objetos/produtos
        0.10 * center_bias +    # Tendência natural
        0.15 * contrast_sal     # Áreas de alto contraste focal
    )

    # Suavização FORTE para criar blobs focais (como fixações oculares)
    # Eye-tracking real mostra blobs grandes e suaves, não bordas
    blur_sigma = max(h, w) * 0.04
    kernel_size = int(blur_sigma * 6) | 1  # Garantir ímpar
    kernel_size = max(kernel_size, 3)
    combined = cv2.GaussianBlur(combined, (kernel_size, kernel_size), blur_sigma)

    # Aplicar power law para aumentar contraste entre áreas quentes e frias
    # Isso simula a distribuição real de fixações (poucas áreas muito quentes)
    combined = _normalize(combined)
    combined = np.power(combined, 1.5)

    # Normalizar final
    combined = _normalize(combined)

    return combined.astype(np.float32)


def _text_hierarchy(image: np.ndarray) -> np.ndarray:
    """
    Detecta texto e pesa pela ÁREA/TAMANHO da região.
    Texto grande (headlines) recebe MUITO mais atenção que texto pequeno.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = image.shape[:2]
    text_map = np.zeros((h, w), dtype=np.float32)

    # MSER para detectar regiões de texto (melhor que Sobel para texto real)
    mser = cv2.MSER_create()
    mser.setMinArea(50)
    mser.setMaxArea(int(h * w * 0.3))
    regions, _ = mser.detectRegions(gray)

    # Também detectar em negativo (texto claro em fundo escuro)
    regions_inv, _ = mser.detectRegions(255 - gray)
    all_regions = list(regions) + list(regions_inv)

    if not all_regions:
        # Fallback: usar gradiente morfológico
        return _text_fallback(image)

    # Agrupar regiões próximas em blocos de texto usando contornos
    text_blocks = _group_text_regions(all_regions, h, w)

    # Para cada bloco, criar blob gaussiano com peso proporcional à área
    image_area = h * w
    for (x, y, bw, bh) in text_blocks:
        block_area = bw * bh
        # Peso proporcional à área relativa (texto grande = mais atenção)
        relative_size = block_area / image_area
        weight = min(1.0, relative_size * 15)  # Escalar para [0, 1]
        weight = max(0.15, weight)  # Mínimo para texto pequeno

        # Blob gaussiano centrado no bloco
        cx, cy = x + bw // 2, y + bh // 2
        sigma = max(bw, bh) * 0.6
        blob = _gaussian_blob(h, w, cx, cy, sigma)
        text_map = np.maximum(text_map, blob * weight)

    return _normalize(text_map)


def _group_text_regions(regions, h, w):
    """Agrupa regiões MSER em blocos de texto usando bounding boxes."""
    if not regions:
        return []

    # Criar máscara de todas as regiões
    mask = np.zeros((h, w), dtype=np.uint8)
    for region in regions:
        hull = cv2.convexHull(region)
        cv2.fillConvexPoly(mask, hull, 255)

    # Dilatar para conectar caracteres próximos
    dilate_x = max(w // 40, 5)
    dilate_y = max(h // 80, 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_x, dilate_y))
    dilated = cv2.dilate(mask, kernel, iterations=2)

    # Encontrar contornos dos blocos
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    blocks = []
    min_block_area = h * w * 0.001  # Ignorar blocos muito pequenos
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw * bh > min_block_area:
            blocks.append((x, y, bw, bh))

    return blocks


def _text_fallback(image: np.ndarray) -> np.ndarray:
    """Fallback para detecção de texto quando MSER não encontra regiões."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = image.shape[:2]

    # Usar gradiente morfológico (black hat + top hat)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    text_evidence = cv2.add(blackhat, tophat)

    # Threshold e agrupar
    _, binary = cv2.threshold(text_evidence, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Dilatar para blocos
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 20, 5), max(h // 40, 3)))
    dilated = cv2.dilate(binary, dilate_kernel, iterations=3)

    # Encontrar contornos e criar blobs
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    text_map = np.zeros((h, w), dtype=np.float32)
    image_area = h * w

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        block_area = bw * bh
        if block_area < image_area * 0.001:
            continue
        relative_size = block_area / image_area
        weight = min(1.0, relative_size * 15)
        weight = max(0.15, weight)
        cx, cy = x + bw // 2, y + bh // 2
        sigma = max(bw, bh) * 0.6
        blob = _gaussian_blob(h, w, cx, cy, sigma)
        text_map = np.maximum(text_map, blob * weight)

    return _normalize(text_map)


def _face_map(image: np.ndarray) -> np.ndarray:
    """Detecta faces e cria blobs gaussianos focais."""
    h, w = image.shape[:2]
    face_map = np.zeros((h, w), dtype=np.float32)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))

    if len(faces) == 0:
        profile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_profileface.xml'
        )
        faces = profile_cascade.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))

    for (x, y, fw, fh) in faces:
        cx, cy = x + fw // 2, y + fh // 2
        sigma = max(fw, fh) * 0.8
        blob = _gaussian_blob(h, w, cx, cy, sigma)
        face_map = np.maximum(face_map, blob)

    # Olhos (se encontrar faces)
    if len(faces) > 0:
        eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        eyes = eye_cascade.detectMultiScale(gray, 1.1, 5, minSize=(20, 20))
        for (x, y, ew, eh) in eyes[:6]:
            cx, cy = x + ew // 2, y + eh // 2
            sigma = max(ew, eh) * 1.5
            blob = _gaussian_blob(h, w, cx, cy, sigma)
            face_map = np.maximum(face_map, blob * 0.8)

    return _normalize(face_map)


def _object_regions(image: np.ndarray) -> np.ndarray:
    """
    Detecta regiões de objetos/produto usando segmentação por cor.
    Objetos se destacam do fundo por diferença de cor.
    """
    h, w = image.shape[:2]
    object_map = np.zeros((h, w), dtype=np.float32)

    # Converter para LAB para melhor segmentação de cor
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Calcular distância de cada pixel para o fundo estimado
    # O fundo é estimado como a cor dominante nas bordas da imagem
    border_pixels = np.concatenate([
        lab[0, :, :],           # top
        lab[-1, :, :],          # bottom
        lab[:, 0, :],           # left
        lab[:, -1, :],          # right
    ])
    bg_mean = border_pixels.mean(axis=0)

    # Distância de cada pixel para o fundo
    diff = np.sqrt(np.sum((lab - bg_mean) ** 2, axis=2))
    diff = _normalize(diff)

    # Threshold para segmentar objetos do fundo
    _, fg_mask = cv2.threshold(
        (diff * 255).astype(np.uint8), 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Limpar ruído e encontrar contornos de objetos
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    image_area = h * w
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < image_area * 0.005:  # Ignorar muito pequeno
            continue
        if area > image_area * 0.8:  # Ignorar fundo inteiro
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        cx, cy = x + bw // 2, y + bh // 2
        sigma = max(bw, bh) * 0.5
        weight = min(1.0, (area / image_area) * 8)
        blob = _gaussian_blob(h, w, cx, cy, sigma)
        object_map = np.maximum(object_map, blob * weight)

    return _normalize(object_map)


def _focal_contrast(image: np.ndarray) -> np.ndarray:
    """
    Contraste focal: detecta ÁREAS de alto contraste (não bordas individuais).
    Usa abordagem de frequência: regiões com alta variância local.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = image.shape[:2]

    # Calcular variância local (janela grande para capturar regiões, não pixels)
    window_size = max(h, w) // 10
    if window_size % 2 == 0:
        window_size += 1
    window_size = max(window_size, 5)

    local_mean = cv2.GaussianBlur(gray, (window_size, window_size), 0)
    local_sq_mean = cv2.GaussianBlur(gray ** 2, (window_size, window_size), 0)
    local_variance = local_sq_mean - local_mean ** 2
    local_variance = np.maximum(local_variance, 0)
    local_std = np.sqrt(local_variance)

    # Suavizar bastante para criar regiões focais
    blur_sigma = max(h, w) * 0.03
    k = int(blur_sigma * 6) | 1
    k = max(k, 3)
    focal = cv2.GaussianBlur(local_std, (k, k), blur_sigma)

    return _normalize(focal)


def _center_bias(h: int, w: int) -> np.ndarray:
    """
    Bias do centro ligeiramente deslocado para cima.
    Estudos de eye-tracking mostram que o olhar tende ao terço superior-central.
    """
    # Centro ligeiramente acima do meio (1/3 superior)
    cy = h * 0.40
    cx = w / 2
    sigma_y, sigma_x = h * 0.35, w * 0.35
    y_grid, x_grid = np.ogrid[:h, :w]
    bias = np.exp(
        -((x_grid - cx) ** 2 / (2 * sigma_x ** 2) +
          (y_grid - cy) ** 2 / (2 * sigma_y ** 2))
    )
    return bias.astype(np.float32)


def _gaussian_blob(h: int, w: int, cx: float, cy: float, sigma: float) -> np.ndarray:
    """Cria um blob gaussiano 2D centrado em (cx, cy)."""
    sigma = max(sigma, 1.0)
    y_grid, x_grid = np.ogrid[:h, :w]
    dist_sq = (x_grid - cx) ** 2 + (y_grid - cy) ** 2
    blob = np.exp(-dist_sq / (2 * sigma ** 2))
    return blob.astype(np.float32)


def _normalize(arr: np.ndarray) -> np.ndarray:
    """Normaliza array para [0, 1]."""
    min_val, max_val = arr.min(), arr.max()
    if max_val - min_val > 0:
        return ((arr - min_val) / (max_val - min_val)).astype(np.float32)
    return np.zeros_like(arr, dtype=np.float32)

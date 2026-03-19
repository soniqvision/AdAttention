"""
Heatmap overlay generation module.
Converts saliency maps into colored visual overlays (cold -> hot).
"""

import cv2
import numpy as np


def generate_heatmap_overlay(
    image: np.ndarray,
    saliency_map: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Generate heatmap overlay on the original image."""
    h, w = image.shape[:2]
    if saliency_map.shape != (h, w):
        saliency_map = cv2.resize(saliency_map, (w, h))

    saliency_uint8 = (saliency_map * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(saliency_uint8, colormap)
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)

    return overlay


def generate_heatmap_annotated(
    image: np.ndarray,
    saliency_map: np.ndarray,
    alpha: float = 0.5,
    grid_rows: int = 3,
    grid_cols: int = 3,
) -> np.ndarray:
    """
    Generate heatmap overlay with attention percentage annotations per region.

    Divides the image into a grid and labels each cell with its share
    of total attention (sum of saliency in that cell / total saliency).
    """
    h, w = image.shape[:2]
    if saliency_map.shape != (h, w):
        saliency_map = cv2.resize(saliency_map, (w, h))

    # Base overlay
    overlay = generate_heatmap_overlay(image, saliency_map, alpha)

    total_saliency = saliency_map.sum()
    if total_saliency < 1e-6:
        return overlay

    cell_h = h // grid_rows
    cell_w = w // grid_cols

    # Font sizing relative to image
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, min(w, h) / 600)
    thickness = max(1, int(font_scale * 2))

    for row in range(grid_rows):
        for col in range(grid_cols):
            y1 = row * cell_h
            y2 = (row + 1) * cell_h if row < grid_rows - 1 else h
            x1 = col * cell_w
            x2 = (col + 1) * cell_w if col < grid_cols - 1 else w

            # Calculate attention percentage for this cell
            cell_saliency = saliency_map[y1:y2, x1:x2].sum()
            pct = (cell_saliency / total_saliency) * 100

            # Draw grid lines (subtle)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), 1)

            # Label text
            label = f"{pct:.0f}%"
            text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
            tx = x1 + (x2 - x1 - text_size[0]) // 2
            ty = y1 + (y2 - y1 + text_size[1]) // 2

            # Draw text with dark outline for readability
            cv2.putText(overlay, label, (tx, ty), font, font_scale,
                        (0, 0, 0), thickness + 2, cv2.LINE_AA)
            cv2.putText(overlay, label, (tx, ty), font, font_scale,
                        (255, 255, 255), thickness, cv2.LINE_AA)

    return overlay


def generate_heatmap_with_legend(
    image: np.ndarray,
    saliency_map: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Generate overlay with color legend sidebar."""
    overlay = generate_heatmap_overlay(image, saliency_map, alpha)
    h, w = overlay.shape[:2]

    legend_w = max(w // 15, 40)
    legend = _create_color_legend(h, legend_w)

    result = np.hstack([overlay, legend])
    return result


def _create_color_legend(height: int, width: int) -> np.ndarray:
    """Create vertical color legend bar with gradient and labels."""
    legend = np.zeros((height, width, 3), dtype=np.uint8)
    legend[:] = (30, 30, 30)

    margin_top = height // 10
    margin_bottom = height // 10
    margin_left = width // 5
    margin_right = width // 3
    grad_h = height - margin_top - margin_bottom
    grad_w = width - margin_left - margin_right

    gradient = np.linspace(255, 0, grad_h).astype(np.uint8)
    gradient_2d = np.tile(gradient.reshape(-1, 1), (1, grad_w))
    gradient_colored = cv2.applyColorMap(gradient_2d, cv2.COLORMAP_JET)

    y_start = margin_top
    y_end = height - margin_bottom
    x_start = margin_left
    x_end = margin_left + grad_w
    legend[y_start:y_end, x_start:x_end] = gradient_colored

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.3, width / 150)
    thickness = 1
    color = (255, 255, 255)

    cv2.putText(legend, "High", (2, margin_top - 5),
                font, font_scale, color, thickness, cv2.LINE_AA)
    cv2.putText(legend, "Low", (2, height - margin_bottom + 15),
                font, font_scale, color, thickness, cv2.LINE_AA)

    return legend


def encode_image_to_png_bytes(image: np.ndarray) -> bytes:
    """Encode BGR image to PNG bytes."""
    success, buffer = cv2.imencode('.png', image)
    if not success:
        raise RuntimeError("Failed to encode image to PNG")
    return buffer.tobytes()

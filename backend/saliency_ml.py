"""
ML-based saliency prediction using TranSalNet.

Uses a transformer+CNN model trained on SALICON eye-tracking dataset
to predict where humans would look in an image.
"""

import os
import numpy as np
import cv2
import torch
from torchvision import transforms
from pathlib import Path

# Singleton model instance
_model = None
_device = None

WEIGHTS_DIR = Path(__file__).parent / "models" / "transalnet" / "pretrained_models"
MODEL_INPUT_H = 288
MODEL_INPUT_W = 384


def _get_device():
    """Get the best available device (CUDA > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def _load_model(variant="dense"):
    """Load TranSalNet model (singleton, loads once)."""
    global _model, _device

    if _model is not None:
        return _model

    _device = _get_device()

    if variant == "dense":
        from models.transalnet.TranSalNet_Dense import TranSalNet
        weights_path = WEIGHTS_DIR / "TranSalNet_Dense.pth"
    else:
        from models.transalnet.TranSalNet_Res import TranSalNet
        weights_path = WEIGHTS_DIR / "TranSalNet_Res.pth"

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Model weights not found at {weights_path}. "
            f"Run: python download_weights.py"
        )

    model = TranSalNet()
    model.load_state_dict(
        torch.load(str(weights_path), map_location=_device, weights_only=True)
    )
    model = model.to(_device)
    model.eval()

    _model = model
    print(f"[TranSalNet] Loaded {variant} model on {_device}")
    return _model


def _preprocess(image: np.ndarray) -> np.ndarray:
    """Pad and resize image to 384x288 maintaining aspect ratio."""
    h, w = image.shape[:2]
    channels = 3

    img_padded = np.ones((MODEL_INPUT_H, MODEL_INPUT_W, channels), dtype=np.uint8)
    rows_rate = h / MODEL_INPUT_H
    cols_rate = w / MODEL_INPUT_W

    if rows_rate > cols_rate:
        new_cols = (w * MODEL_INPUT_H) // h
        img = cv2.resize(image, (new_cols, MODEL_INPUT_H))
        if new_cols > MODEL_INPUT_W:
            new_cols = MODEL_INPUT_W
        offset = (MODEL_INPUT_W - new_cols) // 2
        img_padded[:, offset:offset + new_cols] = img
    else:
        new_rows = (h * MODEL_INPUT_W) // w
        img = cv2.resize(image, (MODEL_INPUT_W, new_rows))
        if new_rows > MODEL_INPUT_H:
            new_rows = MODEL_INPUT_H
        offset = (MODEL_INPUT_H - new_rows) // 2
        img_padded[offset:offset + new_rows, :] = img

    return img_padded


def _postprocess(pred: np.ndarray, original_h: int, original_w: int) -> np.ndarray:
    """Restore prediction to original image dimensions."""
    pred_h, pred_w = pred.shape
    rows_rate = original_h / pred_h
    cols_rate = original_w / pred_w

    if rows_rate > cols_rate:
        new_cols = (pred_w * original_h) // pred_h
        pred = cv2.resize(pred, (new_cols, original_h))
        offset = (pred.shape[1] - original_w) // 2
        img = pred[:, offset:offset + original_w]
    else:
        new_rows = (pred_h * original_w) // pred_w
        pred = cv2.resize(pred, (original_w, new_rows))
        offset = (pred.shape[0] - original_h) // 2
        img = pred[offset:offset + original_h, :]

    return img


def is_available() -> bool:
    """Check if TranSalNet model weights are available."""
    return (WEIGHTS_DIR / "TranSalNet_Dense.pth").exists()


def compute_saliency_ml(image: np.ndarray) -> np.ndarray:
    """
    Compute saliency map using TranSalNet ML model.

    Args:
        image: BGR image array (H, W, 3)

    Returns:
        Saliency map normalized [0, 1], shape (H, W)
    """
    model = _load_model("dense")
    original_h, original_w = image.shape[:2]

    # Preprocess
    img_preprocessed = _preprocess(image)
    img_normalized = img_preprocessed.astype(np.float32) / 255.0
    img_tensor = np.expand_dims(np.transpose(img_normalized, (2, 0, 1)), axis=0)
    img_tensor = torch.from_numpy(img_tensor).float().to(_device)

    # Inference
    with torch.no_grad():
        pred = model(img_tensor)

    # Convert to numpy
    pred_np = pred.squeeze().cpu().numpy()

    # Postprocess to original size
    saliency = _postprocess(pred_np, original_h, original_w)

    # Normalize to [0, 1]
    min_val, max_val = saliency.min(), saliency.max()
    if max_val - min_val > 0:
        saliency = (saliency - min_val) / (max_val - min_val)
    else:
        saliency = np.zeros_like(saliency)

    return saliency.astype(np.float32)

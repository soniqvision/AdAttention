"""
AdAttention - Main API.
Visual audit tool for advertising creatives.
"""

import os
import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from saliency import compute_saliency
from heatmap import generate_heatmap_overlay, generate_heatmap_with_legend, generate_heatmap_annotated, encode_image_to_png_bytes
from analyzer import analyze_ad

app = FastAPI(title="AdAttention", version="2.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Try to load ML model at startup
_ml_available = False
try:
    from saliency_ml import compute_saliency_ml, is_available
    _ml_available = is_available()
    if _ml_available:
        print("[AdAttention] TranSalNet ML model available")
    else:
        print("[AdAttention] TranSalNet weights not found - ML mode disabled")
except ImportError as e:
    print(f"[AdAttention] PyTorch not available - ML mode disabled ({e})")


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "service": "AdAttention",
        "ml_available": _ml_available,
    }


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    mode: str = Form(default="auto"),
):
    """
    Analyze an ad image and return attention heatmaps.

    Modes:
    - "ml": TranSalNet eye-tracking prediction (requires PyTorch + weights)
    - "feature": Feature-based saliency (text, faces, contrast, objects)
    - "both": Run both and return both heatmaps + gap analysis
    - "auto": Use ML if available, otherwise feature-based
    """
    # Validate file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    # Read image
    contents = await file.read()
    if len(contents) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too large (max 20MB)")

    # Decode
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    # Resolve mode
    if mode == "auto":
        mode = "ml" if _ml_available else "feature"
    if mode == "ml" and not _ml_available:
        raise HTTPException(status_code=400, detail="ML mode not available. Install PyTorch and download weights.")

    # Compute saliency based on mode
    result = {
        "original": base64.b64encode(encode_image_to_png_bytes(image)).decode('utf-8'),
        "mode": mode,
        "ml_available": _ml_available,
    }

    if mode in ("ml", "both"):
        ml_saliency = compute_saliency_ml(image)
        ml_overlay = generate_heatmap_overlay(image, ml_saliency, alpha=0.5)
        ml_legend = generate_heatmap_with_legend(image, ml_saliency, alpha=0.5)
        ml_annotated = generate_heatmap_annotated(image, ml_saliency, alpha=0.5)
        result["heatmap_ml"] = base64.b64encode(encode_image_to_png_bytes(ml_overlay)).decode('utf-8')
        result["heatmap_ml_legend"] = base64.b64encode(encode_image_to_png_bytes(ml_legend)).decode('utf-8')
        result["heatmap_ml_annotated"] = base64.b64encode(encode_image_to_png_bytes(ml_annotated)).decode('utf-8')
        if mode == "ml":
            result["heatmap"] = result["heatmap_ml"]
            result["heatmap_with_legend"] = result["heatmap_ml_legend"]

    if mode in ("feature", "both"):
        feat_saliency = compute_saliency(image)
        feat_overlay = generate_heatmap_overlay(image, feat_saliency, alpha=0.5)
        feat_legend = generate_heatmap_with_legend(image, feat_saliency, alpha=0.5)
        feat_annotated = generate_heatmap_annotated(image, feat_saliency, alpha=0.5)
        result["heatmap_feature"] = base64.b64encode(encode_image_to_png_bytes(feat_overlay)).decode('utf-8')
        result["heatmap_feature_legend"] = base64.b64encode(encode_image_to_png_bytes(feat_legend)).decode('utf-8')
        result["heatmap_feature_annotated"] = base64.b64encode(encode_image_to_png_bytes(feat_annotated)).decode('utf-8')
        if mode == "feature":
            result["heatmap"] = result["heatmap_feature"]
            result["heatmap_with_legend"] = result["heatmap_feature_legend"]

    if mode == "both":
        # Gap analysis: where ML and feature disagree
        gap_map = np.abs(ml_saliency - feat_saliency)
        gap_map = gap_map / (gap_map.max() + 1e-8)
        gap_overlay = generate_heatmap_overlay(image, gap_map, alpha=0.5)
        result["heatmap_gap"] = base64.b64encode(encode_image_to_png_bytes(gap_overlay)).decode('utf-8')
        result["heatmap"] = result["heatmap_ml"]
        result["heatmap_with_legend"] = result["heatmap_ml_legend"]

    # Qualitative analysis with Claude
    primary_overlay_key = "heatmap_ml" if "heatmap_ml" in result else "heatmap_feature"
    primary_overlay_bytes = base64.b64decode(result[primary_overlay_key])
    primary_overlay = cv2.imdecode(np.frombuffer(primary_overlay_bytes, np.uint8), cv2.IMREAD_COLOR)
    result["analysis"] = await analyze_ad(image, primary_overlay)

    return JSONResponse(result)


# Serve frontend as static files
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/", StaticFiles(directory=str(frontend_path), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

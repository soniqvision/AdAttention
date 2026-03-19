# AdAttention

Visual attention heatmap audit tool for advertising creatives.

Predicts where viewers will look in an ad using ML eye-tracking and feature analysis — before spending a dollar on media.

![AdAttention Screenshot](docs/screenshot.png)

## What it does

AdAttention runs two complementary analyses on any ad image:

### 1. Eye-Tracking (ML) — *Where will people look?*

Uses **TranSalNet**, a Transformer+CNN neural network trained on the [SALICON dataset](http://salicon.net/) (real eye-tracking recordings from thousands of people). Produces smooth gaussian fixation maps identical to lab eye-tracking data.

### 2. Feature Analysis — *Why do they look there?*

Computer vision pipeline that detects and weights structural design properties:

| Channel | Weight | What it detects |
|---------|--------|----------------|
| Text hierarchy | 35% | Text blocks weighted by size (headline > body > fine print) |
| Face detection | 25% | Faces and eyes — strongest natural attention attractors |
| Object segmentation | 15% | Foreground objects vs background |
| Center bias | 10% | Natural upper-center gaze tendency |
| Focal contrast | 15% | Areas of high local variance |

### 3. Dual Mode — *Where do they disagree?*

Crosses both maps to reveal three diagnostic patterns:

- **High ML + High Feature** → Design working as intended
- **High Feature + Low ML** → Wasted creative investment (strong design, no attention)
- **Low Feature + High ML** → Missed opportunity (attention on empty space)

### 4. Annotated View — *How much attention per region?*

Divides the image into a grid and labels each cell with its percentage of total attention — making results quantifiable and reportable.

## Quick Start

### Prerequisites

- Python 3.10 or 3.11 (PyTorch does not yet support 3.13+)
- ~800MB disk space for model weights

### Installation

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/AdAttention.git
cd AdAttention

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install fastapi uvicorn python-multipart opencv-python-headless numpy Pillow anthropic scipy tqdm

# Download pre-trained model weights (~800MB)
python backend/download_weights.py
```

### Running

```bash
python start_server.py
```

Open http://localhost:8000 in your browser.

### Optional: AI Qualitative Analysis

Set your Anthropic API key to enable Claude-powered qualitative analysis:

```bash
# Linux/Mac
export ANTHROPIC_API_KEY=sk-ant-your-key-here

# Windows
setx ANTHROPIC_API_KEY "sk-ant-your-key-here"
```

This adds a written analysis with strengths, weaknesses, CTA assessment, and an attention score (0-100).

## API

### `POST /api/analyze`

Upload an image and get attention heatmaps.

**Parameters (multipart form):**

| Field | Type | Description |
|-------|------|-------------|
| `file` | file | Image file (PNG, JPG, WebP) |
| `mode` | string | `auto`, `ml`, `feature`, or `both` |

**Response (JSON):**

| Field | Description |
|-------|-------------|
| `original` | Base64 PNG of original image |
| `heatmap` | Base64 PNG of primary heatmap overlay |
| `heatmap_with_legend` | Heatmap with color scale legend |
| `heatmap_ml` | ML eye-tracking heatmap (if mode includes ML) |
| `heatmap_ml_annotated` | ML heatmap with % annotations |
| `heatmap_feature` | Feature analysis heatmap (if mode includes feature) |
| `heatmap_feature_annotated` | Feature heatmap with % annotations |
| `heatmap_gap` | Gap analysis map (both mode only) |
| `analysis` | AI qualitative analysis (if API key configured) |

### `GET /api/health`

Returns service status and ML model availability.

## Architecture

```
AdAttention/
├── backend/
│   ├── main.py              # FastAPI server + API endpoints
│   ├── saliency.py          # Feature-based saliency (OpenCV)
│   ├── saliency_ml.py       # TranSalNet ML inference (PyTorch)
│   ├── heatmap.py           # Heatmap overlay + annotations
│   ├── analyzer.py          # Claude API qualitative analysis
│   ├── download_weights.py  # Model weight downloader
│   └── models/transalnet/   # TranSalNet architecture
│       ├── TranSalNet_Dense.py
│       ├── TranSalNet_Res.py
│       └── utils/
├── frontend/
│   ├── index.html           # Single-page UI
│   ├── app.js               # Frontend logic
│   └── style.css            # Dark theme styles
└── start_server.py          # Launcher with env var loading
```

## Credits

- **TranSalNet** — [LJOVO/TranSalNet](https://github.com/LJOVO/TranSalNet) — Transformer-based saliency prediction trained on SALICON eye-tracking data
- **SALICON** — Saliency in Context dataset with real human eye-tracking recordings

## License

MIT

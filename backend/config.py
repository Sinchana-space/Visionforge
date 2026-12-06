"""Central configuration. Override any value with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("VF_DATA_DIR", ROOT / "data" / "samples"))
MODEL_DIR = Path(os.getenv("VF_MODEL_DIR", ROOT / "models"))
FRONTEND_DIR = ROOT / "frontend"

WEIGHTS_PATH = MODEL_DIR / "model.pt"
ONNX_PATH = MODEL_DIR / "model.onnx"
META_PATH = MODEL_DIR / "meta.json"

IMG_SIZE = int(os.getenv("VF_IMG_SIZE", 224))
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_UPLOAD_MB = 10

for d in (DATA_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

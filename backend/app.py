"""FastAPI backend.

Run:  cd backend && uvicorn app:app --reload --port 8000
Docs: http://localhost:8000/docs   UI: http://localhost:8000/
"""
from __future__ import annotations

import io
import json
import re
import shutil
import threading
import time
import uuid
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from config import ALLOWED_EXT, DATA_DIR, FRONTEND_DIR, LOW_MEM, MAX_UPLOAD_MB, META_PATH
from inference import Predictor

app = FastAPI(title="VisionForge", version="1.0.0",
              description="Upload labelled images, train a PyTorch model, serve it via ONNX Runtime.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

predictor = Predictor()

# ----------------------------- training state ------------------------------ #
_state_lock = threading.Lock()
TRAIN_STATE: dict = {"status": "idle", "job_id": None, "history": [], "error": None,
                     "result": None, "started_at": None, "epochs": 0}
_stop_flag = threading.Event()


def _set(**kw):
    with _state_lock:
        TRAIN_STATE.update(kw)


def _snapshot() -> dict:
    with _state_lock:
        return json.loads(json.dumps(TRAIN_STATE))


# ------------------------------- helpers ----------------------------------- #
_SAFE = re.compile(r"[^a-z0-9 _-]")


def clean_label(label: str) -> str:
    name = _SAFE.sub("", label.strip().lower()).strip().replace(" ", "_")
    if not name or len(name) > 64:
        raise HTTPException(422, "Label must be 1-64 chars of letters, digits, space, _ or -.")
    return name


async def read_image(file: UploadFile) -> tuple[bytes, Image.Image]:
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File larger than {MAX_UPLOAD_MB} MB.")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(415, f"'{file.filename}' is not a readable image.")
    return raw, img


def dataset_summary() -> dict:
    classes = {}
    for d in sorted(p for p in DATA_DIR.iterdir() if p.is_dir()):
        n = sum(1 for f in d.iterdir() if f.suffix.lower() in ALLOWED_EXT)
        if n:
            classes[d.name] = n
    return {"classes": classes, "total": sum(classes.values())}


# -------------------------------- routes ----------------------------------- #
@app.get("/health")
def health():
    return {"ok": True, "model_ready": predictor.ready, "training": TRAIN_STATE["status"], "low_mem": LOW_MEM}


@app.get("/dataset")
def get_dataset():
    return dataset_summary()


@app.post("/upload-sample")
async def upload_sample(
    label: str = Form(..., description="Object / class name"),
    files: list[UploadFile] = File(...),
    bbox: Optional[str] = Form(None, description='Optional JSON [x,y,w,h] normalised 0..1, '
                                                 'applied to every file in this request'),
):
    name = clean_label(label)
    box = None
    if bbox:
        try:
            box = [float(v) for v in json.loads(bbox)]
            assert len(box) == 4 and all(0 <= v <= 1 for v in box) and box[2] > 0 and box[3] > 0
        except Exception:
            raise HTTPException(422, "bbox must be JSON [x, y, w, h] with values in 0..1")

    folder = DATA_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        _, img = await read_image(f)
        fid = uuid.uuid4().hex[:12]
        out = folder / f"{fid}.jpg"
        img.convert("RGB").save(out, "JPEG", quality=92)
        if box:
            out.with_suffix(".json").write_text(json.dumps({"bbox": box}))
        saved.append(out.name)
    return {"label": name, "saved": saved, "dataset": dataset_summary()}


@app.delete("/class/{label}")
def delete_class(label: str):
    folder = DATA_DIR / clean_label(label)
    if not folder.exists():
        raise HTTPException(404, "No such class.")
    shutil.rmtree(folder)
    return dataset_summary()


class TrainRequest(BaseModel):
    epochs: int = Field(15, ge=1, le=200)
    batch_size: int = Field(16, ge=1, le=256)
    lr: float = Field(1e-3, gt=0, le=1)
    backbone: str = Field("resnet18", pattern="^(resnet18|scratch)$")
    pretrained: bool = True


def _train_job(req: TrainRequest, job_id: str):
    try:
        from train import TrainConfig, run_training  # lazy: keeps API start-up fast

        cfg = TrainConfig(**req.model_dump())
        if LOW_MEM:  # keep peak RAM well under 512 MB
            import torch
            torch.set_num_threads(1)
            cfg.batch_size = min(cfg.batch_size, 8)
        meta = run_training(
            cfg,
            on_epoch=lambda row: TRAIN_STATE["history"].append(row),
            should_stop=_stop_flag.is_set,
        )
        predictor.reload()
        _set(status="done", result={"best": meta["best"], "classes": meta["classes"],
                                    "n_train": meta["n_train"], "n_val": meta["n_val"],
                                    "device": meta["device"]})
    except Exception as exc:  # surfaced to the UI
        _set(status="error", error=str(exc))


@app.post("/train", status_code=202)
def train(req: TrainRequest, bg: BackgroundTasks):
    """Starts training in the background. Poll GET /train/status for live loss/accuracy."""
    if TRAIN_STATE["status"] == "running":
        raise HTTPException(409, "Training already running.")
    ds = dataset_summary()
    if len(ds["classes"]) < 2:
        raise HTTPException(400, "Add images for at least 2 classes first.")
    job = uuid.uuid4().hex[:8]
    _stop_flag.clear()
    _set(status="running", job_id=job, history=[], error=None, result=None,
         started_at=time.time(), epochs=req.epochs)
    bg.add_task(_train_job, req, job)
    return _snapshot()


@app.get("/train/status")
def train_status():
    return _snapshot()


@app.post("/train/stop")
def train_stop():
    _stop_flag.set()
    return {"stopping": True}


@app.get("/model")
def model_info():
    if not META_PATH.exists():
        return {"ready": False}
    meta = json.loads(META_PATH.read_text())
    return {"ready": predictor.ready, **{k: meta[k] for k in
            ("classes", "backbone", "best", "trained_at", "n_train", "n_val")}}


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = Form(3)):
    if not predictor.ready:
        raise HTTPException(409, "No trained model yet. Upload samples and train first.")
    _, img = await read_image(file)
    return predictor.predict(img, top_k=max(1, min(top_k, 10)))


# ------------------------------- frontend ---------------------------------- #
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND_DIR / "index.html")

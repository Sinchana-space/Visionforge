# VisionForge

Teach a computer-vision model your own objects in the browser. Upload labelled photos, with an optional bounding box, then train a PyTorch model (ResNet-18 transfer learning or a custom residual CNN trained from scratch). The trained model is exported to ONNX and served for fast CPU inference through FastAPI. In the test panel you can hover over a new photo to see what the model thinks it is.

## Architecture

```
visionforge/
├── backend/
│   ├── config.py      # paths, image size, normalisation, limits
│   ├── model.py       # VisionNet (ResNet-18 | scratch CNN) + dynamic head, augmentations, dataset
│   ├── train.py       # training loop, early stopping, .pt save, ONNX export (also a CLI)
│   ├── inference.py   # ONNX Runtime predictor (numpy preprocessing, no torch at serve time)
│   └── app.py         # FastAPI: /upload-sample /train /train/status /predict …
├── frontend/index.html  # HTML/JS UI, served by FastAPI at /
├── data/samples/<class>/<id>.jpg (+ <id>.json bbox)   # created at runtime
├── models/model.pt, model.onnx, meta.json             # created by training
└── requirements.txt
```

```
Browser ──upload──▶ FastAPI ──▶ data/samples/<label>/
        ──train───▶ background thread ─▶ PyTorch train ─▶ model.pt ─▶ model.onnx
        ──predict─▶ ONNX Runtime (CPU) ─▶ {label, confidence, top_k, inference_ms}
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # for CPU-only torch, add: --index-url https://download.pytorch.org/whl/cpu
cd backend
uvicorn app:app --port 8000
```

Open **http://localhost:8000**. Interactive API docs are at **/docs**.

## Using it
1. Type an object name, drop 10–30 photos of it, and (optionally) drag a box around the object. Click **Upload**. Repeat for at least 2 classes.
2. Choose a backbone and click **Start training**. Loss and accuracy update live after every epoch.
3. Drop a new photo in **Test live**, then hover over it to see the prediction, confidence and latency.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/upload-sample` | form: `label`, `files[]`, optional `bbox` = `[x,y,w,h]` (0..1) | saved files + dataset summary |
| POST | `/train` | JSON `{epochs, lr, batch_size, backbone, pretrained}` | 202 + job state |
| GET | `/train/status` | – | status, per-epoch `train/val loss & acc`, final metrics |
| POST | `/train/stop` | – | stops after the current epoch |
| POST | `/predict` | form: `file`, optional `top_k` | `label`, `confidence`, `top_k`, `inference_ms` |
| GET | `/dataset`, `/model`, `/health` | – | info |
| DELETE | `/class/{label}` | – | removes a class |

```bash
curl -F label=mug -F files=@mug1.jpg -F files=@mug2.jpg localhost:8000/upload-sample
curl -X POST -H 'Content-Type: application/json' -d '{"epochs":10}' localhost:8000/train
curl localhost:8000/train/status
curl -F file=@test.jpg localhost:8000/predict
```

Train from the CLI instead: `cd backend && python train.py --epochs 20 --backbone scratch`

## ML details worth talking about
- **Dynamic head:** the number of classes is read from the folders on every run, and `VisionNet.reset_head()` swaps the classifier without touching the backbone.
- **Transfer learning:** the pretrained backbone trains at 0.1× the head's learning rate (discriminative LR), using AdamW with cosine annealing and label smoothing 0.1.
- **Small-data robustness:** RandomResizedCrop, horizontal flip, ±20° rotation, ColorJitter and random grayscale; a stratified train/val split so every class is validated; early stopping on val loss that restores the best weights.
- **Bounding boxes:** stored as normalised sidecar JSON and used to crop the object, so the classifier learns the object and not the background.
- **Serving:** ONNX opset 17 with a dynamic batch axis, run by ONNX Runtime with full graph optimisation. Preprocessing is done in numpy, so the server doesn't need torch to make predictions.
- **Concurrency:** training runs off the request thread with a lock-guarded state that the UI polls. The predictor hot-reloads after each training run.

## Ideas to extend
Grad-CAM heat-maps on hover, a real detector (Faster R-CNN / YOLO) trained from the stored boxes, experiment tracking (MLflow), Docker, and a confusion matrix on the validation set.

## Deploy

**Docker (anywhere):**
```bash
docker build -t visionforge . && docker run -p 7860:7860 visionforge
```

**Hugging Face Spaces (free, 16 GB RAM):** create a new Space with the **Docker** SDK and add one `Dockerfile`:
```dockerfile
FROM python:3.11-slim
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 https://github.com/Sinchana-space/visionforge /src
WORKDIR /src
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
RUN useradd -m -u 1000 user && mkdir -p data models && chown -R user /src
USER user
ENV TORCH_HOME=/src/.cache/torch
WORKDIR /src/backend
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
```
Note: Space storage is ephemeral, so uploaded samples and models reset when the Space restarts.

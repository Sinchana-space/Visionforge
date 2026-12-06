"""ONNX Runtime CPU inference with numpy preprocessing (no torch needed at serve time)."""
from __future__ import annotations

import json
import threading
import time

import numpy as np
from PIL import Image

from config import IMG_SIZE, MEAN, META_PATH, ONNX_PATH, STD


class Predictor:
    def __init__(self):
        self._lock = threading.Lock()
        self.session = None
        self.classes: list[str] = []
        self.reload()

    def reload(self) -> bool:
        import onnxruntime as ort
        with self._lock:
            if not (ONNX_PATH.exists() and META_PATH.exists()):
                self.session = None
                return False
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(str(ONNX_PATH), opts,
                                                providers=["CPUExecutionProvider"])
            self.classes = json.loads(META_PATH.read_text())["classes"]
            return True

    @property
    def ready(self) -> bool:
        return self.session is not None

    @staticmethod
    def preprocess(img: Image.Image) -> np.ndarray:
        img = img.convert("RGB")
        short = int(IMG_SIZE * 1.14)
        w, h = img.size
        s = short / min(w, h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
        w, h = img.size
        l, t = (w - IMG_SIZE) // 2, (h - IMG_SIZE) // 2
        img = img.crop((l, t, l + IMG_SIZE, t + IMG_SIZE))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
        return arr.transpose(2, 0, 1)[None]

    def predict(self, img: Image.Image, top_k: int = 3) -> dict:
        if not self.ready:
            raise RuntimeError("No trained model yet. Train first.")
        x = self.preprocess(img)
        with self._lock:
            t0 = time.perf_counter()
            logits = self.session.run(None, {"input": x})[0][0]
            ms = (time.perf_counter() - t0) * 1000
        e = np.exp(logits - logits.max())
        probs = e / e.sum()
        order = probs.argsort()[::-1][:top_k]
        top = [{"label": self.classes[i], "confidence": round(float(probs[i]), 4)} for i in order]
        return {"label": top[0]["label"], "confidence": top[0]["confidence"],
                "top_k": top, "inference_ms": round(ms, 2)}


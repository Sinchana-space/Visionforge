"""Training + export pipeline.

Usage (CLI):  python train.py --epochs 15 --backbone resnet18
Used by the API through `run_training(cfg, on_epoch=callback)`.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import DATA_DIR, IMG_SIZE, META_PATH, MEAN, ONNX_PATH, STD, WEIGHTS_PATH
from model import FolderDataset, VisionNet, eval_transforms, train_transforms


@dataclass
class TrainConfig:
    epochs: int = 15
    batch_size: int = 16
    lr: float = 1e-3
    backbone: str = "resnet18"      # "resnet18" | "scratch"
    pretrained: bool = True
    val_split: float = 0.2
    label_smoothing: float = 0.1
    patience: int = 6               # early stopping on val loss
    seed: int = 42
    num_workers: int = 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def stratified_split(ds: FolderDataset, val_split: float, seed: int):
    """Per-class split so every class appears in validation when it has ≥2 images."""
    by_cls = defaultdict(list)
    for s in ds.samples:
        by_cls[s[1]].append(s)
    rng = random.Random(seed)
    train, val = [], []
    for items in by_cls.values():
        rng.shuffle(items)
        n_val = int(round(len(items) * val_split)) if len(items) >= 2 else 0
        n_val = max(1, n_val) if len(items) >= 3 else n_val
        val += items[:n_val]
        train += items[n_val:]
    return train, val


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _run_epoch(model, loader, crit, dev, optim=None):
    training = optim is not None
    model.train(training)
    tot_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            out = model(x)
            loss = crit(out, y)
            if training:
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
            tot_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return (tot_loss / n, correct / n) if n else (float("nan"), float("nan"))


def export_onnx(model: nn.Module, path=ONNX_PATH) -> None:
    model = model.to("cpu").eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    kw = dict(input_names=["input"], output_names=["logits"],
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
              opset_version=17)
    try:  # torch ≥2.5: use the classic TorchScript exporter → single self-contained file
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kw)
    except TypeError:  # older torch has no `dynamo` argument
        torch.onnx.export(model, dummy, str(path), **kw)


def run_training(cfg: TrainConfig,
                 on_epoch: Optional[Callable[[dict], None]] = None,
                 should_stop: Optional[Callable[[], bool]] = None) -> dict:
    set_seed(cfg.seed)
    base = FolderDataset(DATA_DIR)
    if len(base.classes) < 2:
        raise ValueError("Need at least 2 classes with images to train.")
    if len(base) < 4:
        raise ValueError("Need at least 4 images in total.")

    tr_s, va_s = stratified_split(base, cfg.val_split, cfg.seed)
    train_ds = FolderDataset(DATA_DIR, tr_s, train_transforms())
    val_ds = FolderDataset(DATA_DIR, va_s, eval_transforms()) if va_s else None
    classes = base.classes

    dev = device()
    model = VisionNet(len(classes), cfg.backbone, cfg.pretrained).to(dev)
    optim = torch.optim.AdamW(model.param_groups(cfg.lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=cfg.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    tl = DataLoader(train_ds, cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                    drop_last=len(train_ds) > cfg.batch_size)
    vl = DataLoader(val_ds, cfg.batch_size, num_workers=cfg.num_workers) if val_ds else None

    history, best_loss, best_state, bad = [], float("inf"), None, 0
    t0 = time.time()
    for ep in range(1, cfg.epochs + 1):
        if should_stop and should_stop():
            break
        tr_loss, tr_acc = _run_epoch(model, tl, crit, dev, optim)
        va_loss, va_acc = _run_epoch(model, vl, crit, dev) if vl else (tr_loss, tr_acc)
        sched.step()
        row = {"epoch": ep, "train_loss": round(tr_loss, 4), "train_acc": round(tr_acc, 4),
               "val_loss": round(va_loss, 4), "val_acc": round(va_acc, 4),
               "elapsed_s": round(time.time() - t0, 1)}
        history.append(row)
        print(f"[train] {row}")
        if on_epoch:
            on_epoch(row)
        if va_loss < best_loss - 1e-4:
            best_loss, bad = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                print("[train] early stopping")
                break

    if best_state:
        model.load_state_dict(best_state)

    torch.save({"state_dict": model.state_dict(), "classes": classes,
                "config": asdict(cfg)}, WEIGHTS_PATH)
    export_onnx(model)

    best = min(history, key=lambda r: r["val_loss"])
    meta = {"classes": classes, "img_size": IMG_SIZE, "mean": MEAN, "std": STD,
            "backbone": cfg.backbone, "best": best, "history": history,
            "n_train": len(train_ds), "n_val": len(val_ds) if val_ds else 0,
            "device": str(dev), "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    META_PATH.write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k, v in asdict(TrainConfig()).items():
        p.add_argument(f"--{k.replace('_', '-')}", type=(lambda s: s.lower() == "true") if isinstance(v, bool) else type(v), default=v)
    meta = run_training(TrainConfig(**vars(p.parse_args())))
    print(json.dumps(meta["best"], indent=2))

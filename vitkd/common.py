"""Shared helpers: paths, seeding, GPU-resident tensors, preprocessing."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DATA = Path(os.environ.get("VITKD_DATA", "data"))           # prepared datasets
WORK = Path(os.environ.get("VITKD_WORK", "work"))           # checkpoints + caches
RESULTS = Path(os.environ.get("VITKD_RESULTS", "results"))  # small JSON results (git)

TEACHER_MEAN, TEACHER_STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)   # augreg ViT
TEACHER_RES = 224


# Views per training image actually used (free-tier T4 budget; the bank may hold more).
VIEWS_USED = {"cifar100": 4, "tinyimagenet": 2, "chestmnist": 2, "dermamnist": 8, "retinamnist": 16}


def load_views(dataset):
    v = np.load(DATA / dataset / "views_x.npy", mmap_mode="r")
    return v[:, :VIEWS_USED.get(dataset, v.shape[1])]


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensor_chunked(arr, dev, dtype=None, chunk=8192):
    """Copy a (possibly memory-mapped) numpy array to `dev` without
    materialising a second full host copy."""
    out = torch.empty(arr.shape, dtype=dtype or torch.from_numpy(np.asarray(arr[:1])).dtype, device=dev)
    for s in range(0, len(arr), chunk):
        out[s:s + chunk] = torch.from_numpy(np.ascontiguousarray(arr[s:s + chunk])).to(dev, out.dtype)
    return out


def resize_u8(xb, size):
    """uint8 (B,H,W,C) -> uint8 (B,size,size,C), bilinear + antialias (student
    reduced-resolution inputs; applied identically to train views and eval images)."""
    if xb.shape[1] == size:
        return xb
    x = xb.permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    return x.round_().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def views_to_tensor(views, dev, size=None, max_imgs=1024):
    """(N,V,H,W,C) uint8 memmap -> device tensor, optionally resized per view.
    Resizing converts to float, so chunks hold at most `max_imgs` view images
    (~200 MB at 128^2) to stay small when several runs share one GPU."""
    if size is None or size == views.shape[2]:
        return to_tensor_chunked(views, dev)
    N, V, _, _, Cc = views.shape
    chunk = max(1, max_imgs // V)
    out = torch.empty((N, V, size, size, Cc), dtype=torch.uint8, device=dev)
    for s in range(0, N, chunk):
        xb = torch.from_numpy(np.ascontiguousarray(views[s:s + chunk])).to(dev)
        b = xb.shape[0]
        out[s:s + b] = resize_u8(xb.reshape(b * V, *xb.shape[2:]), size).view(b, V, size, size, Cc)
    return out


def preprocess(xb, mean, std, size=None, in_ch=None):
    """uint8 (B,H,W,C) on device -> normalised float (B,C,H',W')."""
    x = xb.permute(0, 3, 1, 2).float().div_(255)
    if in_ch is not None and x.shape[1] != in_ch:
        x = x.expand(-1, in_ch, -1, -1) if x.shape[1] == 1 else x.mean(1, keepdim=True)
    if size is not None and x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    m = torch.tensor(mean, device=x.device).view(1, -1, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, -1, 1, 1)
    if m.shape[1] != x.shape[1]:
        m, s = m.mean().view(1, 1, 1, 1), s.mean().view(1, 1, 1, 1)
    return (x - m) / s


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    json.dump(obj, open(tmp, "w"), indent=2)
    os.replace(tmp, path)


def cosine_lr(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + np.cos(np.pi * p))

"""Run a trained teacher (or teacher assistant) once over the whole view bank
and the val/test sets, caching logits, pooled hidden features and the CLS
attention map.  Output: WORK/<ds>/targets/<source>/*.npy
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from . import common as C
from .data import load_meta, load_split
from .models import TeacherViT, ViT, ViTConfig
from .teacher import predict


def load_source(dataset, source, meta):
    dev = C.device()
    if source == "teacher":
        m = TeacherViT(meta["num_classes"], pretrained=False)
        m.load_state_dict(torch.load(C.WORK / dataset / "teacher" / "model.pt", map_location=dev))
        return m.to(dev), C.TEACHER_MEAN, C.TEACHER_STD, C.TEACHER_RES, 3
    ck = torch.load(C.WORK / dataset / "runs" / source / "model.pt", map_location=dev, weights_only=False)
    m = ViT(ViTConfig(**ck["cfg"]))
    m.load_state_dict(ck["state"])
    size = ck["cfg"]["img_size"]  # TA may run at a reduced resolution (--img)
    return m.to(dev), meta["mean"], meta["std"], ("u8", size), meta["ch"]


def cache(dataset, source, bs=512):
    meta = load_meta(C.DATA, dataset)
    out = C.WORK / dataset / "targets" / source
    if (out / "done.json").exists():
        print(f"[cache] {dataset}/{source} exists"); return out
    out.mkdir(parents=True, exist_ok=True)
    model, mean, std, size, in_ch = load_source(dataset, source, meta)
    ssize = None
    if isinstance(size, tuple):  # TA: quantised resize exactly as in training
        ssize, size = (size[1] if size[1] != meta["img"] else None), None
    model.set_return_attn(True)
    views = C.load_views(dataset)
    N, V = views.shape[:2]
    flat = views.reshape(N * V, *views.shape[2:])
    lg, ft, at = predict(model, flat, mean, std, size, bs=bs, in_ch=in_ch, return_feats=True, student_size=ssize)
    np.save(out / "views_logits.npy", lg.astype(np.float16).reshape(N, V, -1))
    np.save(out / "views_feats.npy", ft.reshape(N, V, *ft.shape[1:]))
    if at is not None:
        np.save(out / "views_attn.npy", at.reshape(N, V, *at.shape[1:]))
    for split in ("val", "test"):
        x, _ = load_split(C.DATA, dataset, split)
        lg, ft, at = predict(model, x, mean, std, size, bs=bs, in_ch=in_ch, return_feats=True, student_size=ssize)
        np.save(out / f"{split}_logits.npy", lg.astype(np.float32))
        np.save(out / f"{split}_feats.npy", ft)
    json.dump({"N": N, "V": V, "feat_dim": int(ft.shape[-1])}, open(out / "done.json", "w"))
    print(f"[cache] wrote {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--source", default="teacher")
    a = ap.parse_args()
    cache(a.dataset, a.source)

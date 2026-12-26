"""Dataset preparation and the fixed *view bank*.

Why a view bank?  Distilling from an 86M-parameter teacher online costs one
teacher forward pass per student step, which dominates the budget of a
~100-run experimental grid on a single T4.  Following the "consistent
teacher" principle (Beyer et al., CVPR 2022: teacher and student must see the
*same* augmented view), we pre-generate V augmented views of every training
image, run the teacher (and later the teacher assistant) once over all views,
and cache logits / pooled hidden features / CLS attention.  Students then train
by sampling one cached view per image per epoch -- exact, consistent KD at a
fraction of the cost.

Layout written by `prepare()` (all uint8 NHWC / int64 / float):
    <root>/<ds>/meta.json
    <root>/<ds>/{train,val,test}_x.npy  {train,val,test}_y.npy
    <root>/<ds>/views_x.npy             (N_train, V, H, W, C) uint8
"""
from __future__ import annotations

import argparse
import io
import json
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

# name -> (task, img_size, patch, channels, n_views, medmnist_flag)
DATASETS = {
    "cifar100":     dict(task="multiclass", img=32,  patch=4, ch=3, views=8,  vflip=False),
    "tinyimagenet": dict(task="multiclass", img=64,  patch=8, ch=3, views=4,  vflip=False),
    "chestmnist":   dict(task="multilabel", img=64,  patch=8, ch=1, views=4,  vflip=False),
    "dermamnist":   dict(task="multiclass", img=128, patch=8, ch=3, views=8,  vflip=True),
    "retinamnist":  dict(task="ordinal",    img=128, patch=8, ch=3, views=16, vflip=True),
}


def _split(x, y, n_val_per_class, seed=0):
    rng = np.random.default_rng(seed)
    val_idx = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        val_idx.append(rng.choice(idx, n_val_per_class, replace=False))
    val_idx = np.concatenate(val_idx)
    mask = np.ones(len(y), bool)
    mask[val_idx] = False
    return (x[mask], y[mask]), (x[val_idx], y[val_idx])


def load_cifar100(raw):
    from torchvision.datasets import CIFAR100
    tr = CIFAR100(raw, train=True, download=True)
    te = CIFAR100(raw, train=False, download=True)
    x, y = tr.data, np.array(tr.targets)
    (xtr, ytr), (xva, yva) = _split(x, y, 50)  # 45k / 5k
    return dict(train=(xtr, ytr), val=(xva, yva), test=(te.data, np.array(te.targets))), 100


def load_tinyimagenet(raw):
    from PIL import Image
    raw = Path(raw)
    zp = raw / "tiny-imagenet-200.zip"
    if not zp.exists():
        raw.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve("http://cs231n.stanford.edu/tiny-imagenet-200.zip", zp)
    z = zipfile.ZipFile(zp)
    wnids = z.read("tiny-imagenet-200/wnids.txt").decode().split()
    cls = {w: i for i, w in enumerate(wnids)}
    rd = lambda n: np.array(Image.open(io.BytesIO(z.read(n))).convert("RGB"))
    xs, ys = [], []
    for n in z.namelist():
        if n.startswith("tiny-imagenet-200/train/") and n.endswith(".JPEG"):
            xs.append(rd(n)); ys.append(cls[n.split("/")[2]])
    x, y = np.stack(xs), np.array(ys)
    ann = z.read("tiny-imagenet-200/val/val_annotations.txt").decode().strip().split("\n")
    xt = np.stack([rd("tiny-imagenet-200/val/images/" + a.split("\t")[0]) for a in ann])
    yt = np.array([cls[a.split("\t")[1]] for a in ann])
    (xtr, ytr), (xva, yva) = _split(x, y, 50)  # 90k / 10k ; official val -> test
    return dict(train=(xtr, ytr), val=(xva, yva), test=(xt, yt)), 200


def load_medmnist(flag, size, raw):
    import medmnist
    from medmnist import INFO
    info = INFO[flag]
    DataClass = getattr(medmnist, info["python_class"])
    os.makedirs(raw, exist_ok=True)
    out = {}
    for split in ("train", "val", "test"):
        d = DataClass(split=split, download=True, size=size, root=raw)
        x = d.imgs
        if x.ndim == 3:
            x = x[..., None]
        y = d.labels
        y = y.astype(np.float32) if info["task"].startswith("multi-label") else y.reshape(-1).astype(np.int64)
        out[split] = (x, y)
    return out, len(info["label"])


def make_views(x, n_views, vflip, path, seed=0, chunk=4096):
    """Pad-and-random-crop (reflect, pad = H/8) + horizontal (and optionally
    vertical) flips.  View 0 is the clean image."""
    rng = np.random.default_rng(seed)
    N, H, W, C = x.shape
    p = H // 8
    views = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8,
                                      shape=(N, n_views, H, W, C))
    views[:, 0] = x
    for s in range(0, N, chunk):
        xb = x[s:s + chunk]
        xp = np.pad(xb, ((0, 0), (p, p), (p, p), (0, 0)), mode="reflect")
        for v in range(1, n_views):
            dy = rng.integers(0, 2 * p + 1, len(xb))
            dx = rng.integers(0, 2 * p + 1, len(xb))
            hf = rng.random(len(xb)) < 0.5
            vf = (rng.random(len(xb)) < 0.5) if vflip else np.zeros(len(xb), bool)
            for i in range(len(xb)):
                im = xp[i, dy[i]:dy[i] + H, dx[i]:dx[i] + W]
                if hf[i]:
                    im = im[:, ::-1]
                if vf[i]:
                    im = im[::-1]
                views[s + i, v] = im
    views.flush()
    return views


def prepare(name, root, raw):
    spec = DATASETS[name]
    out = Path(root) / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "meta.json").exists():
        print(f"[data] {name} already prepared at {out}")
        return
    if name == "cifar100":
        splits, nc = load_cifar100(raw)
    elif name == "tinyimagenet":
        splits, nc = load_tinyimagenet(raw)
    else:
        splits, nc = load_medmnist(name, spec["img"], raw)
    for s, (x, y) in splits.items():
        assert x.shape[1] == spec["img"] and x.shape[-1] == spec["ch"], (s, x.shape)
        np.save(out / f"{s}_x.npy", x)
        np.save(out / f"{s}_y.npy", y)
    xtr = splits["train"][0]
    make_views(xtr, spec["views"], spec["vflip"], out / "views_x.npy")
    s1 = np.zeros(spec["ch"]); s2 = np.zeros(spec["ch"]); cnt = 0
    for i in range(0, len(xtr), 2048):  # chunked: a float64 copy of TinyImageNet is ~9 GB
        c = xtr[i:i + 2048].reshape(-1, spec["ch"]).astype(np.float64) / 255.0
        s1 += c.sum(0); s2 += (c ** 2).sum(0); cnt += len(c)
    mean = s1 / cnt; std = np.sqrt(s2 / cnt - mean ** 2)
    meta = dict(name=name, num_classes=nc, **spec,
                mean=mean.tolist(), std=std.tolist(),
                sizes={s: int(len(v[1])) for s, v in splits.items()})
    json.dump(meta, open(out / "meta.json", "w"), indent=2)
    print(f"[data] {name}: {meta['sizes']} classes={nc}")


def load_meta(root, name):
    return json.load(open(Path(root) / name / "meta.json"))


def load_split(root, name, split, mmap=True):
    d = Path(root) / name
    mm = "r" if mmap else None
    return np.load(d / f"{split}_x.npy", mmap_mode=mm), np.load(d / f"{split}_y.npy")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--root", default=os.environ.get("VITKD_DATA", "data"))
    ap.add_argument("--raw", default=os.environ.get("VITKD_RAW", "data/raw"))
    a = ap.parse_args()
    for n in a.datasets:
        prepare(n, a.root, a.raw)

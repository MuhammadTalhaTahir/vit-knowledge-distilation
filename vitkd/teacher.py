"""Fine-tune the ImageNet-21k pretrained ViT-B/16 teacher on a dataset.

Images are drawn from the same view bank the students use, upsampled to 224.
Output: WORK/<ds>/teacher/model.pt and RESULTS/<ds>/teacher/result.json
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from . import common as C
from .data import load_meta, load_split
from .efficiency import profile
from .losses import task_loss
from .metrics import compute_metrics
from .models import TeacherViT

EPOCHS = {"cifar100": 2, "tinyimagenet": 2, "chestmnist": 1, "dermamnist": 8, "retinamnist": 20}


@torch.no_grad()
def predict(model, x_u8, mean, std, size, bs=256, in_ch=3, return_feats=False, student_size=None):
    model.eval()
    dev = C.device()
    outs, feats, attns = [], [], []
    for s in range(0, len(x_u8), bs):
        xb = torch.from_numpy(np.ascontiguousarray(x_u8[s:s + bs])).to(dev)
        if student_size is not None:
            xb = C.resize_u8(xb, student_size)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            o = model(C.preprocess(xb, mean, std, size, in_ch))
        outs.append(o["logits"].float().cpu())
        if return_feats:
            feats.append(torch.stack(o["feats"], 1).half().cpu())
            if o["attn"] is not None:
                attns.append(o["attn"].half().cpu())
    r = [torch.cat(outs).numpy()]
    if return_feats:
        r += [torch.cat(feats).numpy(), torch.cat(attns).numpy() if attns else None]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--ls", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    C.seed_all(a.seed)
    dev = C.device()
    meta = load_meta(C.DATA, a.dataset)
    task, nc = meta["task"], meta["num_classes"]
    epochs = a.epochs or EPOCHS[a.dataset]
    out = C.WORK / a.dataset / "teacher"
    out.mkdir(parents=True, exist_ok=True)
    res_path = C.RESULTS / a.dataset / "teacher" / "result.json"
    if res_path.exists() and (out / "model.pt").exists():
        print("[teacher] done already"); return

    if (out / "model.pt").exists():  # trained already (e.g. crashed while profiling): evaluate only
        model = TeacherViT(nc, pretrained=False).to(dev)
        model.load_state_dict(torch.load(out / "model.pt", map_location=dev))
        return finish(model, a, epochs, [], 0.0, task, dev, res_path)

    views = C.load_views(a.dataset)
    ytr = torch.from_numpy(np.load(C.DATA / a.dataset / "train_y.npy")).to(dev)
    views_t = C.to_tensor_chunked(views, dev)
    N, V = views.shape[:2]
    model = TeacherViT(nc).to(dev)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                             {"params": no_decay, "weight_decay": 0}], lr=a.lr)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    steps_per_ep = N // a.bs
    total = steps_per_ep * epochs
    step, log = 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=dev)
        vsel = torch.randint(0, V, (N,), device=dev)
        for i in range(steps_per_ep):
            idx = perm[i * a.bs:(i + 1) * a.bs]
            x = C.preprocess(views_t[idx, vsel[idx]], C.TEACHER_MEAN, C.TEACHER_STD, C.TEACHER_RES, 3)
            y = ytr[idx]
            for g in opt.param_groups:
                g["lr"] = C.cosine_lr(step, total, int(0.1 * total), a.lr)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits = model(x)["logits"]
                if task == "multilabel":
                    loss = task_loss(logits, y, task)
                else:
                    loss = torch.nn.functional.cross_entropy(logits.float(), y, label_smoothing=a.ls)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            step += 1
            if step % 100 == 0:
                print(f"[teacher {a.dataset}] ep {ep} step {step}/{total} loss {loss.item():.4f} "
                      f"{time.time() - t0:.0f}s", flush=True)
        xv, yv = load_split(C.DATA, a.dataset, "val")
        (lv,) = predict(model, xv, C.TEACHER_MEAN, C.TEACHER_STD, C.TEACHER_RES)
        mv = compute_metrics(lv, yv, task)
        log.append({"epoch": ep, "val": mv, "time_s": time.time() - t0})
        print(f"[teacher {a.dataset}] epoch {ep} val {mv}", flush=True)
    del views_t, opt
    torch.cuda.empty_cache()
    torch.save(model.state_dict(), out / "model.pt")
    json_log = out / "train_log.json"
    C.save_json({"log": log, "train_time_s": time.time() - t0}, json_log)
    finish(model, a, epochs, log, time.time() - t0, task, dev, res_path)


def finish(model, a, epochs, log, train_time, task, dev, res_path):
    tl = C.WORK / a.dataset / "teacher" / "train_log.json"
    if not log and tl.exists():
        import json
        d = json.load(open(tl)); log, train_time = d["log"], d["train_time_s"]
    res = {"dataset": a.dataset, "run": "teacher", "model": "ViT-B/16", "args": vars(a),
           "epochs": epochs, "train_time_s": train_time, "log": log}
    for split in ("val", "test"):
        x, y = load_split(C.DATA, a.dataset, split)
        (l,) = predict(model, x, C.TEACHER_MEAN, C.TEACHER_STD, C.TEACHER_RES)
        res[split] = compute_metrics(l, y, task)
    res["efficiency"] = profile(model, C.TEACHER_RES, 3, dev, batch=32)
    C.save_json(res, res_path)
    print("[teacher] test:", res["test"])


if __name__ == "__main__":
    main()

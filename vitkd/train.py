"""Train a ViT student / teacher-assistant from scratch, with or without
knowledge distillation from cached targets.

modes
  ce        : supervised baseline (no teacher)
  kd        : Phase 1  -- output logits only (Hinton KD)
  kd_feat   : Phase 2/3 -- logits + pooled hidden-state hints
  kd_feat_at: ablation  -- logits + hints + CLS attention transfer

`--source teacher` gives direct KD; `--source <TA run name>` gives the second
stage of progressive KD (teacher -> TA -> student).
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from . import common as C
from .data import load_meta, load_split
from .efficiency import profile
from .losses import FeatureLoss, attention_transfer, kd_loss, task_loss
from .metrics import PRIMARY, compute_metrics, linear_cka
from .models import ViT, build_vit, count_params

# Per-dataset epoch budgets (chosen to fit the T4 budget; see docs/PLAN.md).
EPOCHS = {"cifar100": 50, "tinyimagenet": 25, "chestmnist": 15, "dermamnist": 50, "retinamnist": 100}


def run_name(a):
    n = f"{a.size}-{a.attn}-{a.mode}"
    if a.mode != "ce":  # TA sources are long run names; abbreviate e.g. TA_kd_feat
        n += "-from_" + (a.source if a.source == "teacher" else "TA_" + a.source.split("-")[2])
    if a.tag:
        n += f"-{a.tag}"
    if a.img:
        n += f"-img{a.img}"
    return f"{n}-seed{a.seed}"


@torch.no_grad()
def evaluate(model, x_u8, meta, bs=1024, return_feats=False, img=None):
    model.eval()
    dev = C.device()
    L, Fs = [], []
    for s in range(0, len(x_u8), bs):
        xb = torch.from_numpy(np.ascontiguousarray(x_u8[s:s + bs])).to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            if img is not None:
                xb = C.resize_u8(xb, img)
            o = model(C.preprocess(xb, meta["mean"], meta["std"]))
        L.append(o["logits"].float().cpu())
        if return_feats:
            Fs.append(torch.stack(o["feats"], 1).half().cpu())
    L = torch.cat(L).numpy()
    return (L, torch.cat(Fs).numpy()) if return_feats else L


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--size", default="s", choices=["ta", "s", "nano"])
    ap.add_argument("--attn", default="std", choices=["std", "lin", "perf"])
    ap.add_argument("--mode", default="ce", choices=["ce", "kd", "kd_feat", "kd_feat_at"])
    ap.add_argument("--source", default="teacher")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--drop_path", type=float, default=0.1)
    ap.add_argument("--lin_k", type=int)
    ap.add_argument("--perf_m", type=int)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--max_steps", type=int, help="debug: stop early")
    ap.add_argument("--tag", default="")
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per step (memory only)")
    ap.add_argument("--img", type=int, help="student input resolution (views are resized); default: dataset res")
    return ap.parse_args(argv)


def main(argv=None):
    a = get_args(argv)
    C.seed_all(a.seed)
    dev = C.device()
    meta = load_meta(C.DATA, a.dataset)
    task = meta["task"]
    img = a.img or meta["img"]
    epochs = a.epochs or EPOCHS[a.dataset]
    name = run_name(a)
    wdir = C.WORK / a.dataset / "runs" / name
    res_path = C.RESULTS / a.dataset / "runs" / name / "result.json"
    if res_path.exists():
        print(f"[train] {name} done"); return res_path
    wdir.mkdir(parents=True, exist_ok=True)
    # run lock: lets several queue lanes share one run list without training a run twice.
    # A lock not refreshed for 20 min is stale (e.g. after a Colab disconnect) and is taken over.
    lock = wdir / "LOCK"
    if lock.exists() and time.time() - lock.stat().st_mtime < 1200:
        print(f"[train] {name} running in another lane, skipping"); return None
    lock.write_text(str(os.getpid()))

    # ---------------- data & targets (all GPU resident) ----------------- #
    views = C.load_views(a.dataset)
    N, V = views.shape[:2]
    X = C.views_to_tensor(views, dev, a.img)
    ytr = np.load(C.DATA / a.dataset / "train_y.npy")
    Y = torch.from_numpy(ytr).to(dev)
    use_kd = a.mode != "ce"
    use_feat = a.mode in ("kd_feat", "kd_feat_at")
    use_at = a.mode == "kd_feat_at"
    if use_kd:
        tdir = C.WORK / a.dataset / "targets" / a.source
        TL = C.to_tensor_chunked(np.load(tdir / "views_logits.npy", mmap_mode="r"), dev)
        TF = C.to_tensor_chunked(np.load(tdir / "views_feats.npy", mmap_mode="r"), dev) if use_feat else None
        TA_ = C.to_tensor_chunked(np.load(tdir / "views_attn.npy", mmap_mode="r"), dev) if use_at else None

    # ---------------- model --------------------------------------------- #
    kw = {"drop_path": a.drop_path}
    if a.lin_k: kw["lin_k"] = a.lin_k
    if a.perf_m: kw["perf_m"] = a.perf_m
    model = build_vit(a.size, a.attn, img, meta["patch"], meta["num_classes"],
                      in_ch=meta["ch"], **kw).to(dev)
    if use_at:
        model.set_return_attn(True)
    floss = FeatureLoss(model.feat_dim, TF.shape[-1]).to(dev) if use_feat else None
    params = list(model.parameters()) + (list(floss.parameters()) if floss else [])
    decay = [p for p in params if p.ndim > 1]
    no_decay = [p for p in params if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    spe = N // a.bs
    total = spe * epochs
    start_ep, log, t_train = 0, [], 0.0
    ck_path = wdir / "ckpt.pt"
    if ck_path.exists():  # resume after Colab disconnects
        ck = torch.load(ck_path, map_location=dev, weights_only=False)  # own checkpoint
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        if floss: floss.load_state_dict(ck["floss"])
        start_ep, log, t_train = ck["epoch"] + 1, ck["log"], ck["t_train"]
        torch.set_rng_state(ck["rng"].cpu())  # map_location moved it to the GPU; RNG states must be CPU ByteTensors
        if dev.type == "cuda" and ck.get("cuda_rng"):
            try:  # a checkpoint from a different GPU type/count may not match: fall back to fresh CUDA RNG
                torch.cuda.set_rng_state_all([t.cpu() for t in ck["cuda_rng"]])
            except Exception as e:
                print(f"[train] cuda rng not restored ({e})")
        print(f"[train] resumed {name} at epoch {start_ep}")

    xv, yv = load_split(C.DATA, a.dataset, "val")
    print(f"[train] {name}: params {count_params(model)/1e6:.2f}M, N={N} V={V}, {epochs} ep x {spe} steps", flush=True)
    step = start_ep * spe
    for ep in range(start_ep, epochs):
        lock.touch()
        model.train()
        t0 = time.time()
        perm = torch.randperm(N, device=dev)
        vsel = torch.randint(0, V, (N,), device=dev)
        agg = torch.zeros(4, device=dev)
        for i in range(spe):
            idx_full = perm[i * a.bs:(i + 1) * a.bs]
            lr = float(C.cosine_lr(step, total, a.warmup * spe, a.lr))
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            # gradient accumulation: identical update, lower peak memory (CPU runs)
            for idx in idx_full.chunk(a.accum):
                vi = vsel[idx]
                x = C.preprocess(X[idx, vi], meta["mean"], meta["std"])
                y = Y[idx]
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    o = model(x)
                    l_task = task_loss(o["logits"].float(), y, task)
                    loss = l_task if not use_kd else (1 - a.alpha) * l_task
                    l_kd = l_f = l_at = torch.zeros((), device=dev)
                    if use_kd:
                        l_kd = kd_loss(o["logits"], TL[idx, vi], a.T, task)
                        loss = loss + a.alpha * l_kd
                    if use_feat:
                        ft = TF[idx, vi]
                        l_f = floss(o["feats"], [ft[:, j] for j in range(ft.shape[1])])
                        loss = loss + a.beta * l_f
                    if use_at:
                        l_at = attention_transfer(o["attn"], TA_[idx, vi])
                        loss = loss + a.gamma * l_at
                scaler.scale(loss * (len(idx) / len(idx_full))).backward()
                agg += torch.stack([l_task.detach().float(), l_kd.detach().float(), l_f.detach().float(),
                                    l_at.detach().float()]) / a.accum
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
            step += 1
            if a.max_steps and step >= a.max_steps:
                break
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_train += time.time() - t0
        rec = {"epoch": ep, "lr": lr, "time_s": t_train,
               **dict(zip(["l_task", "l_kd", "l_feat", "l_at"], (agg / max(1, i + 1)).tolist()))}
        if (ep + 1) % a.eval_every == 0 or ep == epochs - 1 or a.max_steps:
            mv = compute_metrics(evaluate(model, xv, meta, img=img), yv, task)
            rec["val_primary"] = mv[PRIMARY[task]]
        log.append(rec)
        print(f"[{name}] {rec}", flush=True)
        if a.max_steps and step >= a.max_steps:
            break
        if (ep + 1) % 5 == 0 and ep < epochs - 1:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "floss": floss.state_dict() if floss else None, "epoch": ep, "log": log,
                        "t_train": t_train, "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None}, ck_path)

    # ---------------- final evaluation ---------------------------------- #
    del X
    if use_kd:
        del TL
    torch.save({"cfg": model.cfg.__dict__, "state": model.state_dict()}, wdir / "model.pt")
    res = {"dataset": a.dataset, "run": name, "args": vars(a), "epochs": epochs,
           "params_m": count_params(model) / 1e6, "train_time_s": t_train, "log": log}
    for split in ("val", "test"):
        x, y = load_split(C.DATA, a.dataset, split)
        L, Fz = evaluate(model, x, meta, return_feats=True, img=img)
        res[split] = compute_metrics(L, y, task)
        np.save(wdir / f"{split}_logits.npy", L.astype(np.float32))
        np.save(wdir / f"{split}_feats.npy", Fz)
    # representation similarity to the teacher (and to the TA for progressive runs)
    slots = ["cls_mid", "mean_mid", "cls_last", "mean_last"]
    Fz_test = np.load(wdir / "test_feats.npy")
    for ref in {"teacher", a.source} if a.mode != "ce" else {"teacher"}:
        tf = C.WORK / a.dataset / "targets" / ref / "test_feats.npy"
        if tf.exists():
            Ft = np.load(tf)
            res[f"cka_{'teacher' if ref == 'teacher' else 'ta'}"] = {
                s: linear_cka(Fz_test[:5000, j], Ft[:5000, j]) for j, s in enumerate(slots)}
    rdir = res_path.parent
    rdir.mkdir(parents=True, exist_ok=True)
    lab = C.RESULTS / a.dataset / "test_y.npy"   # labels next to results (for McNemar / bootstrap)
    if not lab.exists():
        np.save(lab, load_split(C.DATA, a.dataset, "test")[1])
    np.save(rdir / "test_logits.npy", np.load(wdir / "test_logits.npy").astype(np.float16))
    res["efficiency"] = profile(model, img, meta["ch"], dev)
    C.save_json(res, res_path)
    lock.unlink(missing_ok=True)
    if ck_path.exists():
        ck_path.unlink()
    print(f"[train] {name} test: {res['test']}", flush=True)
    return res_path


if __name__ == "__main__":
    main()

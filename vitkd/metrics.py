"""Evaluation metrics (numpy / sklearn), task aware.

multiclass / ordinal : top-1, top-5, macro precision / recall / F1, balanced
                       accuracy, macro one-vs-rest AUROC, NLL, ECE (15 bins),
                       Brier; ordinal additionally quadratic-weighted kappa.
multilabel           : mean AUROC, mAP, macro F1 / sensitivity / specificity
                       @0.5, mean per-label accuracy (MedMNIST "ACC").
"""
from __future__ import annotations

import numpy as np
from scipy.special import softmax, expit, log_softmax
from sklearn import metrics as skm


def ece_score(prob, y, n_bins=15):
    conf = prob.max(1)
    pred = prob.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def reliability(prob, y, n_bins=15):
    conf, pred = prob.max(1), prob.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        out.append([float(conf[m].mean()) if m.any() else None,
                    float((pred[m] == y[m]).mean()) if m.any() else None, int(m.sum())])
    return out


def multiclass_metrics(logits, y, ordinal=False):
    logits = logits.astype(np.float64)
    prob = softmax(logits, 1)
    pred = prob.argmax(1)
    C = logits.shape[1]
    top5 = np.argsort(-logits, 1)[:, :5]
    r = {
        "top1": float((pred == y).mean() * 100),
        "top5": float((top5 == y[:, None]).any(1).mean() * 100) if C > 5 else None,
        "macro_precision": float(skm.precision_score(y, pred, average="macro", zero_division=0) * 100),
        "macro_recall": float(skm.recall_score(y, pred, average="macro", zero_division=0) * 100),
        "macro_f1": float(skm.f1_score(y, pred, average="macro", zero_division=0) * 100),
        "balanced_acc": float(skm.balanced_accuracy_score(y, pred) * 100),
        "nll": float(-log_softmax(logits, 1)[np.arange(len(y)), y].mean()),
        "ece": float(ece_score(prob, y) * 100),
        "brier": float(((prob - np.eye(C)[y]) ** 2).sum(1).mean()),
    }
    try:
        present = np.unique(y)
        if len(present) == C:
            r["auroc"] = float(skm.roc_auc_score(y, prob, multi_class="ovr", average="macro") * 100)
        else:
            r["auroc"] = None
    except ValueError:
        r["auroc"] = None
    if ordinal:
        r["qwk"] = float(skm.cohen_kappa_score(y, pred, weights="quadratic"))
    return r


def multilabel_metrics(logits, y):
    prob = expit(logits.astype(np.float64))
    pred = (prob >= 0.5).astype(int)
    y = y.astype(int)
    aucs, aps, sens, spec = [], [], [], []
    for c in range(y.shape[1]):
        if 0 < y[:, c].sum() < len(y):
            aucs.append(skm.roc_auc_score(y[:, c], prob[:, c]))
            aps.append(skm.average_precision_score(y[:, c], prob[:, c]))
        tp = ((pred[:, c] == 1) & (y[:, c] == 1)).sum()
        tn = ((pred[:, c] == 0) & (y[:, c] == 0)).sum()
        sens.append(tp / max(y[:, c].sum(), 1))
        spec.append(tn / max((1 - y[:, c]).sum(), 1))
    return {
        "auroc": float(np.mean(aucs) * 100),
        "map": float(np.mean(aps) * 100),
        "acc": float((pred == y).mean() * 100),
        "macro_f1": float(skm.f1_score(y, pred, average="macro", zero_division=0) * 100),
        "sensitivity": float(np.mean(sens) * 100),
        "specificity": float(np.mean(spec) * 100),
        "per_label_auroc": [float(a * 100) for a in aucs],
    }


def compute_metrics(logits, y, task):
    if task == "multilabel":
        return multilabel_metrics(logits, y)
    return multiclass_metrics(logits, y, ordinal=(task == "ordinal"))


PRIMARY = {"multiclass": "top1", "ordinal": "top1", "multilabel": "auroc"}


def linear_cka(x, y):
    """Linear CKA (Kornblith et al., 2019) between two (n, d) representations."""
    x = x.astype(np.float64); y = y.astype(np.float64)
    x -= x.mean(0); y -= y.mean(0)
    hsic = np.linalg.norm(x.T @ y, "fro") ** 2
    return float(hsic / (np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro")))

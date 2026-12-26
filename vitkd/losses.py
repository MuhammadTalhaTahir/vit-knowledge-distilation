"""Distillation objectives.

L = (1 - alpha) * L_task + alpha * T^2 * L_KD(s/T, t/T)
    + beta  * L_feat   (hidden-state alignment, Phase 2/3)
    + gamma * L_AT     (CLS attention-map transfer, optional ablation)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def task_loss(logits, y, task):
    if task == "multilabel":
        return F.binary_cross_entropy_with_logits(logits, y.float())
    return F.cross_entropy(logits, y)


def kd_loss(s, t, T, task):
    s, t = s.float(), t.float()
    if task == "multilabel":  # independent Bernoulli per label
        return F.binary_cross_entropy_with_logits(s / T, torch.sigmoid(t / T)) * T * T
    return F.kl_div(F.log_softmax(s / T, -1), F.log_softmax(t / T, -1),
                    log_target=True, reduction="batchmean") * T * T


class FeatureLoss(nn.Module):
    """Align student pooled hidden states (CLS & mean-patch token at the middle
    and last block) to the teacher's via learned linear projectors (FitNets-style
    hints).  Both sides are layer-normalised (no affine) so the loss is
    scale-free across architectures of different width."""

    def __init__(self, d_s, d_t, n_slots=4):
        super().__init__()
        self.proj = nn.ModuleList(nn.Linear(d_s, d_t) for _ in range(n_slots))

    def forward(self, fs, ft):
        loss = 0.0
        for p, a, b in zip(self.proj, fs, ft):
            a = F.layer_norm(p(a).float(), (b.shape[-1],))
            b = F.layer_norm(b.float(), (b.shape[-1],))
            loss = loss + F.mse_loss(a, b)
        return loss / len(self.proj)


def attention_transfer(a_s, a_t):
    """a_s: (B,h,w) student CLS attention; a_t: (B,H,W) teacher. Teacher map is
    resampled to the student grid; both are L2-normalised (Zagoruyko & Komodakis)."""
    a_t = F.interpolate(a_t[:, None].float(), size=a_s.shape[-2:], mode="bilinear",
                        align_corners=False)[:, 0]
    a_s = F.normalize(a_s.flatten(1).float(), dim=1)
    a_t = F.normalize(a_t.flatten(1), dim=1)
    return (a_s - a_t).pow(2).sum(1).mean()

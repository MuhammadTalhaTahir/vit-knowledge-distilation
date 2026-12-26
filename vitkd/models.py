"""Vision Transformer students / teacher-assistants with pluggable attention,
and a feature-exposing wrapper around the pretrained timm ViT-B/16 teacher.

Every model returns a dict:
    logits : (B, C)
    feats  : list of (B, D) tensors -- [CLS_mid, MEAN_mid, CLS_last, MEAN_last]
    attn   : (B, h, w) head-averaged CLS->patch attention of the last block
             (only for attention types that can produce it; else None)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Attention variants
# --------------------------------------------------------------------------- #
class StandardAttention(nn.Module):
    """Exact softmax attention, O(n^2). Uses PyTorch SDPA kernels when possible."""

    def __init__(self, dim, heads, n_tokens, attn_drop=0.0, **_):
        super().__init__()
        self.h, self.dh = heads, dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = attn_drop
        self.return_cls_attn = False
        self.cls_attn = None

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if self.return_cls_attn:  # explicit CLS row for attention-map analysis/transfer
            a = (q[:, :, :1] * self.dh ** -0.5) @ k.transpose(-2, -1)  # B,h,1,N
            self.cls_attn = a.float().softmax(-1)[:, :, 0, 1:].mean(1)  # B,N-1
        o = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        return self.proj(o.transpose(1, 2).reshape(B, N, C))


class LinformerAttention(nn.Module):
    """Linformer (Wang et al., 2020): low-rank projection of K and V along the
    sequence axis, n -> k, giving O(n k) time / memory. E/F shared across heads
    ("headwise sharing"), as in the paper's recommended configuration."""

    def __init__(self, dim, heads, n_tokens, lin_k=32, attn_drop=0.0, **_):
        super().__init__()
        self.h, self.dh = heads, dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        k = min(lin_k, n_tokens)
        self.E = nn.Parameter(torch.randn(k, n_tokens) / math.sqrt(k))
        self.F = nn.Parameter(torch.randn(k, n_tokens) / math.sqrt(k))
        self.attn_drop = attn_drop
        self.return_cls_attn = False
        self.cls_attn = None

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        k = torch.einsum("kn,bhnd->bhkd", self.E, k)
        v = torch.einsum("kn,bhnd->bhkd", self.F, v)
        o = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        return self.proj(o.transpose(1, 2).reshape(B, N, C))


def _orthogonal_gaussian(m, d, device):
    """m x d matrix of orthogonal random features with chi-distributed norms."""
    blocks, rem = [], m
    while rem > 0:
        q, _ = torch.linalg.qr(torch.randn(d, d, device=device))
        blocks.append(q.T[: min(rem, d)])
        rem -= d
    w = torch.cat(blocks, 0)
    norms = torch.randn(m, d, device=device).norm(dim=1, keepdim=True)
    return w * norms


class PerformerAttention(nn.Module):
    """Performer FAVOR+ (Choromanski et al., 2021): positive orthogonal random
    features approximating the softmax kernel, O(n m) time / memory.
    Features are redrawn every `redraw` training steps and frozen at eval."""

    def __init__(self, dim, heads, n_tokens, perf_m=64, redraw=1000, attn_drop=0.0, **_):
        super().__init__()
        self.h, self.dh, self.m = heads, dim // heads, perf_m
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.redraw = redraw
        self.register_buffer("W", _orthogonal_gaussian(perf_m, self.dh, "cpu"))
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))
        self.return_cls_attn = False
        self.cls_attn = None

    def _phi(self, x, is_query):
        # x: B,h,N,dh (already scaled by dh^-1/4)
        proj = x @ self.W.T                                   # B,h,N,m
        sq = (x ** 2).sum(-1, keepdim=True) / 2
        if is_query:
            stab = proj.amax(-1, keepdim=True)
        else:
            stab = proj.amax(dim=(-1, -2), keepdim=True)
        return torch.exp(proj - sq - stab.detach()) / math.sqrt(self.m) + 1e-6

    def forward(self, x):
        B, N, C = x.shape
        if self.training:
            if self.steps.item() % self.redraw == 0:
                self.W.copy_(_orthogonal_gaussian(self.m, self.dh, self.W.device))
            self.steps += 1
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        with torch.autocast(device_type=x.device.type, enabled=False):
            q, k, v = q.float(), k.float(), v.float()
            s = self.dh ** -0.25
            qp, kp = self._phi(q * s, True), self._phi(k * s, False)   # B,h,N,m
            kv = kp.transpose(-2, -1) @ v                               # B,h,m,dh
            z = 1.0 / (qp @ kp.sum(-2, keepdim=True).transpose(-2, -1))  # B,h,N,1
            o = (qp @ kv) * z
            if self.return_cls_attn:
                a = (qp[:, :, :1] @ kp.transpose(-2, -1)) * z[:, :, :1]   # B,h,1,N
                self.cls_attn = a[:, :, 0, 1:].mean(1)
        o = o.to(x.dtype)
        return self.proj(o.transpose(1, 2).reshape(B, N, C))


ATTN = {"std": StandardAttention, "lin": LinformerAttention, "perf": PerformerAttention}


# --------------------------------------------------------------------------- #
# ViT backbone
# --------------------------------------------------------------------------- #
class DropPath(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = torch.rand(x.shape[0], 1, 1, device=x.device) >= self.p
        return x * keep / (1 - self.p)


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, n_tokens, attn, drop_path, attn_kw):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = ATTN[attn](dim, heads, n_tokens, **attn_kw)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                 nn.Linear(int(dim * mlp_ratio), dim))
        self.dp = DropPath(drop_path)

    def forward(self, x):
        x = x + self.dp(self.attn(self.norm1(x)))
        return x + self.dp(self.mlp(self.norm2(x)))


@dataclass
class ViTConfig:
    img_size: int = 32
    patch: int = 4
    in_ch: int = 3
    dim: int = 192
    depth: int = 6
    heads: int = 3
    mlp_ratio: float = 4.0
    num_classes: int = 100
    attn: str = "std"
    lin_k: int = 32
    perf_m: int = 64
    drop_path: float = 0.1


# Named model sizes used throughout the thesis.
SIZES = {
    "ta":   dict(dim=384, depth=6, heads=6),   # teacher assistant (~10.7M)
    "s":    dict(dim=192, depth=6, heads=3),   # student (~2.7M)
    "nano": dict(dim=128, depth=4, heads=2),   # extreme student for gap ablation (~0.8M)
}


class ViT(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.cfg = cfg
        g = cfg.img_size // cfg.patch
        self.grid = g
        n = g * g + 1
        self.patch_embed = nn.Conv2d(cfg.in_ch, cfg.dim, cfg.patch, cfg.patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.dim))
        self.pos = nn.Parameter(torch.zeros(1, n, cfg.dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        dpr = [cfg.drop_path * i / max(cfg.depth - 1, 1) for i in range(cfg.depth)]
        kw = dict(lin_k=cfg.lin_k, perf_m=cfg.perf_m)
        self.blocks = nn.ModuleList(
            Block(cfg.dim, cfg.heads, cfg.mlp_ratio, n, cfg.attn, dpr[i], kw)
            for i in range(cfg.depth))
        self.norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.num_classes)
        self.feat_layers = (cfg.depth // 2 - 1, cfg.depth - 1)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def set_return_attn(self, flag: bool):
        self.blocks[-1].attn.return_cls_attn = flag

    @property
    def feat_dim(self):
        return self.cfg.dim

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1) + self.pos
        feats = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in self.feat_layers:
                feats += [x[:, 0], x[:, 1:].mean(1)]
        logits = self.head(self.norm(x)[:, 0])
        a = self.blocks[-1].attn
        attn = None
        if a.return_cls_attn and a.cls_attn is not None:
            attn = a.cls_attn.view(-1, self.grid, self.grid)
        return {"logits": logits, "feats": feats, "attn": attn}


def build_vit(size: str, attn: str, img_size: int, patch: int, num_classes: int,
              in_ch: int = 3, **kw) -> ViT:
    n_tokens = (img_size // patch) ** 2
    lin_k = kw.pop("lin_k", max(16, n_tokens // 4))
    perf_m = kw.pop("perf_m", 64)
    cfg = ViTConfig(img_size=img_size, patch=patch, in_ch=in_ch, num_classes=num_classes,
                    attn=attn, lin_k=lin_k, perf_m=perf_m, **SIZES[size], **kw)
    return ViT(cfg)


# --------------------------------------------------------------------------- #
# Teacher: pretrained ViT-B/16 (timm) exposing the same output dict
# --------------------------------------------------------------------------- #
TEACHER_NAME = "vit_base_patch16_224.augreg2_in21k_ft_in1k"


class TeacherViT(nn.Module):
    def __init__(self, num_classes, pretrained=True, name=TEACHER_NAME):
        super().__init__()
        import timm
        self.net = timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
        d = len(self.net.blocks)
        self.feat_layers = (d // 2 - 1, d - 1)
        self.return_attn = False
        self._feats, self._attn = [], None
        for i in self.feat_layers:
            self.net.blocks[i].register_forward_hook(self._feat_hook)
        self.net.blocks[-1].attn.register_forward_pre_hook(self._attn_hook)

    @property
    def feat_dim(self):
        return self.net.embed_dim

    def set_return_attn(self, flag):
        self.return_attn = flag

    def _feat_hook(self, mod, inp, out):
        p = self.net.num_prefix_tokens
        self._feats += [out[:, 0], out[:, p:].mean(1)]

    def _attn_hook(self, mod, inp):
        if not self.return_attn:
            return
        x = inp[0]
        B, N, C = x.shape
        qkv = mod.qkv(x).reshape(B, N, 3, mod.num_heads, C // mod.num_heads).permute(2, 0, 3, 1, 4)
        q, k = mod.q_norm(qkv[0]), mod.k_norm(qkv[1])
        a = (q[:, :, :1] * mod.scale) @ k.transpose(-2, -1)
        p = self.net.num_prefix_tokens
        self._attn = a.float().softmax(-1)[:, :, 0, p:].mean(1)

    def forward(self, x):
        self._feats, self._attn = [], None
        logits = self.net(x)
        attn = None
        if self._attn is not None:
            g = int(math.isqrt(self._attn.shape[-1]))
            attn = self._attn.view(-1, g, g)
        return {"logits": logits, "feats": list(self._feats), "attn": attn}


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())

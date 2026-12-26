"""Attention scaling benchmark: latency and peak memory of a full student ViT
(d=192, depth 6) as the number of tokens grows, for standard (fused SDPA),
standard (naive / materialised n x n matrix), Linformer (k=64) and Performer
(m=64) attention.  Runs on CPU (laptop = edge proxy) or GPU.

    python -m vitkd.bench_attention --out results/bench/attention_<device>.json
"""
from __future__ import annotations

import argparse
import platform

import torch
import torch.nn.functional as F

from . import common as C
from .efficiency import flops, latency
from .models import StandardAttention, build_vit


class NaiveAttention(StandardAttention):
    def forward(self, x):
        B, N, Cc = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        a = ((q * self.dh ** -0.5) @ k.transpose(-2, -1)).softmax(-1)
        return self.proj((a @ v).transpose(1, 2).reshape(B, N, Cc))


def make(attn, img, patch):
    if attn == "naive":
        m = build_vit("s", "std", img, patch, 100)
        for b in m.blocks:
            na = NaiveAttention(192, 3, 0)
            na.load_state_dict(b.attn.state_dict())
            b.attn = na
        return m
    return build_vit("s", attn, img, patch, 100, lin_k=64, perf_m=64)


def _cpu_name():
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"):
                return l.split(":", 1)[1].strip() + " CPU"
    except OSError:
        pass
    return platform.machine()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    dev = C.device()
    if a.threads:
        torch.set_num_threads(a.threads)
    patch = 4
    rows = []
    for img in (32, 64, 128, 256):          # tokens: 64, 256, 1024, 4096
        n = (img // patch) ** 2
        for attn in ("std", "naive", "lin", "perf"):
            m = make(attn, img, patch).to(dev).eval()
            x = torch.randn(a.batch, 3, img, img, device=dev)
            r = {"tokens": n, "attn": attn, "batch": a.batch}
            try:
                r["gflops"] = flops(m, x)
                iters = 20 if (dev.type == "cpu" and n >= 1024) else 50
                r["lat_ms"], r["lat_std"] = latency(m, x, iters=iters, warmup=5, amp=dev.type == "cuda")
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()
                    base = torch.cuda.memory_allocated()
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                        m(torch.randn(32, 3, img, img, device=dev))
                    r["peak_mem_mb_b32"] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
            except RuntimeError as e:  # OOM
                r["error"] = str(e)[:120]
            print(r, flush=True)
            rows.append(r)
    info = {"device": torch.cuda.get_device_name() if dev.type == "cuda" else _cpu_name(),
            "threads": torch.get_num_threads(), "torch": torch.__version__}
    C.save_json({"info": info, "rows": rows}, a.out)


if __name__ == "__main__":
    main()

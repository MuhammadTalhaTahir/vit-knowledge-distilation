"""Efficiency profiling: parameters, serialized size, FLOPs, latency,
throughput and peak memory, on whatever device is available."""
from __future__ import annotations

import io
import time

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode


def model_size_mb(m: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return buf.tell() / 2 ** 20


@torch.no_grad()
def flops(m, x) -> float:
    """GFLOPs (multiply-add counted as 2) of one forward pass, batch 1."""
    m.eval()
    fc = FlopCounterMode(display=False)
    with fc:
        m(x[:1])
    return fc.get_total_flops() / 1e9


@torch.no_grad()
def latency(m, x, warmup=10, iters=50, amp=False):
    """Mean / std wall-clock ms per forward for the given batch."""
    m.eval()
    dev = x.device
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    ctx = torch.autocast("cuda", dtype=torch.float16) if (amp and dev.type == "cuda") else torch.autocast("cpu", enabled=False)
    with ctx:
        for _ in range(warmup):
            m(x)
        sync()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            m(x)
            sync()
            ts.append((time.perf_counter() - t0) * 1e3)
    t = torch.tensor(ts)
    return float(t.mean()), float(t.std())


def peak_memory_mb(m, x, train=False, amp=True):
    if x.device.type != "cuda":
        return None
    try:
        return _peak_memory_mb(m, x, train, amp)
    except torch.cuda.OutOfMemoryError:
        m.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        return None


def _peak_memory_mb(m, x, train, amp):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    m.train(train)
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        if train:
            out = m(x)["logits"].float().sum()
            out.backward()
            m.zero_grad(set_to_none=True)
        else:
            with torch.no_grad():
                m(x)
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2 ** 20


def profile(m, img_size, in_ch, device, batch=256, cpu_threads=None):
    from .models import count_params
    m = m.to(device)
    x1 = torch.randn(1, in_ch, img_size, img_size, device=device)
    r = {"params_m": count_params(m) / 1e6, "size_mb": model_size_mb(m),
         "gflops": flops(m, x1)}
    if device.type == "cuda":
        xb = torch.randn(batch, in_ch, img_size, img_size, device=device)
        r["gpu_name"] = torch.cuda.get_device_name()
        r["gpu_lat_b1_ms"], r["gpu_lat_b1_std"] = latency(m, x1, amp=True)
        t, _ = latency(m, xb, amp=True, iters=20)
        r["gpu_throughput_img_s"] = batch / (t / 1e3)
        r["gpu_mem_infer_mb"] = peak_memory_mb(m, xb, train=False)
        r["gpu_mem_train_mb"] = peak_memory_mb(m, xb, train=True)
    else:
        if cpu_threads:
            torch.set_num_threads(cpu_threads)
        r["cpu_lat_b1_ms"], r["cpu_lat_b1_std"] = latency(m, x1, iters=30)
        xb = torch.randn(32, in_ch, img_size, img_size)
        t, _ = latency(m, xb, iters=10, warmup=3)
        r["cpu_throughput_img_s"] = 32 / (t / 1e3)
    return r

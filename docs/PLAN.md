# Research Execution Plan

**Thesis:** *A Method for Efficient Compression of Vision Transformers using Progressive Knowledge Distillation*
**Author:** Muhammad Talha Tahir (2024-MSCS-227) · Supervisor: Dr. Syed Khaldoon Khurshid · UET Lahore
**Proposal:** `documents/Thesis Proposal _ 2024MSCS227.docx` (approved)

---

## 1. Research questions (from the proposal)

| RQ | Question | Experiment |
|----|----------|------------|
| RQ1 | Does progressive KD (Teacher → TA → Student) beat direct KD (Teacher → Student) for ViTs? | Phase 1 (output KD), direct vs. progressive |
| RQ2 | Does adding hidden-feature supervision to logit KD help, in both direct and progressive KD? | Phase 2 (output + feature KD) |
| RQ3 | Can Linformer / Performer students keep the KD quality while cutting latency and memory? | Phase 3 (efficient-attention students) + scaling benchmark |
| RQ4 | Do the conclusions hold on both natural and medical images? | All phases on 5 datasets |
| RQ5 | What combination should practitioners use? | Pareto analysis, guidelines |

Hypotheses H1–H3 are the proposal's: (1) progressive > direct when the capacity gap is large; (2) output + feature > output only; (3) efficient attention gives big efficiency gains for a small accuracy cost.

## 2. Resource-driven design choices

Compute: an 8-thread laptop CPU (i5-8350U, 8 GB RAM, no GPU) and Google Colab (free runtime + paid T4). Decisions:

1. **Datasets** (scaled to fit the budget, but faithful to the proposal):
   | Proposal | Used | Res. | Classes | Train/Val/Test | Task |
   |---|---|---|---|---|---|
   | CIFAR-100 | CIFAR-100 | 32² | 100 | 45k/5k/10k | multi-class |
   | TinyImageNet | TinyImageNet-200 | 64² | 200 | 90k/10k/10k (official val = test) | multi-class |
   | ChestX-ray14 | ChestMNIST (NIH ChestX-ray14, MedMNIST v2) | 64² | 14 | 78k/11k/22k | multi-label |
   | ISIC 2019 | DermaMNIST (HAM10000 / ISIC 2018) | 128² | 7 | 7k/1k/2k | multi-class |
   | APTOS 2019 | RetinaMNIST (DeepDRiD DR grading) | 128² | 5 | 1.1k/0.1k/0.4k | ordinal |
   MedMNIST+ gives the same clinical tasks with standardized splits, no credentialed download, and a size that fits the budget. The substitution is stated as a limitation.
2. **Teacher:** ViT-B/16 (86M), pretrained on ImageNet-21k (`augreg2_in21k_ft_in1k`), fine-tuned at 224² on each dataset.
3. **Teacher assistant (TA):** ViT, d=384, depth 6, 6 heads (~10.7M). **Student:** ViT, d=192, depth 6, 3 heads (~2.7M). **Nano student** (gap ablation): d=128, depth 4 (~0.8M). Compression: T/S ≈ 31×, T/nano ≈ 100×.
   *Change from proposal:* TinyViT/MobileViT are swapped for a controlled family of plain ViTs trained from scratch. Linformer/Performer need the attention block to be swapped, and pretrained hybrid students would mix up architecture effects with pretraining effects. Swin-T is left out to keep the budget for seeds.
4. **Tokens:** CIFAR 32²/p4 and Tiny/Chest 64²/p8 → 64 tokens; Derma/Retina 128²/p8 → 256 tokens, the long-sequence regime where linear attention matters. A separate synthetic benchmark goes up to 4096 tokens.
5. **Consistent offline KD through a cached view bank.** V fixed augmented views per training image (pad-crop + flips). The teacher, and later each TA, is run once over all views, and its logits, pooled hidden states and CLS attention are cached. Teacher and student therefore see the *same* view (Beyer et al., 2022), and student training never runs the 86M teacher.
6. **Efficient attention:** Linformer with k = n/4 and E/F shared across heads; Performer FAVOR+ with m = 64 orthogonal positive random features, redrawn every 1000 steps. Standard attention uses PyTorch SDPA (fused kernels), which makes it a strong baseline.

## 2b. Budget revision (2026-12-26): Colab free tier

The Colab account has no subscription. The T4 is free-tier, about 4 h per session plus a daily quota, but the full grid needed about 40 T4-hours. Revised to about 10–12 T4-hours spread over several sessions:
* Teacher fine-tuning epochs: CIFAR 2, Tiny 2, Chest 1, Derma 8, Retina 20. Views used per image: CIFAR 4, Tiny 2, Chest 2, Derma 8, Retina 16.
* Student/TA epochs: CIFAR 50, Tiny 25, Chest 15, Derma 50, Retina 100.
* Core grid: 11 runs/seed. The TA-CE reference run moves to the ablations.
* Seeds: 3 on CIFAR-100 and DermaMNIST, 2 on ChestMNIST and TinyImageNet.
* Ablations: CIFAR-100 only, 2 seeds.
* RetinaMNIST runs **locally on the laptop CPU**. Its teacher was trained and cached on the T4; students and TAs run at 64² (`--img 64`, 64 tokens).
* The queue is ordered so that an interrupted quota still leaves complete seed-0 results for all datasets.

## 3. Experimental grid (per dataset), original full design

* Teacher fine-tuning, then caching teacher targets.
* TAs (seed 0): `ta-ce`, `ta-kd` (T→TA, output), `ta-kd_feat` (T→TA, output + feature), then caching TA targets.
* Students, **3 seeds**, full factorial: attention {std, lin, perf} × strategy {direct, progressive} × knowledge {output, output+feature} + CE baseline per attention type = **15 runs/seed**.
* Ablations: A1 capacity gap (nano student, 3 seeds), A2 CLS-attention transfer (3 seeds), A3 KD temperature T ∈ {1,2,4,8} (CIFAR), A4 Linformer k ∈ {8,16,32,64} and Performer m ∈ {16,32,64,128} (CIFAR).

Loss: `L = (1−α)·CE + α·T²·KL(σ(z_t/T) ‖ σ(z_s/T)) + β·L_feat (+ γ·L_AT)`, with α = 0.9, T = 4, β = 1, γ = 1. For multi-label tasks, CE and KL become per-label BCE. L_feat aligns the CLS and mean-patch tokens at the middle and last blocks, using linear projectors and layer-normalized MSE (FitNets-style hints). L_AT is the L2-normalized CLS attention map, resampled to the student grid.
Optimization: AdamW, lr 1e-3, wd 0.05, batch 256, 5 warm-up epochs + cosine schedule, drop-path 0.1, AMP. Epochs: CIFAR 100, Tiny 50, Chest 40, Derma 100, Retina 200. The final-epoch checkpoint is reported, with no test-set model selection; val is used only for hyper-parameter choices.

## 4. Metrics

* **Classification:** top-1, top-5, macro precision/recall/F1, balanced accuracy, macro AUROC, NLL, ECE (15 bins), Brier; Retina also gets quadratic-weighted κ (the APTOS metric). Chest (multi-label) gets mean AUROC, mAP, macro F1, sensitivity, specificity and per-label accuracy.
* **Efficiency:** parameters, serialized size (MB), GFLOPs, latency at batch 1 on T4 GPU and on a laptop CPU (edge proxy), GPU throughput, peak inference/training memory.
* **Statistics:** mean ± std over 3 seeds; paired t-tests across seeds; McNemar tests on per-sample predictions; 1000× bootstrap 95% CIs; Holm correction.
* **Analysis:** linear CKA (student vs. teacher representations), reliability diagrams, attention-map visualization, accuracy-vs-size/latency Pareto fronts, attention scaling curves (64 → 4096 tokens), and the knowledge-transfer gap closed, (S_KD − S_CE)/(T − S_CE).

## 5. Where things run

| Work | Where |
|---|---|
| Code, unit tests, CPU latency benchmarks, attention scaling on CPU, analysis, figures, paper, slides | Local laptop |
| Dataset download + view-bank building (CPU-only) | Colab **free** runtime, written to Google Drive |
| Teacher fine-tuning, caching, TA/student training, GPU profiling | Colab **T4** runtime, resumable, checkpoints on Drive |
| Results (JSON + test logits) | Drive → copied into `results/` in this repo |

## 6. Deliverables

1. `vitkd/`: the reproducible codebase (this repo).
2. `results/`: every run's metrics, which are the inputs to every table and figure.
3. `paper/`: a Springer LNCS paper (LaTeX), mirrored to Google Docs.
4. Thesis manuscript (Google Docs, exported to `thesis/`).
5. Defense deck, 12–15 slides (Google Slides, exported to `slides/`).

## Progress log
- 2026-12-26: T4 session 1 (~4h) completed GPU attention bench, CIFAR-100 teacher (92.49%), CIFAR TAs and the full 11-run CIFAR seed-0 grid, DermaMNIST teacher; stopped during Derma TA-kd (epoch 40/50, resumable from checkpoint). Colab then refused a GPU ("usage limits") — the queue resumes in the next session (re-run cell 1, then cell 3).
- Local CPU: RetinaMNIST grid at 64px (TA-kd_feat 51.75%, students in progress; fill pass scheduled).

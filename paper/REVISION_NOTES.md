# Paper revision checklist (apply together with the results pass)
- [ ] Contribution 1 / §4.3: the grid is *not* fully factorial. It has 11 runs/seed: std = CE, out-direct, out-prog, feat-direct, feat-prog; lin/perf = CE, feat-direct, feat-prog. The TA-CE run is an ablation (CIFAR only). Update the run counts.
- [ ] §4.2 epochs: students/TAs use CIFAR 50, Tiny 25, Chest 15, Derma 50, Retina 100; teacher uses CIFAR 2, Tiny 2, Chest 1, Derma 8, Retina 20. Views used: CIFAR 4, Tiny 2, Chest 2, Derma 8, Retina 16.
- [ ] Seeds: CIFAR/Derma/Retina get 3; Chest/Tiny get 2. Ablations get 2 seeds (nano, AT) or 1 (T, k, m), CIFAR only.
- [ ] Table 2: RetinaMNIST students/TAs run at 64² (p8, 64 tokens); the teacher sees 128²→224². DermaMNIST is the only 256-token dataset.
- [ ] Weight decay applies to every parameter with ndim > 1. That includes pos-emb, CLS, and Linformer E/F, not only weight matrices.
- [ ] McNemar: discordant counts are summed over seed-matched pairs, then an exact binomial test is applied (not a majority vote).
- [ ] Bootstrap: per-run 95% CI for top-1 (1000 resamples).
- [ ] Hardware: the T4 is the free-tier Colab one; the RetinaMNIST grid ran on the laptop CPU.
- [ ] Add pruning/quantisation citations (e.g. Han et al. 2016 Deep Compression; Jacob et al. 2018 quantisation) to the bib (also needed by thesis §2.3.3).

# Chapter 4: Results

## 4.1 Overview

This chapter reports the results of the 177 assistant and student runs and the five teachers described in Chapter 3. Section 4.2 reports the teachers and assistants and Section 4.3 the complete student grid. Sections 4.4–4.7 answer research questions RQ1–RQ4 in turn: the distillation strategy, the knowledge type, the attention mechanism and the domain. Section 4.8 covers calibration, Section 4.9 the remaining ablations and Section 4.10 the accuracy–efficiency trade-off. Section 4.11 summarises the verdict on the hypotheses. RQ5, the guidelines, is answered in Chapter 5.

Unless stated otherwise, numbers are test-set means ± standard deviation over seeds: three seeds for CIFAR-100, DermaMNIST and RetinaMNIST and two for Tiny-ImageNet and ChestMNIST. The primary metric is top-1 accuracy (%), except for the multi-label ChestMNIST, where it is the mean per-label AUROC (%). Differences are in percentage points of the primary metric. Significance comes from McNemar's exact test on per-sample correctness, with the discordant counts of seed-matched pairs summed over seeds, Holm-corrected within each dataset (Section 3.11). For ChestMNIST, McNemar's test does not apply, and the paired $t$-test over two seeds is used, which has little power. Every number in this chapter is produced by `analysis/aggregate.py` and `analysis/paper_tables.py` from the per-run `result.json` files in the `results/` directory of the repository.

## 4.2 Teachers and Teacher Assistants

**Table 4.1.** Teachers, assistants and the reference student (test set; AUROC for ChestMNIST, top-1 otherwise; ECE in %). TA-out and TA-feat are the 10.7M-parameter assistants distilled from the teacher with output and output + feature KD (seed 0). *Student* is the 2.7M-parameter standard-attention student with direct output + feature KD (mean over seeds).

| Dataset | Teacher | Teacher ECE | TA-out | TA-feat | Student |
|---|---|---|---|---|---|
| CIFAR-100 | 92.49 | 9.1 | 56.72 | 62.13 | 61.92 |
| Tiny-ImageNet | 90.42 | 8.8 | 41.19 | 47.64 | 45.12 |
| ChestMNIST (AUROC) | 79.79 | – | 78.34 | 78.66 | 78.00 |
| DermaMNIST | 90.47 | 6.4 | 77.86 | 78.40 | 80.22 |
| RetinaMNIST | 62.25 | 12.5 | 47.50 | 50.75 | 49.08 |

The ImageNet-21k pretrained ViT-B/16 adapts quickly. After only two epochs it reaches 92.49% on CIFAR-100 and 90.42% on Tiny-ImageNet, and after eight epochs 90.47% on DermaMNIST (macro-F1 84.2, AUROC 98.4). On ChestMNIST it reaches a mean AUROC of 79.8 after one epoch. On RetinaMNIST, the smallest and hardest task, it reaches 62.25% top-1 and a QWK of 0.72 on the test set (71.7% on the validation split).

The assistants are a different story. Although they have four times as many parameters as the student, they are only −1.8 to +2.5 points better than the directly distilled student, and on DermaMNIST they are 1.8 points *worse*. Without distillation, the assistant is weaker still: the supervised TA-CE reaches only 47.42% on CIFAR-100, 6.9 points below the supervised 2.7M student (54.34%). A ViT with 10.7M parameters trained from scratch on 45,000 images overfits more than a smaller one. Its accuracy as an assistant comes almost entirely from the teacher it is distilled from. This observation is central to the interpretation of the progressive results below.

## 4.3 The Complete Student Grid

**Table 4.2.** Students (2.7M parameters): test mean ± std over seeds. ChestMNIST: mean AUROC; others: top-1 (%). **Bold**: best per attention type and dataset.

| Attention | Strategy | Knowledge | CIFAR-100 | Tiny-ImageNet | ChestMNIST | DermaMNIST | RetinaMNIST |
|---|---|---|---|---|---|---|---|
| Standard | – | CE (no KD) | 54.3 ± 0.2 | 37.5 ± 0.3 | 71.3 ± 0.7 | 79.1 ± 0.4 | 49.0 ± 2.1 |
| | direct | output | 56.5 ± 0.6 | 40.8 ± 0.2 | 77.8 ± 0.1 | 79.5 ± 0.6 | 49.6 ± 3.7 |
| | progressive | output | 55.8 ± 0.6 | 41.6 ± 0.1 | 77.9 ± 0.1 | 79.0 ± 0.4 | 49.7 ± 1.6 |
| | direct | output + feature | **61.9 ± 0.2** | **45.1 ± 0.3** | 78.0 ± 0.2 | **80.2 ± 0.7** | 49.1 ± 1.9 |
| | progressive | output + feature | 58.1 ± 0.7 | 45.0 ± 0.4 | **78.4 ± 0.1** | 79.9 ± 0.1 | **52.0 ± 0.9** |
| Linformer | – | CE (no KD) | 53.9 ± 1.0 | 36.3 ± 0.9 | 71.8 ± 0.3 | 75.2 ± 0.5 | 50.5 ± 0.7 |
| | direct | output + feature | **60.6 ± 0.6** | **43.8 ± 0.3** | 77.5 ± 0.1 | 75.3 ± 0.8 | 52.8 ± 1.3 |
| | progressive | output + feature | 57.2 ± 0.5 | 43.6 ± 0.2 | **78.3 ± 0.1** | **78.3 ± 0.7** | **53.5 ± 0.9** |
| Performer | – | CE (no KD) | 47.1 ± 0.2 | 32.7 ± 0.2 | 69.4 ± 0.3 | 75.8 ± 0.3 | 48.6 ± 1.0 |
| | direct | output + feature | **56.1 ± 0.7** | **40.5 ± 0.3** | 77.1 ± 0.2 | 77.0 ± 0.5 | 51.8 ± 1.1 |
| | progressive | output + feature | 52.5 ± 0.5 | 39.7 ± 0.5 | **78.1 ± 0.1** | **77.7 ± 0.4** | **52.2 ± 0.6** |
| Teacher | | | 92.5 | 90.4 | 79.8 | 90.5 | 62.3 |

![Figure 4.1: Students by attention type, strategy and knowledge type on the five datasets (mean ± std over seeds). Light bars: output knowledge; dark bars: output + feature knowledge; hatched bars: progressive distillation; dotted line: supervised student of the same attention type.](../../analysis/figures/factorial.png)

Table 4.2 and Figure 4.1 give the complete grid. Two features stand out before the planned comparisons. First, the seed-to-seed standard deviation is small on the large datasets (0.1–0.7 points on CIFAR-100, Tiny-ImageNet and ChestMNIST) and large on RetinaMNIST (up to 3.7 points with 400 test images). Second, the ranking of the configurations differs between the natural datasets and the medical ones: on CIFAR-100 and Tiny-ImageNet, direct output + feature KD is best for every attention type, whereas on ChestMNIST, DermaMNIST and RetinaMNIST the progressive variant is often best by a small margin. The following sections test these patterns.

**Table 4.3.** Planned comparisons: mean paired difference A − B in points (AUROC for ChestMNIST). Stars: Holm-corrected $p < 0.05$ (\*), $< 0.01$ (\*\*), $< 0.001$ (\*\*\*). ChestMNIST uses the paired $t$-test over two seeds.

| Comparison (A − B) | CIFAR-100 | Tiny-ImageNet | ChestMNIST | DermaMNIST | RetinaMNIST |
|---|---|---|---|---|---|
| Progressive − direct, standard, output | −0.7\*\* | +0.8\* | +0.1 | −0.5 | +0.1 |
| Progressive − direct, standard, output + feature | −3.8\*\*\* | −0.1 | +0.4 | −0.3 | +2.9 |
| Progressive − direct, Linformer, output + feature | −3.4\*\*\* | −0.2 | +0.8\* | +3.0\*\*\* | +0.8 |
| Progressive − direct, Performer, output + feature | −3.6\*\*\* | −0.8\* | +1.1 | +0.6 | +0.4 |
| Output + feature − output, standard, direct | +5.5\*\*\* | +4.3\*\*\* | +0.2 | +0.7 | −0.5 |
| Output + feature − output, standard, progressive | +2.3\*\*\* | +3.4\*\*\* | +0.5 | +0.9 | +2.3 |
| KD − CE, standard | +7.6\*\*\* | +7.6\*\*\* | +6.7 | +1.1 | +0.1 |
| KD − CE, Linformer | +6.7\*\*\* | +7.5\*\*\* | +5.7 | +0.1 | +2.3 |
| KD − CE, Performer | +8.9\*\*\* | +7.8\*\*\* | +7.7 | +1.2\* | +3.2 |
| Linformer − standard, direct | −1.3\*\*\* | −1.3\*\*\* | −0.5 | −4.9\*\*\* | +3.7 |
| Linformer − standard, progressive | −0.8\*\* | −1.4\*\*\* | −0.1 | −1.6\*\*\* | +1.5 |
| Performer − standard, direct | −5.9\*\*\* | −4.7\*\*\* | −0.9 | −3.2\*\*\* | +2.7 |
| Performer − standard, progressive | −5.6\*\*\* | −5.3\*\*\* | −0.3\*\* | −2.2\*\*\* | +0.2 |

*KD − CE* compares direct output + feature KD with the supervised student of the same attention type.

## 4.4 RQ1: Direct versus Progressive Distillation

### 4.4.1 Main grid

On **CIFAR-100**, progressive distillation is significantly worse than direct distillation in all four matched comparisons (Table 4.3). The deficit is small with output knowledge (−0.7 points, $p < 0.01$) and large with output + feature knowledge (−3.4 to −3.8 points for all three attention types, $p < 10^{-40}$). On **Tiny-ImageNet**, the two strategies are within one point. Progressive output KD is slightly *better* (+0.8, $p < 0.05$), and progressive Performer KD slightly worse (−0.8, $p < 0.05$). The standard and Linformer feature-KD students are unaffected (−0.1 and −0.2).

On the **medical datasets**, the sign changes. Progressive minus direct is positive in 10 of the 12 comparisons, but mostly small and not significant: +0.1 to +1.1 AUROC points on ChestMNIST, of which only the Linformer difference (+0.8) is significant, −0.5 to +0.6 on DermaMNIST for standard and Performer students, and +0.1 to +2.9 on RetinaMNIST, where none survives correction. The one large, significant effect is the **Linformer student on DermaMNIST**. Direct KD gives it nothing over supervised training (75.3% vs. 75.2%), whereas progressive KD lifts it to 78.3% (+3.0 points, $p < 10^{-9}$), within 1.9 points of the best standard student.

Across all datasets, progressive KD is significantly better than direct KD in only three of 20 comparisons. Two of the three involve the Linformer student (ChestMNIST, DermaMNIST) and one the output-only standard student on Tiny-ImageNet. It is significantly worse in five, all on natural images. For standard-attention students with feature knowledge, the strongest configuration, it is never significantly better.

### 4.4.2 Capacity gap (ablation A1)

H1 predicts that progressive KD should help more as the capacity gap grows. Ablation A1 repeats the standard-attention grid on CIFAR-100 with the 0.85M-parameter nano student, which is about 100× smaller than the teacher, against 32× for the student.

**Table 4.4.** Ablation A1 (CIFAR-100, top-1 %): nano student (0.85M, 2 seeds) compared with the student (2.7M, 3 seeds).

| Strategy, knowledge | Nano (0.85M) | Student (2.7M) |
|---|---|---|
| CE (no KD) | 51.8 ± 0.5 | 54.3 ± 0.2 |
| direct, output | 54.1 ± 0.2 | 56.5 ± 0.6 |
| progressive, output | 53.5 ± 0.0 | 55.8 ± 0.6 |
| direct, output + feature | 58.2 ± 0.3 | 61.9 ± 0.2 |
| progressive, output + feature | 55.5 ± 0.3 | 58.1 ± 0.7 |

The pattern is the same as for the student (Table 4.4). Progressive KD is 0.6 points worse with output knowledge (Holm $p = 0.03$) and 2.7 points worse with feature knowledge ($p < 10^{-17}$). A three-fold larger gap does not make the assistant useful. KD remains highly effective at this compression ratio: the directly feature-distilled nano student (58.2%) beats the supervised 2.7M student (54.3%) with a third of the parameters, and the supervised 10.7M assistant (47.4%) with an eighth.

### 4.4.3 Answer to RQ1

Progressive distillation through an assistant trained from scratch does not produce more accurate ViT students than direct distillation. On the natural-image datasets it is worse or equal, and the deficit does not shrink with a larger capacity gap. On the medical datasets it is roughly neutral and in one case (Linformer on DermaMNIST) clearly better. Chapter 5 relates these outcomes to the quality of the assistant (Table 4.1) and to the architectural mismatch between teacher and student.

## 4.5 RQ2: Output versus Output + Feature Knowledge

### 4.5.1 Accuracy

Adding pooled-feature hints to logit distillation is the single most effective change on the natural datasets (Table 4.3). With direct KD, the standard student gains 5.5 points on CIFAR-100 and 4.3 points on Tiny-ImageNet. With progressive KD, it gains 2.3 and 3.4 points (all $p < 10^{-3}$). The total improvement of the best KD student over supervised training is 7.6 points on both datasets, so feature hints account for 72% (CIFAR-100) and 57% (Tiny-ImageNet) of the KD gain. On the medical tasks, the effect is small and not significant: −0.5 to +2.3 points, with the largest (+2.3) in the progressive RetinaMNIST pipeline.

### 4.5.2 Representation similarity

**Table 4.5.** Standard-attention students: ECE (%) / linear CKA with the teacher's last-block mean-patch features. ECE is not defined for the multi-label ChestMNIST.

| Dataset | CE | direct, output | direct, output + feature | progressive, output + feature |
|---|---|---|---|---|
| CIFAR-100 | 25.5 / 0.19 | 14.9 / 0.20 | 11.1 / 0.43 | 17.9 / 0.43 |
| Tiny-ImageNet | 19.4 / 0.12 | 10.3 / 0.12 | 7.5 / 0.29 | 14.5 / 0.30 |
| ChestMNIST | – / 0.26 | – / 0.34 | – / 0.82 | – / 0.74 |
| DermaMNIST | 5.6 / 0.56 | 6.1 / 0.60 | 6.4 / 0.61 | 6.7 / 0.60 |
| RetinaMNIST | 22.0 / 0.37 | 19.8 / 0.45 | 17.3 / 0.57 | 14.9 / 0.64 |

![Figure 4.2: Linear CKA between student and teacher pooled features on the CIFAR-100 test set (CLS and mean-patch tokens at the middle and last block).](../../analysis/figures/cka_cifar100.png)

Feature hints are what make the student's representation resemble the teacher's (Table 4.5, Figure 4.2). Output-only KD leaves the last-block CKA at the supervised level on CIFAR-100 (0.20 vs. 0.19) and Tiny-ImageNet (0.12 vs. 0.12). Output + feature KD more than doubles it (0.43 and 0.29) and raises it from 0.26 to 0.82 on ChestMNIST. On DermaMNIST, CKA is high for all students (0.56–0.61), which suggests that the dermoscopy features are easy to learn from the data alone. Progressive students reach a CKA similar to that of direct students, although they never see the teacher. The assistant transmits the teacher's *representation*, but less of its *decision function*.

### 4.5.3 Attention transfer (ablation A2)

**Table 4.6.** Ablation A2 (CIFAR-100, top-1 %, 2 seeds): CLS-attention transfer added to output + feature KD.

| Strategy | Output + feature | Output + feature + AT | Gain |
|---|---|---|---|
| direct | 61.9 ± 0.2 | **64.3 ± 0.1** | +2.4 |
| progressive | 58.1 ± 0.7 | 60.9 ± 0.2 | +2.8 |

Matching the teacher's last-block CLS attention map adds a further 2.4 points to direct and 2.8 points to progressive feature KD (Table 4.6). The resulting 64.3% is the best student of the study, 2.2 points above the feature-distilled 10.7M assistant. The gap between the strategies remains (−3.4 points).

### 4.5.4 Answer to RQ2

Hidden-feature supervision improves logit distillation substantially and significantly on natural images, in both pipelines, and attention-map transfer adds to it. On the medical datasets the improvement is small and not significant. H2 is supported for natural images and not supported for medical images (Section 4.11).

## 4.6 RQ3: Efficient-Attention Students

### 4.6.1 Accuracy

With the same distillation, **Linformer** students lose 0.8–1.4 points against standard attention on CIFAR-100 and Tiny-ImageNet ($p < 0.01$) and are on a par on ChestMNIST (−0.5 and −0.1, not significant). On DermaMNIST, the only dataset with 256 tokens, the direct Linformer student loses 4.9 points; there, $k = 64$ compresses the sequence four-fold, against $k = 16$ for 64 tokens. The progressive Linformer student loses only 1.6 points. **Performer** students lose 4.7–5.9 points on the natural datasets and 2.2–3.2 points on DermaMNIST. Distillation helps both efficient students as much as the standard one: they close a similar fraction of the teacher–student gap (Table 4.10). On RetinaMNIST, no attention difference is significant, and the efficient students are nominally *better*, which reflects the noise of a 400-image test set rather than an advantage.

### 4.6.2 Rank and number of features (ablation A4)

**Table 4.7.** Ablations A3 and A4 (CIFAR-100, seed 0, top-1 %; bootstrap 95% CI about ±1.0 point). Defaults: $T = 4$, $k = 16$, $m = 64$.

| Sweep | Values | Top-1 per value |
|---|---|---|
| A3: temperature $T$ (direct output KD) | 1 / 2 / 4 / 8 | 55.62 / 55.96 / 56.49 / 56.35 |
| A4: Linformer rank $k$ (direct feature KD) | 8 / 16 / 32 / 64 | 59.91 / 60.84 / 61.54 / 61.77 |
| A4: Performer features $m$ (direct feature KD) | 16 / 32 / 64 / 128 | 57.70 / 55.47 / 55.61 / 57.37 |

Linformer accuracy rises steadily with the rank (Table 4.7). At $k = 64$, which is full rank for 64 tokens, it reaches 61.77%, the accuracy of the standard student with the same seed (61.65%). The Linformer deficit is therefore a rank effect. Performer accuracy varies non-monotonically with the number of random features (55.5–57.7%), within about two bootstrap half-widths, and stays about 4 points or more below standard attention for every $m$. More random features do not close the gap.

### 4.6.3 Efficiency

**Table 4.8.** Efficiency at CIFAR-100 resolution (students and TA: 64 tokens; teacher: $224^2$, 196 tokens). FLOPs count a multiply–add as two. T4: fp16, batch-1 latency and throughput at batch 256 (teacher: 32). CPU: fp32, batch 1, 4 threads on the laptop. Train memory: peak T4 memory for one step at batch 256.

| Model | Params (M) | Size (MB) | GFLOPs | T4 latency (ms) | T4 throughput (img/s) | CPU latency (ms) | Train memory (MB) |
|---|---|---|---|---|---|---|---|
| Teacher ViT-B/16 | 85.88 | 327.7 | 35.13 | 9.74 | 331 | 420.1 | 2258 |
| Teacher assistant | 10.73 | 41.0 | 1.42 | 2.91 | 6,087 | 33.6 | 1451 |
| Student, standard | 2.71 | 10.4 | 0.37 | 2.95 | 14,286 | 10.0 | 728 |
| Student, Linformer | 2.72 | 10.4 | 0.36 | 4.38 | 13,031 | 8.4 | 819 |
| Student, Performer | 2.71 | 10.5 | 0.38 | 10.68 | 6,233 | 16.9 | 1277 |

At the 64-token resolution of CIFAR-100, the student needs 95× fewer FLOPs than the teacher, is 42× faster on the laptop CPU (10.0 vs. 420 ms), has 43× higher T4 throughput and is 32× smaller on disk (Table 4.8). Batch-1 GPU latency improves only 3.3×, because a 3 ms forward pass of a small model is dominated by kernel-launch overhead. At this sequence length, linear attention brings no benefit. Linformer is on a par with fused softmax attention (8.4 vs. 10.0 ms on the CPU, 4.4 vs. 3.0 ms on the T4). Performer is 1.7× (CPU) to 3.6× (T4) slower, with half the throughput, because its random-feature map adds work that only pays off at long sequences.

### 4.6.4 Attention scaling

**Table 4.9.** Attention-scaling benchmark: batch-1 latency (ms) of a full 6-block, $d = 192$ student as a function of the number of tokens. Linformer $k = 64$, Performer $m = 64$. Naive: standard attention that materialises the $n \times n$ matrix.

| Device | Attention | 64 | 256 | 1024 | 4096 |
|---|---|---|---|---|---|
| Laptop CPU (fp32) | standard, fused | 5.2 | 13.8 | 71.9 | 672.0 |
| | standard, naive | 5.7 | 15.6 | 125.6 | 1564.7 |
| | Linformer | 6.1 | 13.9 | **46.2** | **208.5** |
| | Performer | 8.1 | 17.8 | 60.7 | 250.6 |
| T4 (fp16) | standard, fused | **3.0** | **3.4** | **3.4** | 9.8 |
| | standard, naive | 4.3 | 4.7 | 4.5 | 41.5 |
| | Linformer | 5.0 | 4.5 | 4.5 | **6.4** |
| | Performer | 8.6 | 8.8 | 8.4 | 10.6 |
| A100 (fp16) | standard, fused | **3.3** | **3.4** | **3.3** | **3.5** |
| | standard, naive | 4.6 | 4.6 | 4.7 | 8.9 |
| | Linformer | 4.9 | 4.9 | 4.8 | 5.1 |
| | Performer | 9.1 | 9.0 | 9.4 | 9.7 |

![Figure 4.3: Batch-1 latency versus sequence length for naive and fused softmax attention, Linformer and Performer, on the laptop CPU, the T4 GPU and the A100 GPU.](../../analysis/figures/attention_scaling.png)

The scaling benchmark (Table 4.9, Figure 4.3) locates the crossover. On the **laptop CPU**, Linformer and Performer overtake fused softmax attention between 256 and 1024 tokens. At 1024 tokens Linformer is 1.6× and Performer 1.2× faster; at 4096 tokens they are 3.2× and 2.7× faster, and 7.5× and 6.2× faster than naive attention. On the **T4**, fused attention is so efficient that its latency is flat up to 1024 tokens; only at 4096 tokens is Linformer faster (6.4 vs. 9.8 ms), while Performer remains slower. On the **A100**, fused attention stays flat at 3.3–3.5 ms up to 4096 tokens, and neither linear variant is ever faster. Naive attention, by contrast, grows to 41.5 ms on the T4 and 1.56 s on the CPU. The efficiency gains of linear attention are therefore real, but only on CPU-class hardware and for sequences beyond about 1000 tokens. On GPUs with fused kernels, exact attention is the faster choice at the sequence lengths of typical image classifiers.

### 4.6.5 Answer to RQ3

Linformer students retain the distilled accuracy within about one point at short sequences, and reach parity at full rank. They lose more when the rank is small relative to the sequence (DermaMNIST), unless they are distilled progressively. Performer students lose 2–6 points. Both save latency only on CPUs and beyond about 1000 tokens. H3 is therefore supported for Linformer on CPUs at long sequences, and not supported at the short sequences of the main experiments or on GPUs.

## 4.7 RQ4: Natural versus Medical Images

**Table 4.10.** Fraction of the teacher–student gap closed, $G = (S_{\text{KD}} - S_{\text{CE}}) / (T - S_{\text{CE}})$ (%), by output + feature KD, for each attention type and strategy.

| Dataset | Std direct | Std progressive | Lin direct | Lin progressive | Perf direct | Perf progressive |
|---|---|---|---|---|---|---|
| CIFAR-100 | 20 | 10 | 17 | 9 | 20 | 12 |
| Tiny-ImageNet | 14 | 14 | 14 | 14 | 13 | 12 |
| ChestMNIST | 79 | 84 | 71 | 81 | 74 | 84 |
| DermaMNIST | 10 | 7 | 1 | 20 | 8 | 13 |
| RetinaMNIST | 1 | 23 | 19 | 26 | 23 | 26 |

**Table 4.11.** Secondary clinical metrics of standard-attention students (mean ± std over seeds).

| Metric | CE | direct, output | progressive, output | direct, output + feature | progressive, output + feature |
|---|---|---|---|---|---|
| DermaMNIST macro-F1 | 59.3 ± 0.9 | 60.5 ± 1.9 | 60.0 ± 0.8 | **61.8 ± 0.5** | 61.0 ± 0.5 |
| DermaMNIST balanced accuracy | 58.0 ± 0.9 | 59.8 ± 2.1 | 58.6 ± 0.8 | **60.5 ± 0.9** | **60.5 ± 0.7** |
| RetinaMNIST QWK | 0.465 ± 0.029 | 0.476 ± 0.052 | 0.465 ± 0.047 | 0.470 ± 0.085 | **0.550 ± 0.009** |
| RetinaMNIST macro-F1 | 34.5 ± 2.3 | 33.1 ± 5.0 | 34.6 ± 2.0 | 33.4 ± 2.1 | **37.4 ± 1.0** |
| ChestMNIST mAP | 11.7 ± 0.4 | 16.3 ± 0.1 | 16.5 ± 0.0 | 16.7 ± 0.2 | **17.3 ± 0.1** |

The medical datasets behave differently from the natural ones in three ways.

1. **The size of the KD effect depends on the training-set size, not on the domain.** ChestMNIST, with 78,000 training images, behaves like the natural datasets: KD improves the AUROC by 5.7–7.7 points, and the student closes 71–84% of the gap to the teacher (Table 4.10), far more than on CIFAR-100 (20%) or Tiny-ImageNet (14%). The teacher itself is only 1.4–1.8 AUROC points ahead of the student on this task. On the small DermaMNIST (7,000 images) and RetinaMNIST (1,080 images), KD adds only 0.1–3.2 points, and only one of these differences is significant. A ViT trained from scratch on so few images absorbs little of the teacher's function within the budget.
2. **The ranking of strategies changes.** Where direct KD transfers a lot (natural images), progressive KD is worse. Where it transfers little (DermaMNIST, RetinaMNIST), progressive KD is neutral or better. On ChestMNIST, the assistant is nearly as good as the teacher (78.7 vs. 79.8 AUROC), and progressive KD closes the most gap for every attention type.
3. **Feature hints matter less.** Their effect on medical images is not significant, and on DermaMNIST the representation similarity is high even without them.

On the clinical metrics (Table 4.11), distillation improves the ChestMNIST mAP from 11.7 to 17.3 and the DermaMNIST macro-F1 from 59.3 to 61.8 and balanced accuracy from 58.0 to 60.5. On RetinaMNIST, progressive feature KD gives the highest quadratic-weighted $\kappa$ (0.550 vs. 0.465 for CE) and macro-F1 (37.4 vs. 34.5), with by far the smallest seed-to-seed variance (±0.009 vs. ±0.03–0.09). On this task, the smoother targets of the assistant appear to stabilise training. All medical students remain far below the full-resolution clinical state of the art, which the low MedMNIST resolutions and the from-scratch students do not aim to reach.

**Answer to RQ4.** The conclusions for RQ2 and RQ3 hold across domains in sign, but their size depends on the amount of training data. The conclusion for RQ1 changes: progressive KD is harmful on the large natural datasets and neutral to helpful on the small medical datasets.

## 4.8 Calibration

Distillation also improves calibration on the natural datasets (Table 4.5). Supervised students are severely overconfident: ECE is 25.5 on CIFAR-100 and 19.4 on Tiny-ImageNet, because the long schedule drives the training loss towards zero. Direct output + feature KD reduces the ECE to 11.1 and 7.5, close to the teacher's 9.1 and 8.8. Progressive students are less well calibrated (17.9 and 14.5): they inherit the overconfidence of their assistants, whose ECE is 13.3 (CIFAR-100) and 13.1 (Tiny-ImageNet). On DermaMNIST, all students are already well calibrated (ECE 5.6–6.7). On RetinaMNIST, the progressive student is the best calibrated (14.9 vs. 22.0 for CE).

## 4.9 Temperature (Ablation A3)

The KD temperature has little influence (Table 4.7). For $T = 2$, 4 and 8, accuracy lies within 0.5 points, which is inside the bootstrap interval. $T = 1$ is the worst (55.6%), consistent with the role of softened targets in transferring the teacher's "dark knowledge". The default $T = 4$ is the best value.

## 4.10 Accuracy–Efficiency Trade-off

![Figure 4.4: Primary metric versus parameters (log scale) on the five datasets. Colours: attention type; circles: CE; squares: direct KD; triangles: progressive KD; faded markers: output-only knowledge; large markers: teacher assistants; star: teacher.](../../analysis/figures/pareto_params.png)

Figure 4.4 shows that, at a fixed parameter budget, the distillation protocol moves the student by more than the four-fold increase in parameters from student to assistant. On CIFAR-100, DermaMNIST and RetinaMNIST, the best 2.7M student beats the best 10.7M assistant. On Tiny-ImageNet and ChestMNIST, it trails it by only 2.5 points and 0.3 AUROC points. On CIFAR-100, the Pareto front consists of the nano student with direct feature KD (58.2%, 0.85M), the standard student with direct feature KD and attention transfer (64.3%, 2.7M) and the teacher. For CPU deployment at short sequences, the directly distilled Linformer student is a close alternative (60.6%, 8.4 ms).

## 4.11 Summary of the Hypotheses

**Table 4.12.** Verdict on the hypotheses of Section 1.5. A hypothesis is supported for a dataset when the predicted effect is significant after correction.

| Hypothesis | Natural images | Medical images | Verdict |
|---|---|---|---|
| **H1.** Progressive KD outperforms direct KD at large capacity gaps. | Opposite: progressive significantly worse on CIFAR-100 (4/4) and for the nano student; equal on Tiny-ImageNet. | Neutral: positive but mostly non-significant; significant for Linformer on DermaMNIST (+3.0) and ChestMNIST (+0.8). | **Not supported.** Progressive KD helps only to bridge an architectural mismatch on small datasets. |
| **H2.** Output + feature KD outperforms output-only KD and raises CKA. | Supported: +2.3 to +5.5 points, all $p < 10^{-3}$; CKA doubled. | Not significant (−0.5 to +2.3); CKA raised on ChestMNIST and RetinaMNIST. | **Supported for natural images**; not for small medical datasets. |
| **H3.** Linformer / Performer deliver substantial efficiency gains at a small accuracy cost. | Linformer −0.8 to −1.4 points; Performer −4.7 to −5.9. | Linformer −0.1 to −4.9; Performer −0.3 to −3.2. | **Partly supported**: for Linformer, on CPUs and beyond about 1000 tokens (3.2× faster at 4096 tokens); not at 64–256 tokens or on GPUs; not for Performer. |

## 4.12 Chapter Summary

Across 177 runs, direct distillation with pooled-feature hints was the most reliable way to compress the 86M-parameter ViT-B/16 into a 2.7M-parameter student. It gained 7.6 points over supervised training on both natural datasets and 6.7 AUROC points on ChestMNIST, closed 14–79% of the teacher–student gap, and halved the calibration error on natural images. Attention transfer added another 2.4 points on CIFAR-100. Progressive distillation through a ViT assistant trained from scratch did not help. It was 0.7–3.8 points worse on CIFAR-100, even at 100× compression, equal on Tiny-ImageNet, and neutral on the medical tasks, with the exception of the Linformer student on DermaMNIST (+3.0 points). Linformer students retained the distilled accuracy within about one point at short sequences, and Performer students lost 2–6 points. Linear attention paid off in latency only on the CPU and beyond about 1000 tokens. Chapter 5 interprets these results and derives guidelines.

# Chapter 5: Discussion

## 5.1 Introduction

Chapter 4 reported what happened. This chapter discusses why, and what it means for practice. Section 5.2 interprets the strategy results (RQ1, H1), Section 5.3 the knowledge-type results (RQ2, H2) and Section 5.4 the efficient-attention results (RQ3, H3). Section 5.5 compares the natural and medical domains (RQ4). Section 5.6 answers RQ5 with practical guidelines, Section 5.7 relates the findings to the literature, and Section 5.8 discusses threats to validity.

## 5.2 Why Progressive Distillation Did Not Help

### 5.2.1 The assistant is not a better teacher

The premise of teacher-assistant distillation [@mirzadeh2020takd] is that the assistant is a *better teacher* for the student than the large model, because it is closer in capacity and its function is easier to imitate. Two conditions must hold for this to work: the student must be unable to absorb the teacher directly, and the assistant must transmit more of the teacher's function than the student would absorb on its own. In our setting, neither condition holds on the natural datasets.

First, the directly distilled student does absorb the teacher. It closes 14–20% of the gap on the natural datasets, and the capacity-gap argument of Cho and Hariharan [@cho2019efficacy], that a too-strong teacher produces targets that the student cannot fit, would predict the opposite. Second, the assistant is barely more accurate than the student it is supposed to teach (Table 4.1). On CIFAR-100, the feature-distilled assistant reaches 62.1%, against 61.9% for the student, despite four times as many parameters. On DermaMNIST it is 1.8 points *less* accurate. A ViT assistant trained from scratch, for the same short budget and on the same small dataset as the student, is limited by data and schedule, not by capacity, as the data hunger of ViTs predicts [@touvron2021deit; @steiner2022augreg]. Without distillation, the larger model is even worse than the student (TA-CE: 47.4% vs. 54.3%), because it overfits more.

A progressive student therefore learns from an intermediary that holds less of the teacher's function than the student could have obtained directly. The two-step chain loses information at each step. The loss is largest for feature knowledge: the hints then come from the assistant's 384-dimensional features, which are themselves an imperfect, distilled copy of the teacher's, rather than from the teacher's own pretrained representation. This explains the strategy × knowledge interaction of Table 4.3: progressive KD costs 0.7 points with output knowledge and 3.4–3.8 points with feature knowledge on CIFAR-100.

### 5.2.2 A larger capacity gap does not reverse the result

H1 predicted that progressive KD should matter more for the nano student, which is about 100× smaller than the teacher. It does not (Table 4.4). Progressive KD remains 0.6 and 2.7 points worse, almost the same deficit as for the 32× student. What limits the progressive chain is the quality of the assistant, not the size of the gap. A larger gap would help progressive KD only if the assistant were substantially better than the student could become on its own, for example through pretraining or a much longer schedule.

### 5.2.3 When progressive distillation helps

The exceptions are informative. Progressive KD helps the Linformer student on DermaMNIST by 3.0 points and the Linformer student on ChestMNIST by 0.8 points, and it is neutral to positive throughout the medical datasets. Three mechanisms are plausible.

1. **Architectural and input mismatch.** On DermaMNIST, a direct Linformer student must match the features of a teacher that uses exact attention over 196 tokens at $224^2$, with a rank-64 approximation over 256 tokens at $128^2$. Direct KD gives it nothing over supervised training (75.3% vs. 75.2%). The assistant uses exact attention on the student's own input, so its features are produced by a function much closer to what the student can represent. In this case, the relevant gap is not one of size but of *architecture and input*. Bridging that gap is a role that the assistant can fill even when it is not more accurate than the student.
2. **Small data.** On DermaMNIST and RetinaMNIST, direct KD transfers little (0.1–3.2 points). When there is little to lose, the information loss of the chain matters less, while the assistant's softer, lower-entropy targets may act as a regulariser. The markedly lower variance and better calibration of the progressive RetinaMNIST students (QWK 0.550 ± 0.009 vs. 0.470 ± 0.085; ECE 14.9 vs. 17.3) support this interpretation.
3. **A strong assistant.** On ChestMNIST, the assistant is almost as good as the teacher (78.7 vs. 79.8 AUROC), and progressive KD closes the most gap for every attention type (Table 4.10). This is the one dataset on which the TAKD premise, a strong intermediate teacher, holds.

These three cases suggest a refined version of H1. An assistant pays off when it bridges an architectural mismatch, when the dataset is small, or when it is itself nearly as strong as the teacher. It does not pay off merely because the capacity gap is large.

## 5.3 Why Feature Hints Work

Pooled-feature hints provide most of the distillation gain on natural images (57–72%) and are the main driver of representation similarity (Table 4.5). Three properties make them effective here. First, they supervise the student at two depths, so they shape the intermediate representation and not just the output. Second, they are *pooled*. Matching the CLS and mean-patch tokens sidesteps the different token counts of teacher and student (196 vs. 64 or 256) and the need to align spatial positions, while still carrying the teacher's ImageNet-21k representation. Third, layer normalisation on both sides makes the loss scale-free, which matters when the teacher is pretrained and the student starts from random initialisation.

Logit matching alone transfers the teacher's decision but not its representation: output-only KD does not raise the CKA above the supervised level. A pretrained teacher's representation is, however, its most valuable asset for a student trained from scratch on a small dataset. Feature hints transfer it directly. The additional gain from attention transfer (+2.4 points) suggests that the teacher's spatial attention pattern, which encodes where the object is, is a further useful signal that pooled features discard.

On the small medical datasets, feature hints do not help significantly. On DermaMNIST, the CKA between student and teacher is already high without them (0.56). The dermoscopy representation appears to be easy to learn from the data, or limited by the amount of data rather than by guidance.

## 5.4 Efficient Attention in Practice

The accuracy results separate the two efficient mechanisms clearly. Linformer's low-rank projection costs about one point at 64 tokens and reaches parity at full rank (Table 4.7). The deficit is a rank effect, and it grows when the sequence is compressed more strongly, as on DermaMNIST (256 tokens to 64). Performer's random-feature estimate of the softmax kernel costs 2–6 points at every number of features. Its error does not decrease monotonically with $m$, which points to optimisation noise from the random features (redrawn during training) rather than to estimation error alone. For distilled ViT students at these resolutions, Linformer is the better approximation.

The efficiency results are sobering. At the 64–256 tokens of image classifiers at common resolutions, linear attention is not faster. On GPUs, fused exact-attention kernels make softmax attention effectively free up to about 1000 tokens (T4) or 4096 tokens (A100), and the extra projections of the linear variants add latency. On a CPU, Linformer becomes faster only beyond about 1000 tokens, and is 3.2× faster at 4096. Linear attention therefore pays off for long sequences, at high resolutions, with small patches or for dense prediction, on CPU-class edge hardware. It does not pay off for low-resolution classification on GPUs. This agrees with the observation that IO-aware exact attention has changed the practical trade-off [@dao2022flashattention].

## 5.5 Natural versus Medical Images

The domain comparison yields a nuanced answer to RQ4. The *direction* of the knowledge-type and attention effects carries over to medical images, but their *magnitude* depends on the amount of training data. The large ChestMNIST (78,000 images) behaves like the natural datasets: distillation is very effective and the student almost reaches the teacher. On the small DermaMNIST and RetinaMNIST, distillation helps little, because a ViT trained from scratch on 1,000–7,000 images cannot absorb much of any teacher within the budget.

For practitioners in medical imaging, this has two implications. First, on small datasets, a compact ViT trained from scratch is the bottleneck; a pretrained compact student, or self-supervised pretraining on unlabelled medical images, is likely to matter more than the choice of distillation protocol. Second, on small datasets, progressive distillation is harmless and can stabilise training, which makes it a reasonable choice when the student architecture differs strongly from the teacher.

The medical results must be read against the limitations of the data (Section 5.8). MedMNIST images are low-resolution, two of the image sources differ from the proposal, and RetinaMNIST's 400-image test set gives wide confidence intervals.

## 5.6 Practical Guidelines (RQ5)

From the results, we derive the following recommendations for compressing ViTs by distillation.

1. **Distil directly from the strongest available teacher, with cached, view-consistent targets.** The view-bank protocol makes this cheap: the teacher is run once, and every student run costs the same as supervised training.
2. **Always add pooled-feature hints, and attention transfer for standard-attention students.** They are cheap (two linear projectors, discarded after training) and give most of the gain on natural images (+4–6 points, and +2.4 more for attention transfer).
3. **Do not insert a teacher assistant trained from scratch** unless (a) it is substantially more accurate than the student can become on its own, (b) the student's architecture or input differs strongly from the teacher's, or (c) the dataset is small. In case (b) or (c), progressive KD is neutral to helpful; otherwise it costs up to 3.8 points.
4. **Choose the attention mechanism by hardware and sequence length.** On GPUs, use fused softmax attention. On CPUs, use Linformer with a rank of at least $n/4$ for sequences beyond about 1000 tokens. Prefer Linformer to Performer for distilled students.
5. **Use distillation as a calibration method on large datasets.** Directly distilled students halve the expected calibration error of supervised students, which matters in clinical decision support.
6. **On small medical datasets, invest in the student's initialisation** (pretraining) before tuning the distillation protocol.

At the 2.7M-parameter budget, the recommended configuration (standard attention, direct output + feature KD with attention transfer) reaches 64.3% on CIFAR-100. That is 10 points above supervised training and 2.2 points above an assistant four times its size, with 95× fewer FLOPs and 42× lower CPU latency than the teacher.

## 5.7 Relation to Prior Work

The results qualify, for ViTs, the teacher-assistant findings obtained with CNNs [@mirzadeh2020takd; @son2021dgkd]. In those studies, the assistants are CNNs that train well from scratch on the same data, so they are genuinely better teachers than the large model for a small student. ViTs trained from scratch on small datasets lack this property, and the assistant inherits the student's data limitation. The results agree with Beyer et al. [@beyer2022patient], in that consistent views are cheap to obtain with caching and that the student remains far below the teacher at short schedules. They also agree with Stanton et al. [@stanton2021does], in that the students match their teachers' representations (high CKA) much better than their decisions. Finally, they confirm the effectiveness of feature hints [@romero2015fitnets] and attention transfer [@zagoruyko2017attention] for transformer students, and extend the efficient-attention distillation findings from NLP [@brown2023efficient] to vision. Linformer distils well and Performer less well, and both pay off only at long sequences.

## 5.8 Threats to Validity

**Internal validity.** All configurations of a dataset share the same view bank, caches, hyper-parameters and budget, and runs with the same seed are paired, so differences between configurations are attributable to the factors studied. The final-epoch model is reported and the test set is never used for selection. The hyper-parameters (learning rate, $\alpha$, $\beta$, $T$) were not tuned per configuration. A configuration that needs different settings, for example a higher feature weight for progressive students, may be disadvantaged. The temperature ablation shows little sensitivity to $T$. Several runs were interrupted by runtime disconnects and resumed from their last checkpoint; resumption restores the optimiser and random-number-generator states, so these runs are equivalent to uninterrupted ones up to floating-point non-determinism.

**Statistical validity.** Three seeds (two for Tiny-ImageNet and ChestMNIST) give limited power for seed-level tests. Per-sample McNemar tests on 10,000–22,000 test images compensate on the large datasets, but not for ChestMNIST, whose multi-label predictions require the underpowered $t$-test. On RetinaMNIST, 400 test images give bootstrap intervals of about ±5 points, so its results are indicative only. Holm correction within each dataset controls the family-wise error.

**Construct validity.** The budgets are short by the standards of ViTs trained from scratch (15–100 epochs), so absolute accuracies are far below those of long recipes. A much longer-trained or pretrained assistant might change the ranking of the strategies; we discuss this as future work. The teacher sees low-resolution images upsampled to $224^2$, which limits its accuracy, especially on RetinaMNIST (62.3%). The view bank excludes fresh random crops and mixing augmentations, which would make distillation more effective [@beyer2022patient].

**External validity.** We study one teacher, one assistant and one plain-ViT family, and two efficient-attention mechanisms. Hierarchical students (Swin, TinyViT), several assistants, other attention mechanisms (Nyströmformer [@xiong2021nystromformer]) and higher resolutions may behave differently. The medical datasets are low-resolution MedMNIST versions, and two use a different image source than proposed (HAM10000 instead of ISIC 2019, DeepDRiD instead of APTOS 2019). The absolute medical results are therefore not comparable with clinical systems. Latency was measured with PyTorch on a T4 GPU and a laptop CPU, not on mobile accelerators or with quantised runtimes.

## 5.9 Chapter Summary

Progressive distillation did not help, because a ViT assistant trained from scratch is not a better teacher than the pretrained model. It helps only when it bridges an architectural mismatch, on small datasets or when it is itself strong. Feature hints work because they transfer the pretrained representation that logit matching leaves behind. Linformer is the better linear approximation for distillation, but linear attention pays off only on CPUs at long sequences. The size of every effect depends on the amount of training data more than on the domain. The resulting guidelines recommend direct distillation from the strongest teacher with pooled-feature hints and attention transfer, fused exact attention on GPUs and Linformer on CPUs for long sequences.

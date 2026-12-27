# Chapter 6: Conclusion and Future Work

## 6.1 Summary of the Work

This thesis studied how to compress Vision Transformers by knowledge distillation, so that they can run on hardware with limited memory, compute and energy, such as edge and point-of-care devices. It asked whether progressive distillation through a teacher assistant improves on direct distillation, whether hidden-feature supervision adds to logit matching, whether students with linear-complexity attention retain the distilled knowledge, and whether the answers hold for both natural and medical images.

To answer these questions, the thesis designed a controlled factorial study. An ImageNet-21k pretrained ViT-B/16 teacher (86M parameters) was compressed 32× into a 2.7M-parameter plain-ViT student, directly or through a 10.7M-parameter assistant, with output or output + feature knowledge, and with standard, Linformer or Performer attention. Supervised baselines, two or three seeds and four ablations completed the design, for a total of 177 assistant and student runs on CIFAR-100, Tiny-ImageNet, ChestMNIST, DermaMNIST and RetinaMNIST. A cached view-bank protocol made the study affordable: a fixed bank of augmented views is generated once, and the teacher's and assistant's logits, pooled features and attention maps are cached on it, so teacher and student always see the same view and the teacher is never run during student training. All runs were evaluated with predictive, clinical, calibration, representational and efficiency metrics, and compared with paired, per-sample significance tests and multiple-comparison correction.

## 6.2 Main Findings

1. **Direct distillation with pooled-feature hints is the most reliable recipe (RQ2).** It improved the student by 7.6 points over supervised training on CIFAR-100 and Tiny-ImageNet and by 6.7 AUROC points on ChestMNIST, closed up to 79% of the teacher–student gap and halved the calibration error on natural images. Feature hints provided 57–72% of the gain and doubled the representational similarity to the teacher. Attention-map transfer added a further 2.4 points, for a best student of 64.3% on CIFAR-100: 2.2 points above an assistant four times its size, with 95× fewer FLOPs and 42× lower CPU latency than the teacher.
2. **Progressive distillation through an assistant trained from scratch does not help (RQ1).** It was significantly worse than direct distillation on CIFAR-100 (by 0.7–3.8 points), equal on Tiny-ImageNet and roughly neutral on the medical datasets. A larger capacity gap (the 100× nano student) did not reverse this. The reason is that a ViT assistant trained from scratch is barely more accurate than the student it teaches. Progressive distillation helped only where the assistant bridged an architectural and input mismatch (the Linformer student on DermaMNIST, +3.0 points) or was nearly as strong as the teacher (ChestMNIST). Hypothesis H1 is not supported.
3. **Linformer distils well, Performer less so, and linear attention pays off only at long sequences on CPUs (RQ3).** Linformer students stayed within about one point of standard attention at 64 tokens and reached parity at full rank. Performer students lost 2–6 points. At the 64–256 tokens of the main experiments, neither was faster than fused softmax attention. On the laptop CPU, Linformer was 1.6× faster at 1024 tokens and 3.2× at 4096. On GPUs, fused exact attention remained as fast or faster up to 1024 tokens (T4) and 4096 tokens (A100). Hypothesis H3 is supported only for Linformer on CPUs at long sequences.
4. **The size of the effects depends on the amount of data more than on the domain (RQ4).** ChestMNIST (78,000 training images) behaved like the natural datasets. On the small DermaMNIST and RetinaMNIST, distillation helped little, and progressive distillation was harmless and stabilised training. Hypothesis H2 is supported for natural images but not for the small medical datasets.
5. **Guidelines (RQ5).** Distil directly from the strongest teacher with view-consistent cached targets. Add pooled-feature hints and attention transfer. Insert an assistant only if it is much stronger than the student, bridges an architectural mismatch or the dataset is small. Use fused exact attention on GPUs and Linformer on CPUs for sequences beyond about 1000 tokens.

## 6.3 Contributions

The thesis makes the following contributions:

- a controlled, cross-domain factorial study of distillation strategy, knowledge type and student attention for ViT compression, with 177 runs, paired significance tests and clinical metrics;
- the consistent offline view-bank protocol, which makes such a study feasible on free-tier and small paid cloud GPUs;
- the first systematic evaluation, to our knowledge, of Linformer and Performer ViT students under direct and progressive distillation, together with an attention-scaling benchmark on CPU and GPU;
- evidence-based practical guidelines and an open, fully reproducible codebase in which every table and figure is regenerated from per-run result files.

A paper based on this work, *Progressive Knowledge Distillation with Efficient Attention for Compressing Vision Transformers: A Cross-Domain Study on Natural and Medical Images*, has been prepared in the Springer LNCS format.

## 6.4 Limitations

The study was carried out under a limited compute budget, which shaped several design decisions (Section 3.12). Training schedules are short, so absolute accuracies are below those of long recipes. Tiny-ImageNet and ChestMNIST have two seeds. The medical datasets are the low-resolution MedMNIST versions, two with a different image source than proposed. The student family is limited to plain ViTs and a single assistant. Latency was measured on a T4 GPU, an A100 GPU and a laptop CPU, not on mobile accelerators. These limitations are discussed in detail in Section 5.8.

## 6.5 Future Work

Several directions follow directly from the findings.

1. **Stronger assistants.** The central negative result concerns assistants trained from scratch. Pretrained assistants (for example, a ViT-S/16 pretrained on ImageNet), assistants trained much longer than the student, or several assistants as in DGKD [@son2021dgkd] would test whether progressive distillation helps when its premise, a better intermediate teacher, holds.
2. **Architecture-bridging assistants.** The DermaMNIST Linformer result suggests using an assistant whose architecture and input match the student's, for example an assistant that uses the student's resolution and token count but exact attention. This could be studied systematically for hybrid and mobile students.
3. **Pretrained and self-supervised students for medical imaging.** On small medical datasets, the student trained from scratch is the bottleneck. Self-supervised pretraining on unlabelled medical images, or distillation into a pretrained compact student, is likely to matter more than the protocol.
4. **Higher resolution and dense prediction.** Linear attention pays off only beyond about 1000 tokens. Full-resolution medical images (ChestX-ray14 at $1024^2$, ISIC 2019, APTOS 2019), segmentation and detection are the settings where efficient-attention students should be evaluated next.
5. **Hardware-aware deployment.** Combining distillation with quantisation [@jacob2018quantization] and pruning [@han2016deepcompression], and measuring latency and energy on mobile accelerators and embedded GPUs, would complete the path from a distilled student to a deployed model.
6. **Longer schedules and richer augmentation.** Function matching with fresh crops and mixing augmentations [@beyer2022patient], at longer schedules, would show how far the gap between student and teacher can be closed. A larger view bank would bring the cached protocol closer to such online matching.

## 6.6 Concluding Remarks

A small, distilled Vision Transformer can be a practical substitute for a large one. A 2.7M-parameter student, distilled directly from a pretrained ViT-B/16 with feature hints and attention transfer, is 95× cheaper than its teacher, better calibrated than a supervised model and more accurate than an assistant four times its size. The intuitive idea of bridging a large gap with an intermediate assistant did not survive a controlled test for ViTs trained from scratch: what matters is the quality of the knowledge, not the number of steps through which it passes.

# Front Matter

## Title Page

**A Method for Efficient Compression of Vision Transformers using Progressive Knowledge Distillation**

A thesis submitted in partial fulfilment of the requirements for the degree of

**Master of Science in Computer Science (MSCS)**

by

**Muhammad Talha Tahir**
Registration No. 2024-MSCS-227

Supervisor: **Dr. Syed Khaldoon Khurshid**
Co-Supervisor: **Prof. Dr. Muhammad Usman Ghani Khan**

Department of Computer Science
University of Engineering and Technology (UET), Lahore, Pakistan

2026

---

## Declaration

I, Muhammad Talha Tahir (Reg. No. 2024-MSCS-227), declare that this thesis is my own work. It has not been submitted, in whole or in part, for any other degree or qualification at this or any other university. All sources used have been acknowledged.

Signature: ____________________  Date: ____________________

---

## Approval Certificate

*[Placeholder: approval page with signatures of the Supervisor, Co-Supervisor, internal and external examiners, and the Chairman of the Department, following the UET Lahore template.]*

---

## Abstract

Vision Transformers (ViTs) achieve state-of-the-art accuracy in image recognition, but their size and the quadratic cost of self-attention make them difficult to deploy on edge and point-of-care devices. Knowledge distillation (KD) trains a small student to imitate a large teacher, yet for ViTs three questions remain open: whether progressive distillation through an intermediate teacher assistant outperforms direct distillation when the compression ratio is large, whether hidden-feature supervision adds to output-logit matching, and whether students with linear-complexity attention (Linformer, Performer) retain the distilled knowledge. This thesis answers them with a controlled factorial study on two natural-image datasets (CIFAR-100, Tiny-ImageNet) and three medical tasks (multi-label chest X-ray, dermoscopic lesion and diabetic-retinopathy classification from MedMNIST). An ImageNet-21k pretrained ViT-B/16 teacher (86M parameters) is compressed 32× into a 2.7M-parameter student, directly or through a 10.7M-parameter assistant, with output or output + feature knowledge and with standard, Linformer or Performer attention. A cached view-bank protocol keeps teacher and student views consistent without running the teacher during student training, which makes 177 training runs affordable. Direct distillation with pooled-feature hints is the most reliable recipe: it improves the student by 7.6 points over supervised training on both natural datasets and by 6.7 AUROC points on chest X-rays, closes up to 79% of the teacher–student gap and halves the calibration error on natural images; attention-map transfer adds a further 2.4 points. Progressive distillation is significantly worse on CIFAR-100 (by 0.7–3.8 points), also for a 100× smaller student, and neutral on Tiny-ImageNet and the medical tasks, because an assistant trained from scratch is barely stronger than the student; it helps only where it bridges an architectural mismatch (Linformer on dermoscopy, +3.0 points). Linformer students stay within about one point of standard attention, Performer students lose 2–6 points, and linear attention is faster only on a CPU beyond about 1000 tokens (3.2× at 4096 tokens). The thesis concludes with practical guidelines for compressing ViTs by distillation.

**Keywords:** knowledge distillation; vision transformer; model compression; teacher assistant; progressive distillation; efficient attention; Linformer; Performer; medical image classification.

---

## Acknowledgements

*[Draft, for the author to personalise.]* I am deeply grateful to my supervisor, Dr. Syed Khaldoon Khurshid, and my co-supervisor, Prof. Dr. Muhammad Usman Ghani Khan, for their guidance and support throughout this research. I thank the Department of Computer Science, University of Engineering and Technology, Lahore, for its academic environment. I also acknowledge the creators of CIFAR-100, Tiny-ImageNet and MedMNIST for making their datasets public, the maintainers of PyTorch and timm, and Google Colab for the compute used in this work. Finally, I thank my family for their patience and encouragement.

---

## Table of Contents

*[Generated automatically in the final document.]*

## List of Figures

*[Generated automatically in the final document.]*

## List of Tables

*[Generated automatically in the final document.]*

---

## List of Abbreviations

| Abbreviation | Meaning |
|---|---|
| AdamW | Adam with decoupled weight decay |
| AMP | Automatic mixed precision |
| AT | Attention transfer |
| AUROC | Area under the receiver operating characteristic curve |
| BCE | Binary cross-entropy |
| CE | Cross-entropy (also: the supervised, non-distilled baseline) |
| CI | Confidence interval |
| CKA | Centred kernel alignment |
| CLS | Classification token |
| CNN | Convolutional neural network |
| CPU | Central processing unit |
| DeiT | Data-efficient image Transformer |
| DGKD | Densely guided knowledge distillation |
| DR | Diabetic retinopathy |
| ECE | Expected calibration error |
| FAVOR+ | Fast Attention Via positive Orthogonal Random features |
| FLOPs | Floating-point operations |
| FN / FP | False negative / false positive |
| fp16 / fp32 | 16-bit / 32-bit floating point |
| GELU | Gaussian error linear unit |
| GPU | Graphics processing unit |
| HSIC | Hilbert–Schmidt independence criterion |
| IN-1k / IN-21k | ImageNet-1k / ImageNet-21k |
| KD | Knowledge distillation |
| KL | Kullback–Leibler (divergence) |
| LN | Layer normalisation |
| MAC | Multiply–accumulate operation |
| mAP | Mean average precision |
| MHSA | Multi-head self-attention |
| MLP | Multi-layer perceptron |
| MSE | Mean squared error |
| NLL | Negative log-likelihood |
| NLP | Natural language processing |
| OvR | One-vs-rest |
| QWK | Quadratic-weighted Cohen's kappa |
| RAM | Random-access memory |
| RQ | Research question |
| SDPA | Scaled dot-product attention (PyTorch fused kernel) |
| TA | Teacher assistant |
| TAKD | Teacher-assistant knowledge distillation |
| TN / TP | True negative / true positive |
| ViT | Vision Transformer |

## List of Symbols

| Symbol | Meaning |
|---|---|
| $\mathcal{T}, \mathcal{A}, \mathcal{S}$ | Teacher, teacher assistant, student |
| $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^N$ | Training set of $N$ examples |
| $C$ | Number of classes / labels |
| $n$ | Number of patch tokens (excluding CLS) |
| $d, d_h, h, L$ | Embedding width, head width, number of heads, number of blocks |
| $z^f(x)$ | Logits of model $f$ on input $x$ |
| $h^f_\ell(x)$ | Token sequence after block $\ell$ of model $f$ |
| $\phi^f(x)$ | Pooled hidden features (four slots) of model $f$ |
| $a^f(x)$ | Head-averaged CLS-to-patch attention map of the last block |
| $T$ | Distillation temperature |
| $\alpha, \beta, \gamma$ | Weights of the KD, feature and attention-transfer losses |
| $V$ | Number of views per training image used from the view bank |
| $k$ | Linformer projected sequence length |
| $m$ | Number of Performer random features |
| $\sigma(\cdot)$ | Logistic sigmoid |
| $G$ | Fraction of the teacher–student gap closed by distillation |

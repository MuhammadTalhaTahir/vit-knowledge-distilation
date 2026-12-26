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

*[Placeholder: about 300 words. Write it once the results in Chapter 4 are final. It should cover the problem (ViT size and quadratic attention cost; the capacity gap in direct KD), the method (a controlled factorial study of distillation strategy × knowledge type × student attention; the consistent offline view-bank protocol; ViT-B/16 → 10.7M TA → 2.7M student), the datasets (CIFAR-100, Tiny-ImageNet, ChestMNIST, DermaMNIST, RetinaMNIST), the main quantitative findings for RQ1–RQ3 with effect sizes and significance, the cross-domain conclusion (RQ4), and the practical guidelines (RQ5).]*

**Keywords:** knowledge distillation; vision transformer; model compression; teacher assistant; progressive distillation; efficient attention; Linformer; Performer; medical image classification.

---

## Acknowledgements

*[Placeholder: acknowledgements to the supervisor, Dr. Syed Khaldoon Khurshid; the co-supervisor, Prof. Dr. Muhammad Usman Ghani Khan; the Department of Computer Science, UET Lahore; family; and providers of public datasets and compute (MedMNIST, CIFAR, Tiny-ImageNet, Google Colab).]*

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

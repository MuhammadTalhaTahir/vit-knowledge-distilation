# Chapter 3: Methodology

## 3.1 Overview

This chapter describes the method used to answer research questions RQ1–RQ5. Section 3.2 presents the research design, a controlled factorial ablation. Section 3.3 describes the datasets and Section 3.4 the preprocessing and the *view bank* used for consistent offline distillation. Section 3.5 defines the teacher, teacher-assistant and student architectures, and Section 3.6 the three attention mechanisms used in the students. Section 3.7 gives the loss functions and Section 3.8 the progressive pipeline as an algorithm. Section 3.9 details the training protocol and hyper-parameters, Section 3.10 the evaluation metrics and Section 3.11 the statistical analysis. Section 3.12 presents the complete experimental grid and the compute budget that shaped it, Section 3.13 the experimental environment and Section 3.14 the measures taken for reproducibility. Every quantity in this chapter matches the implementation in the `vitkd/` package of the project repository.

> [Figure 3.1: Pipeline overview. (a) The view bank is built once per dataset; (b) the ViT-B/16 teacher is fine-tuned and its targets are cached over the bank; (c) teacher assistants are distilled from the teacher cache and then cached in turn; (d) students with standard, Linformer or Performer attention are trained from the teacher cache (direct) or from an assistant cache (progressive), with logit, feature-hint and optional attention-transfer losses.]

### 3.1.1 Notation

Let $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^N$ be a training set with $C$ classes, where $y_i \in \{1, \dots, C\}$ for single-label (multi-class and ordinal) tasks and $y_i \in \{0,1\}^C$ for multi-label tasks. A ViT with patch size $p$ splits an $H \times H$ image into $n = (H/p)^2$ patch tokens and prepends a CLS token, giving $n+1$ tokens. It then applies $L$ pre-norm blocks of width $d$ with $h$ heads of width $d_h = d/h$. We write $\mathcal{T}$ for the teacher, $\mathcal{A}$ for the teacher assistant (TA) and $\mathcal{S}$ for the student. For a model $f$ and input $x$: $z^f(x) \in \mathbb{R}^C$ are its logits; $h^f_\ell(x) \in \mathbb{R}^{(n+1) \times d_f}$ is the token sequence after block $\ell$, with index 0 for the CLS token; $\phi^f(x)$ are its pooled hidden features (Section 3.7.4); and $a^f(x) \in \mathbb{R}^{\sqrt{n} \times \sqrt{n}}$ is the head-averaged attention of the CLS query over the patch tokens in the last block.

## 3.2 Research Design

The study is a **controlled experimental ablation**. A single family of plain ViTs is trained from scratch with identical recipes. Only the three factors of interest vary, so that differences in outcome can be attributed to them:

| Factor | Levels | Research question |
|---|---|---|
| Distillation strategy | direct ($\mathcal{T} \to \mathcal{S}$); progressive ($\mathcal{T} \to \mathcal{A} \to \mathcal{S}$) | RQ1 |
| Knowledge type | output (logits); output + feature (logits + pooled hidden states) | RQ2 |
| Student attention | standard (exact softmax); Linformer; Performer | RQ3 |
| Domain | natural (CIFAR-100, Tiny-ImageNet); medical (ChestMNIST, DermaMNIST, RetinaMNIST) | RQ4 |

The three phases of the approved proposal map onto these factors. **Phase 1** (output-logit KD) compares direct and progressive distillation with output knowledge. **Phase 2** (output + hidden-feature KD) repeats both strategies with feature hints added. **Phase 3** (efficient attention) repeats Phase 2 with Linformer and Performer students. Each attention type also has a supervised **cross-entropy (CE) baseline** without a teacher, which measures what distillation adds.

Within the compute budget (Section 3.12), the core design is a complete $2 \times 2$ factorial (strategy × knowledge) for standard-attention students, plus a complete $3 \times 2$ factorial (attention × strategy) under output + feature knowledge. Output-only distillation of Linformer and Performer students, which would complete the full $3 \times 2 \times 2$ cube, is implemented as an optional extension (`--extended`) and was not run in the final configuration. This choice keeps every planned comparison of RQ1–RQ3 inside a complete factorial cell:

- RQ1: progressive vs. direct, for each knowledge type (standard attention) and for each attention type (feature knowledge);
- RQ2: output + feature vs. output, for each strategy (standard attention);
- RQ3: Linformer and Performer vs. standard attention, for each strategy (feature knowledge).

Four ablations probe specific mechanisms on CIFAR-100: **A1**, the capacity gap, using a nano student about 100× smaller than the teacher; **A2**, transfer of the CLS attention map on top of feature hints; **A3**, the KD temperature; and **A4**, the Linformer rank $k$ and the number of Performer random features $m$. Configurations are repeated over several seeds, and runs with the same seed are paired across configurations (Section 3.11).

## 3.3 Datasets

Five datasets are used, two natural-image benchmarks and three medical tasks that correspond to the clinical problems named in the proposal (Table 3.1).

**CIFAR-100** [@krizhevsky2009cifar] contains 60,000 colour images of $32 \times 32$ pixels in 100 classes. **Tiny-ImageNet-200** [@le2015tiny] contains 110,000 images of $64 \times 64$ pixels in 200 ImageNet classes. Neither has an official validation split with labels separate from the test set. For both, we hold out 50 images per class from the training set as a validation split, drawn with a fixed random generator (seed 0). For Tiny-ImageNet, the official labelled validation set of 10,000 images serves as the test set.

The medical tasks use the MedMNIST v2 collection [@yang2023medmnist] at the larger MedMNIST+ resolutions [@doerrich2025medmnistplus], with their official training, validation and test splits:

- **ChestMNIST**, derived from NIH ChestX-ray14 [@wang2017chestxray]: frontal chest radiographs, grayscale, 14 binary findings (atelectasis, cardiomegaly, effusion, infiltration, mass, nodule, pneumonia, pneumothorax, consolidation, oedema, emphysema, fibrosis, pleural thickening, hernia). This is a multi-label task, used at $64^2$.
- **DermaMNIST**, derived from HAM10000 [@tschandl2018ham10000], the training data of ISIC 2018 [@codella2019isic2018]: dermoscopic images in 7 diagnostic classes with a strong majority class (melanocytic nevi). This is a multi-class task, used at $128^2$.
- **RetinaMNIST**, derived from DeepDRiD [@liu2022deepdrid]: colour fundus photographs graded for diabetic retinopathy on a 5-level ordinal scale. The bank is stored at $128^2$, and the students and TAs use $64^2$ (Section 3.12).

**Table 3.1.** Datasets and per-dataset configuration (final, budget-revised). *Tokens* are patch tokens per student image, excluding CLS. $V_{\text{bank}}$ is the number of views stored in the bank, $V$ the number used for teacher fine-tuning, caching and student training.

| Dataset | Domain / task | Classes | Train / Val / Test | Stored res. | Student res. | Patch | Tokens | $V_{\text{bank}}$ | $V$ | Teacher ep. | Student ep. | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CIFAR-100 | natural, multi-class | 100 | 45,000 / 5,000 / 10,000 | $32^2$ | $32^2$ | 4 | 64 | 8 | 4 | 2 | 50 | 3 |
| Tiny-ImageNet | natural, multi-class | 200 | 90,000 / 10,000 / 10,000 | $64^2$ | $64^2$ | 8 | 64 | 4 | 2 | 2 | 25 | 2 |
| ChestMNIST | X-ray, multi-label | 14 | 78,468 / 11,219 / 22,433 | $64^2$ (1 ch.) | $64^2$ | 8 | 64 | 4 | 2 | 1 | 15 | 2 |
| DermaMNIST | dermoscopy, multi-class | 7 | 7,007 / 1,003 / 2,005 | $128^2$ | $128^2$ | 8 | 256 | 8 | 8 | 8 | 50 | 3 |
| RetinaMNIST | fundus, ordinal | 5 | 1,080 / 120 / 400 | $128^2$ | $64^2$ | 8 | 64 | 16 | 16 | 20 | 100 | 3 <!-- TODO: confirm final number of RetinaMNIST seeds run on CPU --> |

**Choice of datasets.** The proposal named ChestX-ray14, ISIC 2019 and APTOS 2019 for the medical domain. We use the MedMNIST versions of the same three clinical tasks for three reasons. (i) They come with fixed official splits, patient-level where patient identifiers exist, so results are comparable and reproducible. (ii) They need no credentialed or competition-gated download. (iii) Their reduced resolution makes a study of over a hundred training runs feasible on the available hardware. The substitution changes two of the image sources (HAM10000 instead of the larger ISIC 2019 collection, DeepDRiD instead of APTOS) and lowers the resolution. Absolute numbers are therefore not comparable with full-resolution clinical systems, and this is treated as a limitation (Section 1.8). The resolutions are chosen so that the natural images and ChestMNIST give 64 tokens per image, while DermaMNIST at $128^2$ with $8 \times 8$ patches gives 256 tokens, the longer-sequence regime in which linear attention is expected to matter more. The three medical tasks also cover the three label structures in the study: multi-label (Chest), imbalanced multi-class (Derma) and ordinal (Retina).

## 3.4 Preprocessing and the Consistent View Bank

### 3.4.1 Motivation

Online KD runs a teacher forward pass for every student step. With an 86M-parameter teacher at $224^2$ and more than a hundred student and assistant runs, the teacher would dominate the cost of every run. Caching teacher outputs on the *clean* training images is cheap. The student would then see an augmented image whose target was computed on a different view, and Beyer et al. [@beyer2022patient] showed this inconsistency to be clearly harmful. The view bank keeps both properties: the cost of a cache and the consistency of online distillation.

### 3.4.2 Construction

For each dataset, a bank $\mathcal{V} = \{x_i^{(v)} : 1 \le i \le N,\ 1 \le v \le V_{\text{bank}}\}$ of fixed views is generated once and stored as an 8-bit array of shape $(N, V_{\text{bank}}, H, H, c)$. View $v = 1$ is the clean image. Each further view applies:

1. **reflect padding** by $H/8$ pixels on every side (4 px for CIFAR-100, 8 px at $64^2$, 16 px at $128^2$), then a **random crop** of size $H \times H$, i.e. a random translation of up to $\pm H/8$ in each direction;
2. a **random horizontal flip** with probability 0.5;
3. for the orientation-free DermaMNIST and RetinaMNIST images only, a **random vertical flip** with probability 0.5.

Random offsets and flips are drawn from a NumPy generator with a fixed seed (0), so the bank is fully deterministic. Algorithm 3.1 summarises the procedure.

**Algorithm 3.1: View-bank construction** (`vitkd/data.py: make_views`)

```text
Input : training images X ∈ uint8^{N×H×H×c}, number of views V_bank,
        vflip ∈ {true,false}, seed s = 0
Output: view bank B ∈ uint8^{N×V_bank×H×H×c}
 1  rng ← RandomGenerator(s);  p ← H / 8
 2  B[:, 0] ← X                                   ▷ view 1 is the clean image
 3  for each chunk X_c of X (4096 images):
 4      X_pad ← ReflectPad(X_c, p)                 ▷ (H+2p)×(H+2p)
 5      for v = 1 … V_bank − 1:
 6          draw dy, dx ~ U{0,…,2p}, hf ~ Bernoulli(0.5)  for each image
 7          draw vf ~ Bernoulli(0.5) if vflip else vf ← false
 8          for each image i in chunk:
 9              im ← X_pad[i, dy_i : dy_i+H, dx_i : dx_i+H]
10              if hf_i: im ← FlipHorizontal(im)
11              if vf_i: im ← FlipVertical(im)
12              B[i, v] ← im
13  return B
```

The bank is built on a CPU-only runtime and stored on Google Drive. For CIFAR-100, Tiny-ImageNet and ChestMNIST, the bank holds more views than the final configuration uses. Only the first $V$ views (Table 3.1) are loaded, for budget reasons (Section 3.12). The per-channel mean and standard deviation used for student normalisation are computed from the clean training images in chunks of 2,048 images. Chunking avoids materialising a float64 copy of the whole training set, which for Tiny-ImageNet would need about 9 GB.

### 3.4.3 Use during training

In every epoch, each training image $i$ is paired with a view index $v \sim \mathcal{U}\{1, \dots, V\}$ drawn independently, and the model is trained on $x_i^{(v)}$. For distillation, the target is the cached output of the source model on *the same* view, $c^f_{i,v}$ (Section 3.8). Teacher and student therefore always see exactly the same pixels, and no teacher forward pass is needed during student training. The cost of the source model is paid once, in $N \cdot V$ forward passes, instead of once per student step and per run. A progressive student costs exactly as much as a direct one. The price is a finite augmentation set (no fresh crops and no mixing augmentations), which limits the "function matching" of Beyer et al. [@beyer2022patient] to $V$ points per image.

### 3.4.4 Normalisation and resizing

All images enter the models as 8-bit tensors and are converted on the device:

- **Students and TAs:** $x \mapsto (x/255 - \mu)/s$ with the per-channel training-set statistics $\mu, s$ of the dataset (one channel for ChestMNIST, whose students have a single input channel).
- **Teacher:** $x \mapsto (x/255 - 0.5)/0.5$, the AugReg statistics, after **bilinear upsampling to $224^2$**. Grayscale chest X-rays are replicated to three channels.
- **Reduced-resolution students (RetinaMNIST):** the bank, stored at $128^2$, is resized *once*, before training, to $64^2$ with bilinear interpolation and antialiasing, then rounded back to 8 bits. The identical resize is applied to the validation and test images and when the RetinaMNIST TAs are cached. Training, caching and evaluation therefore see exactly the same pixels. The RetinaMNIST teacher was fine-tuned and cached at the bank's native $128^2$ upsampled to $224^2$. Its targets for view $v$ thus refer to the same augmented image the student sees, at a higher resolution.

The whole view bank, the labels and the cached targets are copied into GPU memory (or main memory on CPU), so an epoch involves no data loading from disk.

## 3.5 Model Architectures

### 3.5.1 Teacher

The teacher is a **ViT-B/16** [@dosovitskiy2021vit] pretrained on ImageNet-21k and fine-tuned on ImageNet-1k with the AugReg recipe [@steiner2022augreg], available in timm [@wightman2019timm] as `vit_base_patch16_224.augreg2_in21k_ft_in1k`. It has 12 blocks of width 768 with 12 heads and an MLP width of 3,072, and processes $224^2$ inputs as 196 patch tokens plus CLS. Its classification head is replaced by a randomly initialised head with $C$ outputs, and the whole network is fine-tuned on each dataset (Section 3.9.1). Forward hooks expose the residual stream after blocks 6 and 12 (the middle and last blocks) and the last block's CLS attention, so that the teacher returns the same output structure as the students: logits, four pooled feature slots and a $14 \times 14$ attention map.

### 3.5.2 Teacher assistant, student and nano student

The TA, student and nano student are plain pre-norm ViTs built by one constructor (`vitkd/models.py: build_vit`) and trained from scratch. Each consists of a convolutional patch embedding (kernel and stride $p$); a learnable CLS token and learnable positional embeddings, initialised from a truncated normal with standard deviation 0.02; $L$ blocks of the form

$$
X' = X + \mathrm{DropPath}\big(\mathrm{Attn}(\mathrm{LN}(X))\big), \qquad X'' = X' + \mathrm{DropPath}\big(W_2\, \mathrm{GELU}(W_1\, \mathrm{LN}(X'))\big);
$$

a final LayerNorm; and a linear head on the CLS token. All linear layers are initialised from a truncated normal with standard deviation 0.02 and zero bias, and LayerNorms with unit weight and zero bias. The MLP ratio is 4. Stochastic depth [@huang2016stochastic] (DropPath) drops each residual branch per sample, with a rate rising linearly from 0 in the first block to 0.1 in the last.

**Table 3.2.** Model family. Parameters are given for 64-token inputs (CIFAR-100, Tiny-ImageNet, ChestMNIST, RetinaMNIST at $64^2$) and 256-token inputs (DermaMNIST) with standard or Performer attention. The range reflects the size of the classification head and the input channels. Compression is relative to the teacher.

| Model | Width $d$ | Depth $L$ | Heads $h$ | $d_h$ | MLP width | Init. | Params (M), 64 tok. | Params (M), 256 tok. | Compression |
|---|---|---|---|---|---|---|---|---|---|
| Teacher ViT-B/16 | 768 | 12 | 12 | 64 | 3072 | IN-21k → IN-1k | 85.8–85.9 (196 tok.) | — | 1× |
| Teacher assistant (`ta`) | 384 | 6 | 6 | 64 | 1536 | scratch | 10.70–10.82 | 10.82 | ≈ 8× |
| Student (`s`) | 192 | 6 | 3 | 64 | 768 | scratch | 2.70–2.76 | 2.76 | ≈ 31× |
| Nano student (`nano`) | 128 | 4 | 2 | 64 | 512 | scratch | 0.81–0.85 | 0.85 | ≈ 100× |

Linformer students carry an additional $2k(n+1)$ parameters per block: about 0.012M for six blocks at 64 tokens with $k = 16$, and 0.197M at 256 tokens with $k = 64$. Performer students have exactly as many learned parameters as standard students, because their random features are a fixed buffer.

The chain $\mathcal{T} \to \mathcal{A} \to \mathcal{S}$ splits the 31× compression into steps of about 8× and 4×. The TA has the ViT-S width at half its depth, and the student the ViT-Ti width at half its depth. All three small models keep the head width at $d_h = 64$, so the attention mechanisms operate on identically shaped heads. The feature-hint layers are the middle block $\ell_{\text{mid}} = \lfloor L/2 \rfloor$ and the last block $L$: blocks 6 and 12 of the teacher, 3 and 6 of the TA and student, and 2 and 4 of the nano student.

> [Figure 3.2: Architecture diagram of the student ViT, highlighting the replaceable attention operator, the two feature-tap points (middle and last block; CLS and mean-patch pooling) and the linear projectors used only during training.]

### 3.5.3 Design decision: a controlled plain-ViT family

The proposal envisaged TinyViT [@wu2022tinyvit] and MobileViT [@mehta2022mobilevit] students and a Swin-T [@liu2021swin] teacher in addition to ViT-B/16. We replaced them with the controlled family above, for three reasons.

1. **Attention substitution.** Linformer and Performer replace the *global* attention operator of a plain ViT. TinyViT and MobileViT use windowed attention or attention interleaved with convolutions. Swapping their attention would produce architectures that are neither the published models nor clean comparisons.
2. **Confounded pretraining.** Public TinyViT and MobileViT weights are pretrained on ImageNet. Comparing them with randomly initialised efficient-attention students would confound the effect of the architecture with the effect of pretraining. Training all students from scratch, in one family, isolates the three factors.
3. **Budget.** Dropping Swin-T as a second teacher allowed the budget to be spent on multiple seeds per configuration, which the statistical analysis needs.

## 3.6 Attention Variants

All three variants share the same query, key, value and output projections ($W_{QKV} \in \mathbb{R}^{d \times 3d}$ and $W_O \in \mathbb{R}^{d \times d}$, with biases). Only the operator that maps $(Q, K, V) \in (\mathbb{R}^{(n+1) \times d_h})^3$ to the head output is replaced, in every block. Differences between students can therefore be attributed to the attention mechanism. Attention dropout is 0 for all variants.

### 3.6.1 Standard attention

For each head,

$$
\mathrm{Attn}(Q, K, V) = \mathrm{softmax}\Big( \frac{QK^\top}{\sqrt{d_h}} \Big) V ,
$$

computed with PyTorch's fused scaled-dot-product attention (SDPA), which dispatches to FlashAttention-style or memory-efficient kernels [@dao2022flashattention] where available. Fused exact attention is a **strong baseline**: on the GPU it never materialises the $(n+1) \times (n+1)$ matrix. When the CLS attention map is needed (for caching, attention transfer or visualisation), the CLS row is recomputed explicitly in the last block:

$$
a = \frac{1}{h} \sum_{j=1}^{h} \Big[\mathrm{softmax}\Big(\frac{q^{(j)}_{0} K^{(j)\top}}{\sqrt{d_h}}\Big)\Big]_{1:n} \in \mathbb{R}^{n}, \quad \text{reshaped to } \sqrt{n} \times \sqrt{n},
$$

i.e. the softmax is taken over all $n+1$ keys, the CLS-to-CLS entry is dropped, and the map is averaged over heads. The teacher's map is computed in the same way from its last block, via a forward pre-hook.

### 3.6.2 Linformer

Linformer [@wang2020linformer] projects keys and values along the sequence axis with learnable matrices $E, F \in \mathbb{R}^{k \times (n+1)}$:

$$
\mathrm{Attn}_{\text{Lin}}(Q, K, V) = \mathrm{softmax}\Big( \frac{Q (EK)^\top}{\sqrt{d_h}} \Big) (FV) ,
$$

which costs $O(nkd)$ time and $O(nk)$ memory. Implementation details:

- **Headwise sharing:** one $(E, F)$ pair per block, shared across the heads of that block, with separate matrices in each block.
- **Rank:** $k = \max(16, n/4)$, i.e. $k = 16$ at 64 tokens and $k = 64$ at 256 tokens (ablation A4: $k \in \{8, 16, 32, 64\}$ on CIFAR-100). $k$ is capped at $n+1$.
- **Initialisation:** entries of $E$ and $F$ drawn from $\mathcal{N}(0, 1/k)$.
- The projected keys and values are fed to the same fused SDPA kernel, so Linformer and standard attention differ only in the sequence-axis projection.

Because $E$ and $F$ are tied to a sequence length, Linformer students are resolution-specific. Because Linformer never forms token-to-token attention, it has no CLS-to-patch attention map, and attention transfer (ablation A2) is applied to standard-attention students only.

### 3.6.3 Performer (FAVOR+)

Performer [@choromanski2021performer] approximates the softmax kernel with positive orthogonal random features. With $\hat{Q} = Q / d_h^{1/4}$ and $\hat{K} = K / d_h^{1/4}$, so that $\hat{q}^\top \hat{k} = q^\top k / \sqrt{d_h}$,

$$
\varphi(x) = \frac{1}{\sqrt{m}} \exp\Big( Wx - \frac{\|x\|_2^2}{2} - c \Big) + \epsilon \in \mathbb{R}^m ,
$$

$$
\mathrm{Attn}_{\text{Perf}}(Q, K, V) = D^{-1}\, \varphi(\hat{Q}) \big( \varphi(\hat{K})^\top V \big), \qquad D = \mathrm{diag}\big( \varphi(\hat{Q})\, \varphi(\hat{K})^\top \mathbf{1} \big),
$$

which costs $O(nmd)$ time and $O(nm + md)$ memory and never forms the $(n+1) \times (n+1)$ matrix. Implementation details:

- **Random features:** the rows of $W \in \mathbb{R}^{m \times d_h}$ are orthogonal Gaussian directions. They are obtained from QR decompositions of Gaussian matrices, stacked in blocks of $d_h$ when $m > d_h$, and rescaled by norms drawn from a $\chi_{d_h}$ distribution, i.e. the norms of independent $d_h$-dimensional standard Gaussian vectors. We use $m = 64$ (ablation A4: $m \in \{16, 32, 64, 128\}$).
- **Redrawing:** each block keeps its own $W$ and a step counter. $W$ is redrawn at the first training forward pass and every 1000 training steps thereafter, and frozen at evaluation.
- **Numerical stability:** the stabiliser $c$ is the maximum of $W\hat{q}$ over features for each query, and the maximum of $W\hat{k}$ over all keys and features for the keys. A per-query constant cancels in the row normalisation $D^{-1}$, and a constant shared by all keys cancels between numerator and denominator, so the stabiliser does not change the estimate. A small $\epsilon = 10^{-6}$ keeps the features strictly positive.
- **Precision:** the feature maps and attention products are computed in single precision even under mixed-precision training, because the exponentials overflow in fp16.
- $W$ is a buffer, not a parameter, so Performer students have the same number of learned parameters as standard students. The implied CLS-to-patch attention, $D^{-1}_{00}\,\varphi(\hat{q}_0)\varphi(\hat{K})^\top$, can be extracted for visualisation.

### 3.6.4 Complexity

Per block, with MLP ratio 4, the projections and MLP cost $12nd^2$ MACs. Standard attention adds $2n^2 d$. Linformer adds about $4nkd$: the projections of $K$ and $V$ along the sequence axis, $QK'^\top$, and the product with $V'$. Performer adds roughly $4nmd$: the feature maps of $Q$ and $K$, $\varphi(\hat{K})^\top V$, and the output. With $d = 192$ and $k = m = 64$, attention dominates for standard students only once $n \gtrsim 6d = 1152$. For the linear variants, the projections and MLP always dominate. At the 64- and 256-token resolutions of the main experiments, the asymptotic advantage is therefore modest, and fused exact attention may even be faster in wall-clock time. A dedicated **attention-scaling benchmark** (Section 3.10.6) measures latency and memory of a full student from 64 to 4096 tokens.

## 3.7 Loss Functions

### 3.7.1 Overall objective

For a student (or TA) $\mathcal{S}$ trained from a source $f \in \{\mathcal{T}, \mathcal{A}\}$, the per-batch objective is

$$
\mathcal{L} = (1 - \alpha)\, \mathcal{L}_{\text{task}} + \alpha\, \mathcal{L}_{\text{KD}} + \beta\, \mathcal{L}_{\text{feat}} + \gamma\, \mathcal{L}_{\text{AT}},
$$

with $\alpha = 0.9$, $\beta = 1$ and $\gamma = 1$, fixed across datasets. The training modes of the implementation select terms as follows:

| Mode | Terms | Used in |
|---|---|---|
| `ce` | $\mathcal{L}_{\text{task}}$ only | supervised baselines |
| `kd` | $(1-\alpha)\mathcal{L}_{\text{task}} + \alpha \mathcal{L}_{\text{KD}}$ | Phase 1 (output knowledge) |
| `kd_feat` | $+\ \beta\, \mathcal{L}_{\text{feat}}$ | Phases 2 and 3 (output + feature knowledge) |
| `kd_feat_at` | $+\ \beta\, \mathcal{L}_{\text{feat}} + \gamma\, \mathcal{L}_{\text{AT}}$ | ablation A2 |

### 3.7.2 Task loss

For single-label tasks (multi-class and ordinal), $\mathcal{L}_{\text{task}}$ is the cross-entropy

$$
\mathcal{L}_{\text{task}} = -\frac{1}{B} \sum_{i=1}^{B} \log \mathrm{softmax}\big(z^{\mathcal{S}}(x_i)\big)_{y_i}
$$

over a batch of size $B$. Students use no label smoothing. For the multi-label ChestMNIST task it is the mean binary cross-entropy over labels and examples,

$$
\mathcal{L}_{\text{task}} = \frac{1}{BC} \sum_{i=1}^{B} \sum_{c=1}^{C} \mathrm{BCE}\big(\sigma(z^{\mathcal{S}}_c(x_i)),\, y_{ic}\big), \qquad \mathrm{BCE}(q, p) = -p \log q - (1-p) \log(1-q).
$$

The ordinal RetinaMNIST task is trained as a 5-class classification problem and evaluated with ordinal-aware metrics (QWK, Section 3.10).

### 3.7.3 Logit distillation

For single-label tasks we use the temperature-scaled KL divergence [@hinton2015distilling],

$$
\mathcal{L}_{\text{KD}} = \frac{T^2}{B} \sum_{i=1}^{B} \mathrm{KL}\Big( \mathrm{softmax}\big(z^f(x_i)/T\big) \,\Big\|\, \mathrm{softmax}\big(z^{\mathcal{S}}(x_i)/T\big) \Big),
$$

summed over classes and averaged over the batch, with $T = 4$ unless stated otherwise (ablation A3: $T \in \{1, 2, 4, 8\}$). The factor $T^2$ keeps gradient magnitudes comparable across temperatures (Section 2.2.2). The cached source logits are stored in half precision and cast to single precision before the loss.

A softmax over the $C$ labels is inappropriate for multi-label data. For ChestMNIST we therefore treat each label as an independent Bernoulli variable and distil the per-label tempered probabilities:

$$
\mathcal{L}_{\text{KD}}^{\text{ML}} = \frac{T^2}{BC} \sum_{i=1}^{B} \sum_{c=1}^{C} \mathrm{BCE}\Big( \sigma\big(z^{\mathcal{S}}_c(x_i)/T\big),\; \sigma\big(z^f_c(x_i)/T\big) \Big).
$$

This differs from the sum of per-label Bernoulli KL divergences only by the source's entropy, which does not depend on the student, so the two have identical gradients.

### 3.7.4 Feature hints

Following FitNets [@romero2015fitnets], intermediate representations are supervised as well. The teacher has 196 patch tokens at $224^2$, while the students have 64 or 256, so full token maps cannot be matched directly. We match **pooled** representations at the middle and last blocks. At each depth we take the CLS token and the mean of the patch tokens of the residual stream, giving four feature slots

$$
\phi^f = \Big( h^f_{\ell_{\text{mid}}, 0},\; \tfrac{1}{n}\textstyle\sum_{j=1}^{n} h^f_{\ell_{\text{mid}}, j},\; h^f_{L, 0},\; \tfrac{1}{n}\textstyle\sum_{j=1}^{n} h^f_{L, j} \Big) \in \big(\mathbb{R}^{d_f}\big)^4 .
$$

Each student slot $s$ is mapped to the source width $d_f$ (768 for the teacher, 384 for the TA) by its own learnable linear projector $(W_s, b_s)$, $W_s \in \mathbb{R}^{d_f \times d_{\mathcal{S}}}$. Both sides are then layer-normalised *without* affine parameters, and a mean-squared error is applied:

$$
\mathcal{L}_{\text{feat}} = \frac{1}{4} \sum_{s=1}^{4} \frac{1}{B\, d_f} \sum_{i=1}^{B} \Big\| \mathrm{LN}\big(W_s \phi^{\mathcal{S}}_s(x_i) + b_s\big) - \mathrm{LN}\big(\phi^f_s(x_i)\big) \Big\|_2^2 .
$$

Layer normalisation makes the loss invariant to the scale and offset of each representation, which differ widely between an ImageNet-21k-pretrained ViT-B and a ViT trained from scratch. Without it, a few high-magnitude teacher dimensions would dominate the loss. The projectors are trained jointly with the student, with the same optimiser and weight decay, and discarded after training, so they add no inference cost. Source features are cached in half precision.

### 3.7.5 Attention transfer

In ablation A2, the last-block CLS attention map is additionally matched. The source map $a^f$ ($14 \times 14$ for the teacher, the student grid for the TA) is bilinearly resampled to the student's patch grid ($8 \times 8$ at 64 tokens, $16 \times 16$ at 256 tokens). Both maps are flattened and $\ell_2$-normalised, as in Zagoruyko and Komodakis [@zagoruyko2017attention], and

$$
\mathcal{L}_{\text{AT}} = \frac{1}{B} \sum_{i=1}^{B} \Big\| \frac{a^{\mathcal{S}}(x_i)}{\|a^{\mathcal{S}}(x_i)\|_2} - \frac{\mathrm{resize}(a^f(x_i))}{\|\mathrm{resize}(a^f(x_i))\|_2} \Big\|_2^2 .
$$

Attention transfer is applied to standard-attention students only (Section 3.6.2).

## 3.8 The Progressive Distillation Pipeline

Progressive KD follows the teacher-assistant scheme [@mirzadeh2020takd] with a single assistant. To keep the knowledge type consistent along the chain, **two assistants** are trained per dataset: **TA-out**, distilled from the teacher with output knowledge (`kd`), and **TA-feat**, distilled with output + feature knowledge (`kd_feat`). Output-knowledge students learn from TA-out. Output + feature students learn from TA-feat, whose 384-dimensional features then serve as hint targets. A supervised TA (**TA-CE**) is trained once on CIFAR-100 as a reference. In the progressive setting the student receives no signal from the teacher other than what the assistant has absorbed, which isolates the effect of the intermediate step. All assistants use standard attention and seed 0, and are shared by all students and seeds of a dataset.

**Algorithm 3.2: Caching the targets of a source model** (`vitkd/cache.py`)

```text
Input : trained source f ∈ {teacher, TA}, view bank B (first V views), val/test images
Output: cache c^f = { logits Z ∈ fp16^{N×V×C}, features Φ ∈ fp16^{N×V×4×d_f},
                      attention maps A ∈ fp16^{N×V×g×g} }  + val/test logits and features
 1  enable CLS-attention output in the last block of f
 2  flatten B to N·V images
 3  for each batch of 512 images (mixed precision on GPU):
 4      if f is the teacher: upsample to 224², normalise with (0.5, 0.5)
 5      else:                 resize to the TA's resolution (if reduced), normalise with (μ, s)
 6      (z, φ, a) ← f(batch)
 7      append z, φ, a to Z, Φ, A
 8  reshape to (N, V, ·) and store;  repeat steps 3–7 on val/test (logits, features)
```

**Algorithm 3.3: Training a student or TA from a cache** (`vitkd/train.py`)

```text
Input : view bank B, labels Y, source cache c^f (absent for CE), mode ∈ {ce, kd, kd_feat, kd_feat_at},
        attention type, epochs E, batch size 256, seed
 1  seed all generators;  load B, Y, c^f to device;  build ViT student S (and projectors P if feature mode)
 2  for epoch e = 1 … E:
 3      π ← random permutation of {1…N};   v_i ~ U{1…V} for every image i       ▷ one view per image per epoch
 4      for each batch I of 256 indices from π (last partial batch dropped):
 5          x ← normalise(B[I, v_I]);   o ← S(x)
 6          L ← L_task(o.logits, Y[I])
 7          if mode ≠ ce:      L ← (1−α)·L + α·L_KD(o.logits, Z^f[I, v_I], T)
 8          if mode has feat:  L ← L + β·L_feat(P(o.feats), Φ^f[I, v_I])
 9          if mode has at:    L ← L + γ·L_AT(o.attn, A^f[I, v_I])
10          update learning rate (linear warm-up, then cosine);  backprop with AMP;
            clip gradient norm to 1;  AdamW step
11      every 5 epochs and at the end: evaluate primary metric on the validation split (logged only);
        save a resumable checkpoint
12  evaluate the final model on val and test; store logits, metrics, CKA to teacher/TA, efficiency profile
```

**Algorithm 3.4: Complete per-dataset pipeline** (`vitkd/grid.py`)

```text
Input : dataset D, seeds 𝒮
 1  build view bank of D                                                ▷ Alg. 3.1, once
 2  fine-tune teacher T on the bank (224²);  evaluate;  cache c^T        ▷ Alg. 3.2
 3  TA_out  ← train(size=ta, attn=std, mode=kd,      source=c^T, seed 0) ▷ Alg. 3.3
 4  TA_feat ← train(size=ta, attn=std, mode=kd_feat, source=c^T, seed 0)
 5  cache c^{TA_out}, c^{TA_feat} over the same view bank                ▷ Alg. 3.2
 6  for seed in 𝒮:
 7      for attn in {std, lin, perf}:
 8          train(s, attn, ce)                                             ▷ supervised baseline
 9          train(s, attn, kd_feat, source=c^T)                            ▷ direct,      output+feature
10          train(s, attn, kd_feat, source=c^{TA_feat})                    ▷ progressive, output+feature
11          if attn = std:
12              train(s, std, kd, source=c^T)                              ▷ direct,      output
13              train(s, std, kd, source=c^{TA_out})                       ▷ progressive, output
14  ablations (CIFAR-100): A1 nano student, A2 attention transfer, A3 temperature, A4 k / m, TA-CE
```

Because the caches make a second source essentially free, a progressive student costs the same to train as a direct one. The only overhead of the progressive strategy is the training and caching of two TAs per dataset, shared by all students and seeds.

## 3.9 Training Protocol and Hyper-parameters

### 3.9.1 Teacher fine-tuning

The teacher is fine-tuned on images drawn from the same view bank. In each epoch, every image is paired with a uniformly drawn view among the first $V$, upsampled to $224^2$ and normalised as in Section 3.4.4. The optimiser is AdamW [@loshchilov2019adamw] with learning rate $5 \times 10^{-5}$ and weight decay 0.05, the decay applied to weight tensors only, not to biases or normalisation parameters. Training uses batch size 64, a linear warm-up over the first 10% of steps followed by cosine decay to zero, gradient clipping at norm 1, fp16 mixed precision, and label smoothing 0.1 for single-label tasks (plain BCE for ChestMNIST). The epoch budget (Table 3.1) is small because the pretrained model converges within a few epochs on these datasets. RetinaMNIST, the smallest dataset, receives the most epochs. The validation metrics are logged after each epoch, and the final model is used.

### 3.9.2 Teacher assistants and students

All TAs and students are trained from scratch with the protocol of Algorithm 3.3 and the hyper-parameters of Table 3.3. These hyper-parameters are identical across datasets, attention types, strategies and knowledge types. Only the number of epochs depends on the dataset: smaller datasets receive more epochs, in line with the observation that distillation benefits from long schedules [@beyer2022patient].

**Table 3.3.** Training hyper-parameters (final configuration).

| Hyper-parameter | Teacher (fine-tuning) | TA / students (from scratch) |
|---|---|---|
| Initialisation | ImageNet-21k → 1k (AugReg) | truncated normal (0.02) |
| Input resolution | $224^2$ (upsampled) | dataset resolution ($64^2$ for RetinaMNIST) |
| Optimiser | AdamW ($\beta_1 = 0.9, \beta_2 = 0.999$) | AdamW ($\beta_1 = 0.9, \beta_2 = 0.999$) |
| Peak learning rate | $5 \times 10^{-5}$ | $10^{-3}$ |
| Weight decay | 0.05 (weight tensors only) | 0.05 (tensors with ≥ 2 dims, incl. projectors, positional embedding, CLS token, Linformer $E, F$; not biases or LN) |
| Batch size | 64 | 256 |
| Schedule | 10% linear warm-up, cosine to 0 (per step) | 5 epochs linear warm-up, cosine to 0 (per step) |
| Epochs | 2 / 2 / 1 / 8 / 20 | 50 / 25 / 15 / 50 / 100 |
| Gradient clipping | norm 1.0 | norm 1.0 (student + projectors) |
| Label smoothing | 0.1 (single-label) | none |
| Stochastic depth | — | linear 0 → 0.1 |
| Precision | fp16 AMP | fp16 AMP on GPU; fp32 on CPU (RetinaMNIST) |
| KD weight $\alpha$, temperature $T$ | — | 0.9, 4 |
| Feature weight $\beta$, AT weight $\gamma$ | — | 1, 1 |
| Linformer rank $k$ / Performer features $m$ | — | $\max(16, n/4)$ / 64 |
| Performer redraw interval | — | 1000 steps |
| Checkpointing | after training | every 5 epochs (resumable) |

*Epochs are listed in the order CIFAR-100 / Tiny-ImageNet / ChestMNIST / DermaMNIST / RetinaMNIST.*

### 3.9.3 Model selection

We report the checkpoint after the **final epoch**. The test set is never used for model selection or early stopping. The validation split is evaluated every five epochs for monitoring and is used only for hyper-parameter decisions such as the temperature ablation. Every run stores its full configuration, training log (per-epoch losses, learning rate, cumulative time and validation metric), validation and test logits, pooled test features and metrics.

### 3.9.4 Seeds and pairing

A run's seed initialises Python, NumPy and PyTorch (CPU and CUDA) generators, and so controls weight initialisation, the per-epoch permutation, the per-epoch view indices and DropPath. The view bank and the caches are fixed and shared by all runs of a dataset. Runs with the same seed are therefore *paired* across configurations: they start from the same random state and differ only in the factor under study.

## 3.10 Evaluation Metrics

All metrics are computed on the held-out test set from the stored logits (`vitkd/metrics.py`). Let $\{(x_i, y_i)\}_{i=1}^M$ be the test set, $p_i = \mathrm{softmax}(z_i)$ the predicted distribution, $\hat{y}_i = \arg\max_c p_{ic}$ the prediction and $\mathbb{1}[\cdot]$ the indicator function. The **primary metric** is top-1 accuracy for single-label tasks and mean AUROC for ChestMNIST.

### 3.10.1 Single-label classification (CIFAR-100, Tiny-ImageNet, DermaMNIST, RetinaMNIST)

**Top-1 and top-5 accuracy.**

$$
\mathrm{Acc@1} = \frac{1}{M} \sum_{i=1}^M \mathbb{1}[\hat{y}_i = y_i], \qquad \mathrm{Acc@5} = \frac{1}{M} \sum_{i=1}^M \mathbb{1}\big[y_i \in \mathrm{Top5}(z_i)\big].
$$

Top-5 is reported only when $C > 5$, so not for RetinaMNIST.

**Per-class precision, recall and F1.** With $\mathrm{TP}_c$, $\mathrm{FP}_c$ and $\mathrm{FN}_c$ the one-vs-rest counts of class $c$,

$$
P_c = \frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FP}_c}, \qquad R_c = \frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FN}_c}, \qquad F1_c = \frac{2 P_c R_c}{P_c + R_c},
$$

with $0/0 := 0$. **Macro** averages are unweighted means over the $C$ classes: $\mathrm{P}_{\text{macro}} = \frac{1}{C}\sum_c P_c$, and similarly for recall and F1.

**Balanced accuracy** is the mean per-class recall over the classes present in the test set, $\mathrm{BA} = \frac{1}{|\mathcal{C}_{\text{test}}|} \sum_{c \in \mathcal{C}_{\text{test}}} R_c$. It equals the expected accuracy under a uniform class prior, and it is the main imbalance-aware metric for DermaMNIST.

**Macro one-vs-rest AUROC.** For each class $c$, the AUROC of the score $p_{\cdot c}$ for separating class $c$ from the rest is

$$
\mathrm{AUC}_c = \frac{1}{|\mathcal{P}_c|\,|\mathcal{N}_c|} \sum_{i \in \mathcal{P}_c} \sum_{j \in \mathcal{N}_c} \Big( \mathbb{1}[p_{ic} > p_{jc}] + \tfrac{1}{2}\mathbb{1}[p_{ic} = p_{jc}] \Big),
$$

the probability that a random positive is ranked above a random negative, where $\mathcal{P}_c$ and $\mathcal{N}_c$ are the positive and negative test examples. The macro AUROC is $\frac{1}{C}\sum_c \mathrm{AUC}_c$, reported when all classes occur in the test set.

**Quadratic-weighted Cohen's kappa** (RetinaMNIST). With $O$ the $C \times C$ confusion matrix of observed counts, $E$ the expected matrix under independence ($E_{jk} = (\sum_l O_{jl})(\sum_l O_{lk}) / M$) and weights $w_{jk} = (j-k)^2 / (C-1)^2$,

$$
\kappa_w = 1 - \frac{\sum_{j,k} w_{jk}\, O_{jk}}{\sum_{j,k} w_{jk}\, E_{jk}} .
$$

$\kappa_w = 1$ means perfect agreement and $\kappa_w = 0$ chance agreement. Errors are penalised by the square of their distance on the ordinal scale.

**Negative log-likelihood.** $\mathrm{NLL} = -\frac{1}{M} \sum_i \log p_{i y_i}$, computed with a numerically stable log-softmax.

**Expected calibration error** [@guo2017calibration]. Predictions are grouped by confidence $\hat{p}_i = \max_c p_{ic}$ into $B = 15$ equal-width bins $I_b = ((b-1)/B,\, b/B]$. With $\mathcal{B}_b = \{i : \hat{p}_i \in I_b\}$,

$$
\mathrm{ECE} = \sum_{b=1}^{B} \frac{|\mathcal{B}_b|}{M}\, \Big| \mathrm{acc}(\mathcal{B}_b) - \mathrm{conf}(\mathcal{B}_b) \Big|, \quad \mathrm{acc}(\mathcal{B}_b) = \frac{1}{|\mathcal{B}_b|}\sum_{i \in \mathcal{B}_b} \mathbb{1}[\hat{y}_i = y_i], \quad \mathrm{conf}(\mathcal{B}_b) = \frac{1}{|\mathcal{B}_b|}\sum_{i \in \mathcal{B}_b} \hat{p}_i .
$$

The same bins give the reliability diagrams.

**Brier score** (multi-class form). $\mathrm{Brier} = \frac{1}{M} \sum_i \sum_{c=1}^{C} \big(p_{ic} - \mathbb{1}[y_i = c]\big)^2$, which ranges over $[0, 2]$.

### 3.10.2 Multi-label classification (ChestMNIST)

Let $q_{ic} = \sigma(z_{ic})$ and $\hat{y}_{ic} = \mathbb{1}[q_{ic} \ge 0.5]$.

- **Mean AUROC** (primary): $\frac{1}{|\mathcal{C}'|}\sum_{c \in \mathcal{C}'} \mathrm{AUC}_c$, with $\mathrm{AUC}_c$ as above using the scores $q_{\cdot c}$, over the labels $\mathcal{C}'$ that have both positive and negative test examples. Per-label AUROCs are also stored.
- **Mean average precision:** $\mathrm{mAP} = \frac{1}{|\mathcal{C}'|} \sum_{c} \mathrm{AP}_c$, with $\mathrm{AP}_c = \sum_t (R_t - R_{t-1}) P_t$ the step-wise area under the precision–recall curve of label $c$ over decreasing thresholds $t$.
- **Macro F1** at threshold 0.5: the mean over labels of the per-label F1 of $\hat{y}_{\cdot c}$.
- **Mean sensitivity and specificity** at threshold 0.5:
$$
\mathrm{Sens} = \frac{1}{C}\sum_c \frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FN}_c}, \qquad \mathrm{Spec} = \frac{1}{C}\sum_c \frac{\mathrm{TN}_c}{\mathrm{TN}_c + \mathrm{FP}_c}.
$$
- **Mean per-label accuracy** (the MedMNIST "ACC"): $\frac{1}{MC}\sum_{i,c} \mathbb{1}[\hat{y}_{ic} = y_{ic}]$.

### 3.10.3 Knowledge-transfer metric

Accuracy levels differ greatly across datasets. To compare the effect of distillation, we report the fraction of the teacher–student gap closed:

$$
G = \frac{S_{\text{KD}} - S_{\text{CE}}}{T_{\text{score}} - S_{\text{CE}}},
$$

where $S_{\text{KD}}$ and $S_{\text{CE}}$ are the primary metric of the distilled and supervised students with the same attention type, and $T_{\text{score}}$ is that of the teacher. $G = 0$ means no benefit from distillation and $G = 1$ means the student matches the teacher.

### 3.10.4 Representation similarity: linear CKA

Linear centred kernel alignment [@kornblith2019cka] measures the similarity of two representations $X \in \mathbb{R}^{M' \times d_1}$ and $Y \in \mathbb{R}^{M' \times d_2}$ of the same $M'$ examples. It is invariant to orthogonal transformations and isotropic scaling, and it does not require equal widths. After centring the columns,

$$
\mathrm{CKA}(X, Y) = \frac{\|Y^\top X\|_F^2}{\|X^\top X\|_F\, \|Y^\top Y\|_F} \in [0, 1].
$$

This is the normalised Hilbert–Schmidt independence criterion with linear kernels. We compute it between the student's and the teacher's pooled features for each of the four slots (CLS and mean-patch, middle and last block) on the first 5,000 test images. For progressive students, we also compute it against the TA. CKA tests whether feature hints make the student's internal geometry closer to the teacher's (H2).

### 3.10.5 Efficiency metrics

Every trained model is profiled on the device where it was trained (`vitkd/efficiency.py`). GPU latencies reported in this thesis come from the T4 runs, which had the GPU to themselves; the A100 profiles are not used, because up to six runs shared that GPU. CPU latency for all architectures is measured on the laptop with the same routine.

- **Parameters** (M): number of learned parameters, excluding the discarded projectors and Performer's random-feature buffer.
- **Serialised size** (MB): size of the serialised `state_dict`, in $2^{20}$ bytes.
- **GFLOPs:** floating-point operations of one forward pass at batch size 1, counted with PyTorch's FLOP counter, with one multiply–add counted as two FLOPs.
- **GPU latency** (ms): mean and standard deviation over 50 forward passes at batch size 1 after 10 warm-up passes, in fp16 autocast on the T4, with device synchronisation around each pass.
- **CPU latency** (ms): the same at batch size 1 in fp32 on the laptop CPU (30 timed passes after 10 warm-up), as an edge proxy.
- **Throughput** (images/s): batch size 256 on the T4 (20 timed passes) and batch size 32 on the CPU (10 timed passes).
- **Peak GPU memory** (MB): additional allocated memory at batch size 256 for inference, and for a training step (forward and backward in AMP).

### 3.10.6 Attention-scaling benchmark

To measure the asymptotic behaviour that the main experiments, at 64–256 tokens, cannot show, a full student (6 blocks, $d = 192$, 3 heads, patch size 4) is benchmarked at input sizes $32^2, 64^2, 128^2, 256^2$, i.e. $n = 64, 256, 1024, 4096$ tokens. Four attention operators are compared: fused standard attention (SDPA); naive standard attention, which materialises the $n \times n$ matrix explicitly; Linformer with $k = 64$; and Performer with $m = 64$. For each, we measure GFLOPs and latency at batch size 1 (5 warm-up passes; 50 timed passes, or 20 on the CPU for $n \ge 1024$) on the T4 (fp16) and on the laptop CPU (fp32, 4 threads), and peak GPU memory at batch size 32.

### 3.10.7 Qualitative analyses

We also produce reliability diagrams, CLS-attention-map visualisations of teacher and students, and Pareto fronts of the primary metric against parameters and against CPU latency.

## 3.11 Statistical Analysis

Each student configuration is repeated with two or three seeds (Table 3.1), and we report the mean ± standard deviation over seeds. Statistical analysis is carried out on the primary metric by planned, paired comparisons (`analysis/aggregate.py`). The comparison families are:

- **Strategy (RQ1):** progressive vs. direct, for each available (attention, knowledge) cell, and for the nano student (A1);
- **Knowledge (RQ2):** output + feature vs. output, for each strategy (standard attention);
- **Attention (RQ3):** Linformer vs. standard and Performer vs. standard, for each strategy (feature knowledge);
- **Distillation vs. supervision:** direct output + feature KD vs. CE, for each attention type.

Three complementary procedures are used.

**Paired $t$-test across seeds.** For configurations $A$ and $B$ evaluated on the same seeds $s = 1, \dots, S$, with differences $\delta_s = m^A_s - m^B_s$,

$$
t = \frac{\bar{\delta}}{s_\delta / \sqrt{S}}, \qquad \bar{\delta} = \frac{1}{S}\sum_s \delta_s, \quad s_\delta^2 = \frac{1}{S-1}\sum_s (\delta_s - \bar{\delta})^2,
$$

compared with a Student $t$ distribution with $S - 1$ degrees of freedom (two-sided). With $S \in \{2, 3\}$ this test has low power, so it is complemented by tests on per-sample predictions.

**McNemar's test** [@mcnemar1947] on per-sample correctness, for single-label tasks. For paired runs of $A$ and $B$ with the same seed, let $n_{01}$ be the number of test images that $A$ classifies correctly and $B$ incorrectly, and $n_{10}$ the reverse. Under the null hypothesis of equal error rates, $n_{01} \sim \mathrm{Binomial}(n_{01} + n_{10}, \tfrac{1}{2})$. We pool the discordant counts over the paired seeds and use the **exact** two-sided binomial test:

$$
p = \min\Big(1,\; 2 \sum_{j=0}^{\min(n_{01}, n_{10})} \binom{n_{01}+n_{10}}{j} 2^{-(n_{01}+n_{10})}\Big).
$$

McNemar's test is not applicable to the multi-label ChestMNIST task.

**Bootstrap confidence intervals** [@efron1993bootstrap]. For the difference in the primary metric between two configurations, the test set is resampled with replacement 1,000 times. The metric difference is recomputed on each resample from the stored test logits, with both models evaluated on the same resampled indices, and the 2.5th and 97.5th percentiles give a 95% percentile interval. For ChestMNIST the interval is computed on the difference in mean AUROC. Bootstrap intervals quantify test-set sampling uncertainty, whereas seed variation quantifies training uncertainty. <!-- NOTE: bootstrap CIs are specified here but not yet implemented in analysis/aggregate.py. -->

**Multiple-comparison correction.** Within each dataset, the $p$-values of all planned comparisons form one family and are corrected with the Holm–Bonferroni step-down procedure [@holm1979]. The ordered $p$-values $p_{(1)} \le \dots \le p_{(m)}$ are adjusted to

$$
\tilde{p}_{(r)} = \min\Big(1,\; \max_{r' \le r} (m - r' + 1)\, p_{(r')}\Big),
$$

which controls the family-wise error rate at level 0.05 without assuming independence.

**Factorial effects.** For each factor we report its **main effect** as the mean paired difference averaged over the levels of the other factors within the complete factorial cells (Section 3.2), together with the **interactions** strategy × knowledge (standard attention) and strategy × attention (feature knowledge). An interaction is the difference of paired differences, e.g. $(\text{prog} - \text{dir})_{\text{feat}} - (\text{prog} - \text{dir})_{\text{out}}$. A hypothesis is considered supported on a dataset when the corresponding effect has the predicted sign and is significant after Holm correction.

## 3.12 Experimental Grid and Compute Budget

### 3.12.1 Original design

The original design followed the proposal at full scale: teacher fine-tuning for 3 epochs on the large datasets (10 for DermaMNIST, 20 for RetinaMNIST); student and TA budgets of 100 / 50 / 40 / 100 / 200 epochs; 8 / 4 / 4 / 8 / 16 views per image; three TAs per dataset (TA-CE, TA-out, TA-feat); the full $3 \times 2 \times 2$ factorial plus three CE baselines (15 student runs per seed); three seeds on all five datasets; and ablations A1 and A2 on all datasets with three seeds. That is about 350 TA and student runs, which we estimated at about **40 T4-hours**.

### 3.12.2 Budget revision

The Colab account used for the GPU work has no subscription and no paid compute units. Its T4 is free-tier: about four hours per session, a daily usage quota, and no guarantee of availability. The original design could not be completed in a reasonable time under these conditions. We therefore revised it to fit about **10–12 T4-hours spread over several sessions**, guided by two principles: keep every planned comparison of RQ1–RQ4 inside a complete factorial cell on every dataset, and cut repetitions and epochs before cutting factors. The changes are:

1. **Epochs.** Teacher fine-tuning: 2 / 2 / 1 / 8 / 20 epochs. Students and TAs: 50 / 25 / 15 / 50 / 100 epochs (CIFAR-100 / Tiny-ImageNet / ChestMNIST / DermaMNIST / RetinaMNIST). The cut is largest on the large datasets, where an epoch is most expensive.
2. **Views.** Views used per image: 4 / 2 / 2 / 8 / 16. The banks of the large datasets hold more views than are used. Fewer views reduce the teacher's caching cost ($N \cdot V$ forward passes of an 86M-parameter model at $224^2$, the dominant teacher cost) and the GPU memory needed to keep the bank resident. The small medical datasets keep all their views.
3. **Core grid: 11 runs per seed** instead of 15. Output-only distillation is kept for standard-attention students, which answers RQ1 and RQ2 in a complete $2 \times 2$ cell. Linformer and Performer students are distilled with output + feature knowledge, which answers RQ1 and RQ3 in a complete $3 \times 2$ cell. Output-only distillation of efficient students is available as an extension. The TA-CE reference run moves to the ablations.
4. **Seeds.** Three seeds on CIFAR-100 and DermaMNIST; two on ChestMNIST and Tiny-ImageNet, the two largest and most expensive datasets.
5. **Ablations** on CIFAR-100 only: A1 (nano student: CE, direct and progressive with both knowledge types; 5 runs) and A2 (attention transfer, direct and progressive; 2 runs) with two seeds each; A3 ($T \in \{1, 2, 8\}$ in addition to the main $T = 4$) and A4 ($k \in \{8, 32, 64\}$ and $m \in \{16, 32, 128\}$ in addition to the main $k = 16$ and $m = 64$, with direct feature KD) with one seed; plus TA-CE.
6. **RetinaMNIST at $64^2$.** RetinaMNIST is small (1,080 training images) but has the most views (16) and epochs (100). Its teacher was fine-tuned and cached on the T4 at $128^2$-bank resolution, and its TAs and students are trained at $64^2$ (64 tokens). The grid was first started on the laptop CPU, but the laptop's 8 GB of RAM repeatedly ran out of memory, so the final RetinaMNIST runs were trained on the Colab A100 (below); the local CPU runs were discarded.
7. **Priority queue.** The GPU queue (`scripts/t4_queue.sh`, later `scripts/gpu_queue.sh`) runs, in order: the attention-scaling benchmark; seed 0 of the complete pipeline (teacher, TAs, core grid) on CIFAR-100, DermaMNIST, ChestMNIST and Tiny-ImageNet; seed 1 on all four; seed 2 on CIFAR-100 and DermaMNIST; the ablations; and finally a check that every teacher has its evaluation and profiling record. Every step is resumable: finished runs are skipped, and interrupted runs resume from their last five-epoch checkpoint on Google Drive. An exhausted quota therefore still leaves complete seed-0 results for all datasets.

**Table 3.4.** Final experimental grid (number of training runs, excluding teachers).

| Dataset | Device | TAs | Core runs / seed | Seeds | Core student runs | Ablation runs | Total |
|---|---|---|---|---|---|---|---|
| CIFAR-100 | T4 / A100 | 2 | 11 | 3 | 33 | 24 (A1: 10, A2: 4, A3: 3, A4: 6, TA-CE: 1) | 59 |
| Tiny-ImageNet | A100 | 2 | 11 | 2 | 22 | — | 24 |
| ChestMNIST | A100 | 2 | 11 | 2 | 22 | — | 24 |
| DermaMNIST | T4 / A100 | 2 | 11 | 3 | 33 | — | 35 |
| RetinaMNIST | A100 | 2 | 11 | 3 | 33 | — | 35 |
| **Total** | | **10** | | | **143** | **24** | **177** |

In addition, five teachers are fine-tuned and cached (CIFAR-100, DermaMNIST and RetinaMNIST on the T4; Tiny-ImageNet and ChestMNIST on the A100), and the ten TAs are cached. *Device* is where the runs were trained; all latency measurements use the T4 and the laptop CPU in isolation (Section 3.10.5).

**Consequences.** The reduced budgets lower the absolute accuracy of all students compared with longer schedules [@beyer2022patient]. Since every configuration within a dataset shares exactly the same budget, view bank and caches, the *comparisons* between configurations, which are the object of this study, remain controlled. Two seeds on ChestMNIST and Tiny-ImageNet reduce the power of seed-level tests there. Per-sample McNemar tests and bootstrap intervals compensate in part, since they draw on 10,000–22,000 test images. RetinaMNIST at $64^2$ falls in the 64-token regime, so DermaMNIST is the only main-grid dataset with 256 tokens. These consequences are revisited in the discussion of threats to validity (Chapter 5).

## 3.13 Experimental Environment

**Table 3.5.** Hardware and software.

| Component | Specification | Used for |
|---|---|---|
| Google Colab, CPU-only runtime (free) | about 12 GB RAM | dataset download, view-bank construction, statistics; output written to Google Drive |
| Google Colab, NVIDIA T4 runtime (free tier) | 16 GB GPU memory, about 12 GB host RAM; about 4 h per session under a daily quota | teacher fine-tuning and caching; TA and student training (four datasets); GPU profiling; GPU attention benchmark |
| Google Colab Pro, NVIDIA A100 runtime | 40 GB or 80 GB GPU memory, High-RAM host; compute units | remaining seeds, Tiny-ImageNet, ChestMNIST and RetinaMNIST grids, ablations; six dataset lanes run concurrently on one GPU (about 2× more cost-effective than the T4); latency is *not* measured here because the lanes share the GPU |
| Laptop (local) | Intel Core i5-8350U (4 cores / 8 threads, 1.7 GHz base), 8 GB RAM, no discrete GPU, Linux | CPU latency profiling (edge proxy); CPU attention benchmark (4 threads); analysis, figures and writing |
| Storage | Google Drive (`MyDrive/vitkd`) | view banks, checkpoints, caches and results shared between runtimes |
| Software | Python 3.12, PyTorch 2.x (SDPA kernels), timm, medmnist, NumPy, SciPy, scikit-learn | all experiments |

The laptop's 8 GB of RAM constrains local work: an attempt to train the RetinaMNIST grid locally was stopped after repeated out-of-memory events, and the laptop was then used only for profiling, analysis and writing. The free T4 quota was exhausted after the first session, so the study moved to Colab Pro, where the A100 runs several dataset lanes in parallel; run locks let two lanes share one run list.

## 3.14 Reproducibility

Several measures make the study reproducible.

- **Code and configuration.** All code is in the `vitkd/` package of the project repository: data and view bank, models, losses, metrics, training, caching, grid and efficiency profiling. The analysis scripts are in `analysis/`. The complete grid of a dataset is produced by one command (`python -m vitkd.grid --dataset <name> --stage all`), and the GPU queue by `scripts/gpu_queue.sh` (parallel per-dataset lanes).
- **Determinism of data.** Validation splits and view banks are generated from fixed seeds, and MedMNIST splits are official. The view bank and caches are shared by all runs of a dataset.
- **Seeds.** Every run is seeded (Section 3.9.4), and its seed is part of its name. GPU kernels are not forced into deterministic mode, so re-runs agree up to floating-point non-determinism.
- **Run records.** Every run writes a `result.json` file with its full argument list, epoch count, parameter count, training time, per-epoch log, validation and test metrics, CKA values and efficiency profile. It also writes its test logits (fp16) to the results directory. All tables, figures and statistical tests are regenerated from these files, and no number is typed by hand.
- **Resumability.** Runs checkpoint every five epochs, including optimiser, gradient-scaler and random-number-generator states, and resume after disconnects. Completed runs are skipped.
- **No test-set selection.** The final-epoch model is reported, and the test set is used only for the final evaluation.

## 3.15 Chapter Summary

This chapter presented a controlled factorial study of ViT distillation. A ViT-B/16 teacher is compressed about 31× into a 2.7M-parameter plain-ViT student, directly or through a 10.7M-parameter assistant, with output or output + feature knowledge, and with standard, Linformer or Performer attention, on two natural-image and three medical datasets. A cached view bank makes the distillation consistent and offline, so the teacher is never run during student training. The loss functions, the pipeline, the hyper-parameters, the metrics (predictive, clinical, calibration, representational and efficiency) and the statistical protocol were defined exactly as implemented. The compute budget was described honestly: the original design of about 350 runs was reduced to 177 runs that fit a free-tier T4 session and a modest Colab Pro A100 budget, while every planned comparison stays within a complete factorial cell. Chapter 4 reports the results of this design.

# Chapter 2: Literature Review

## 2.1 Introduction

This chapter reviews the theory and prior work underlying the thesis. Section 2.2 introduces knowledge distillation (KD) formally and surveys its three main families: response-, feature- and relation-based KD. It also reviews the evidence on when KD works. Section 2.3 presents the Transformer and the Vision Transformer (ViT) and reviews ViT compression by pruning, quantisation, efficient architecture design and distillation. Section 2.4 covers progressive and teacher-assistant distillation, the central technique of the thesis. Section 2.5 reviews efficient attention mechanisms and analyses their complexity. Section 2.6 discusses distillation and compact models in medical imaging, including the MedMNIST benchmarks used in this work. Section 2.7 summarises the most relevant studies and their limitations in a table, and Section 2.8 states the research gap that the thesis addresses.

## 2.2 Knowledge Distillation Fundamentals

### 2.2.1 Problem formulation

Let $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^N$ be a labelled training set with $C$ classes. A *teacher* $\mathcal{T}$, usually large and accurate, has already been trained, and a smaller *student* $\mathcal{S}$ is to be trained. For a model $f$, let $z^f(x) \in \mathbb{R}^C$ denote its logits and

$$
p^f_c(x; T) = \frac{\exp\big(z^f_c(x)/T\big)}{\sum_{j=1}^{C} \exp\big(z^f_j(x)/T\big)}
$$

its softmax output at *temperature* $T > 0$; $T = 1$ gives the usual softmax. Knowledge distillation adds to the student's ordinary supervised loss one or more terms that make the student imitate some aspect of the teacher: its outputs, its intermediate representations, or the relations it induces between examples. Gou et al. [@gou2021survey] organise the literature by the type of knowledge transferred (response-, feature- and relation-based), the training scheme (offline, online, self-distillation) and the teacher–student architecture. We follow this taxonomy.

The *training scheme* matters for this thesis. In **offline** KD the teacher is trained first and kept fixed while the student learns. In **online** KD teacher and student, or a cohort of peers, are trained together. In **self-distillation** a network learns from itself, for example from its own earlier predictions. Offline KD is the most common scheme and the one used here. Because the teacher is fixed, its outputs can be computed in advance and stored, which the method of Chapter 3 exploits.

### 2.2.2 Response-based distillation

Hinton et al. [@hinton2015distilling] proposed training the student on the teacher's *softened* output distribution. A trained classifier usually assigns most of its probability mass to the correct class, but the small probabilities it assigns to the incorrect classes are informative. A picture of a dog may receive a probability of $10^{-3}$ for "wolf" and $10^{-7}$ for "car". This "dark knowledge" encodes the similarity structure the teacher has learned between classes. Raising the temperature $T$ flattens the distribution and amplifies these differences. The distillation loss is the Kullback–Leibler divergence between the tempered teacher and student distributions,

$$
\mathcal{L}_{\text{KD}} = T^2 \, \mathrm{KL}\Big(p^{\mathcal{T}}(\cdot; T) \,\Big\|\, p^{\mathcal{S}}(\cdot; T)\Big) = T^2 \sum_{c=1}^{C} p^{\mathcal{T}}_c \log \frac{p^{\mathcal{T}}_c}{p^{\mathcal{S}}_c},
$$

and the student minimises a convex combination with the cross-entropy on the hard labels,

$$
\mathcal{L} = (1 - \alpha)\, \mathcal{L}_{\text{CE}}\big(p^{\mathcal{S}}(\cdot;1), y\big) + \alpha\, \mathcal{L}_{\text{KD}} .
$$

The factor $T^2$ has a precise justification. The gradient of the KL term with respect to a student logit is

$$
\frac{\partial\, \mathrm{KL}}{\partial z^{\mathcal{S}}_c} = \frac{1}{T}\big(p^{\mathcal{S}}_c - p^{\mathcal{T}}_c\big).
$$

When $T$ is large compared with the logits, $\exp(z/T) \approx 1 + z/T$. If the logits have zero mean, this gives $p^{\mathcal{S}}_c - p^{\mathcal{T}}_c \approx (z^{\mathcal{S}}_c - z^{\mathcal{T}}_c)/(CT)$, so the gradient is approximately $(z^{\mathcal{S}}_c - z^{\mathcal{T}}_c)/(C T^2)$. Two conclusions follow. First, in the high-temperature limit, KD becomes matching logits with a squared error, a form of model compression studied earlier. Second, the gradient magnitudes scale as $1/T^2$, so multiplying by $T^2$ keeps the relative contribution of the soft and hard terms roughly unchanged as $T$ varies. Typical values are $T \in [2, 8]$ and $\alpha \in [0.5, 0.9]$. This thesis uses $T = 4$ and $\alpha = 0.9$, with a temperature ablation (Chapter 3).

Several refinements of response-based KD have been proposed. *Decoupled* formulations separate the target-class and non-target-class parts of the KL term and reweight them. TopKD [@wang2025topkd], for example, rescales the top-ranked non-target logits to strengthen the transfer of the most informative dark knowledge, and reports gains for CNN students on CIFAR-100, ImageNet and Tiny-ImageNet. DeiT [@touvron2021deit] uses *hard-label* distillation: the student is trained with cross-entropy against the teacher's argmax prediction $y_{\mathcal{T}} = \arg\max_c z^{\mathcal{T}}_c$ in addition to the ground truth. Hard-label distillation works well for ViTs when the teacher sees the same augmented image as the student.

**Multi-label outputs.** The softmax formulation assumes mutually exclusive classes. For multi-label problems such as chest-X-ray diagnosis, where an image may carry several findings, each label $c$ is better modelled as an independent Bernoulli variable with probability $\sigma(z_c)$, where $\sigma$ is the logistic function. Distillation then matches the per-label tempered Bernoulli distributions $\sigma(z^{\mathcal{S}}_c/T)$ and $\sigma(z^{\mathcal{T}}_c/T)$, for example with a binary cross-entropy. This variant is used for ChestMNIST in Chapter 3.

### 2.2.3 Feature-based distillation

The output distribution is a narrow channel: for $C$ classes it carries at most $C-1$ degrees of freedom per example. Feature-based KD supervises intermediate representations as well. FitNets [@romero2015fitnets] introduced *hints*. A *guided* layer of the student, with output $u^{\mathcal{S}}(x)$, is trained to predict a *hint* layer of the teacher, $u^{\mathcal{T}}(x)$, through a learnable regressor $r(\cdot)$ that resolves differences in width:

$$
\mathcal{L}_{\text{hint}} = \frac{1}{2}\big\| u^{\mathcal{T}}(x) - r\big(u^{\mathcal{S}}(x)\big) \big\|_2^2 .
$$

FitNets used hints to train students that are *thinner and deeper* than the teacher, which are difficult to optimise from labels alone. The regressor is discarded after training, so it adds no inference cost.

*Attention transfer* [@zagoruyko2017attention] matches spatial *attention maps* instead of raw activations. For a CNN feature map $A \in \mathbb{R}^{c \times h \times w}$, an attention map is obtained by aggregating over channels, e.g. $Q = \sum_{j=1}^{c} |A_j|^2$. The loss compares the $\ell_2$-normalised, vectorised maps,

$$
\mathcal{L}_{\text{AT}} = \sum_{\ell \in \mathcal{I}} \Big\| \frac{Q^{\mathcal{S}}_\ell}{\|Q^{\mathcal{S}}_\ell\|_2} - \frac{Q^{\mathcal{T}}_\ell}{\|Q^{\mathcal{T}}_\ell\|_2} \Big\|_p ,
$$

with $p = 2$, over a set $\mathcal{I}$ of layer pairs. Normalisation makes the loss depend only on *where* the network attends, not on the magnitude of its activations, so maps can be compared across architectures of different widths. In Transformers an attention map is available explicitly, as the softmax attention matrix. The attention of the CLS token over the patch tokens is a natural analogue of the CNN attention map, and this thesis transfers it in an ablation.

Feature-based KD for Transformers faces two practical problems: choosing which layers to match, and handling differences in width and in sequence length between teacher and student. The target-aware transformer [@lin2022targetaware] reconfigures the student's features through an attention-based module, so that each teacher position is matched against a learned combination of student positions rather than the same spatial location. This alleviates the semantic mismatch between architectures. A simpler alternative, adopted in this thesis, is to match *pooled* representations (the CLS token and the mean of the patch tokens), which are independent of sequence length, after projection to the teacher's width and layer normalisation.

### 2.2.4 Relation-based distillation

Relation-based KD transfers the *structure* of the teacher's representation space rather than individual outputs. Relational KD (RKD) [@park2019relational] penalises differences in pairwise distances and triplet angles between the embeddings $t_i = f^{\mathcal{T}}(x_i)$ and $s_i = f^{\mathcal{S}}(x_i)$ of a mini-batch. The distance-wise loss is

$$
\mathcal{L}_{\text{RKD-D}} = \sum_{(i,j)} \ell_\delta\Big( \frac{\|t_i - t_j\|_2}{\mu_t},\; \frac{\|s_i - s_j\|_2}{\mu_s} \Big),
$$

where $\mu$ is the mean pairwise distance in the batch and $\ell_\delta$ is the Huber loss. The angle-wise loss compares $\cos \angle t_i t_j t_k$ with $\cos \angle s_i s_j s_k$. Since only relative geometry is matched, relation-based KD needs no projector between widths. Relational knowledge is not used as a training signal in this thesis. A closely related idea, however, is used for *analysis*: linear centred kernel alignment (CKA) [@kornblith2019cka] compares the Gram matrices of two representations and measures how similar the geometry of the student's representation space is to the teacher's (Section 3.9).

### 2.2.5 Self-distillation and progressive refinement of targets

In self-distillation the "teacher" is the model itself. Progressive self-knowledge distillation (PS-KD) [@kim2021pskd] trains a network on a mixture of the hard labels and its own predictions from the previous epoch. The weight of the self-predictions grows linearly over training. This progressively softens the targets and acts as an adaptive label smoothing, and it improves accuracy and calibration on image classification, object detection and machine translation. Self-distillation is a single-model technique and does not compress the model. It shows, however, that the *schedule* by which knowledge is introduced matters, an idea that progressive teacher–student distillation takes further.

### 2.2.6 When does distillation work?

A body of work has questioned the assumption that a better teacher gives a better student.

- **Capacity gap.** Cho and Hariharan [@cho2019efficacy] showed that more accurate teachers do not necessarily make better teachers. When the student's capacity is far below the teacher's, the student cannot mimic the teacher and its accuracy can drop below what a smaller teacher would yield. They proposed stopping the teacher's training early, so that its outputs are easier to follow. This *capacity-gap* problem motivates teacher assistants (Section 2.4).
- **Fidelity versus generalisation.** Stanton et al. [@stanton2021does] separated the student's *fidelity*, its agreement with the teacher, from its *generalisation*. Students often fail to match the teacher's predictive distribution even when they have enough capacity to do so. The main reason is optimisation difficulty, compounded by the limited data seen during distillation. Better fidelity does not always mean better test accuracy, but the gap between teacher and student is largely a failure to match.
- **Consistency and patience.** Beyer et al. [@beyer2022patient] treated distillation as *function matching*: the student should match the teacher's function on as many inputs as possible. Two principles emerged. First, teacher and student must see the **same** augmented view of each image (*consistency*). Precomputing teacher outputs on clean images and training the student on augmented versions, a common shortcut, was clearly inferior. Second, distillation benefits from very long schedules (*patience*). It continued to improve over thousands of epochs, and aggressive mixing augmentations helped by enlarging the support of the function being matched.

These findings shape the method of this thesis. The capacity gap motivates the comparison between direct and progressive distillation. The fidelity results motivate measuring student–teacher similarity (CKA) alongside accuracy. The consistency principle directly motivates the *view bank* (Section 3.3): the teacher's outputs are cached on a fixed set of augmented views, and the student is trained on exactly the same views. This reconciles the cost advantage of precomputed targets with consistent teaching.

## 2.3 Vision Transformers and Their Compression

### 2.3.1 Self-attention and the Transformer

The Transformer [@vaswani2017attention] processes a sequence of $n$ tokens $X \in \mathbb{R}^{n \times d}$. A single attention head computes queries, keys and values $Q = XW_Q$, $K = XW_K$, $V = XW_V$ with $W_Q, W_K, W_V \in \mathbb{R}^{d \times d_h}$, and

$$
\mathrm{Attn}(Q, K, V) = \mathrm{softmax}\Big( \frac{QK^\top}{\sqrt{d_h}} \Big) V .
$$

Row $i$ of the $n \times n$ attention matrix $P = \mathrm{softmax}(QK^\top/\sqrt{d_h})$ is a probability distribution saying how much token $i$ draws from every other token. Scaling by $\sqrt{d_h}$ keeps the logits at unit variance when the entries of $Q$ and $K$ do. *Multi-head* self-attention (MHSA) runs $h$ heads in parallel with $d_h = d/h$, concatenates their outputs and applies an output projection $W_O \in \mathbb{R}^{d \times d}$. A Transformer block combines MHSA with a position-wise two-layer MLP, residual connections and layer normalisation (LN). In the *pre-norm* arrangement used by ViTs:

$$
X' = X + \mathrm{MHSA}\big(\mathrm{LN}(X)\big), \qquad X'' = X' + \mathrm{MLP}\big(\mathrm{LN}(X')\big).
$$

**Cost.** For one block, the four projections cost $4nd^2$ multiply–accumulates (MACs), and an MLP with hidden width $4d$ costs $8nd^2$. Forming $QK^\top$ and multiplying by $V$ costs $2n^2 d$ MACs, and the attention matrix needs $O(hn^2)$ memory. For short sequences the $12nd^2$ term dominates. Once $n$ exceeds about $6d$, the quadratic attention term dominates. This quadratic dependence on sequence length is the main computational bottleneck of Transformers for high-resolution images and long documents, and it motivates the efficient attention mechanisms of Section 2.5.

### 2.3.2 The Vision Transformer

Dosovitskiy et al. [@dosovitskiy2021vit] applied a standard Transformer encoder to images with minimal changes. An image $x \in \mathbb{R}^{H \times W \times c}$ is split into $n = HW/p^2$ non-overlapping patches of size $p \times p$. Each patch is flattened and linearly projected to $d$ dimensions, which is equivalent to a convolution with kernel size and stride $p$. A learnable CLS token is prepended, and learnable positional embeddings $E_{\text{pos}} \in \mathbb{R}^{(n+1) \times d}$ are added:

$$
X_0 = \big[\, x_{\text{cls}};\; x^1_p E;\; \dots;\; x^n_p E \,\big] + E_{\text{pos}} .
$$

After $L$ blocks, a linear head applied to the layer-normalised CLS token produces the logits. The standard configurations are ViT-Ti ($d = 192$, 3 heads), ViT-S ($d = 384$, 6 heads) and ViT-B ($d = 768$, 12 heads, about 86M parameters), all with 12 blocks. The student and teacher-assistant widths in this thesis follow the ViT-Ti and ViT-S widths, at reduced depth.

**Data hunger.** ViTs have weaker inductive biases than CNNs. Locality and translation equivariance are not built in and must be learned. Trained on ImageNet-1k from scratch with a standard recipe, ViTs underperform comparable CNNs; pretrained on ImageNet-21k or JFT-300M they surpass them [@dosovitskiy2021vit]. Steiner et al. [@steiner2022augreg] studied the interplay of data, augmentation and regularisation (the "AugReg" study) and showed that the right combination of augmentation and regularisation can compensate for an order of magnitude less data. Their released checkpoints, including the ImageNet-21k-pretrained, ImageNet-1k-fine-tuned ViT-B/16 available in timm [@wightman2019timm], are strong and widely used initialisations, and one of them serves as the teacher in this thesis. Data hunger also matters for distillation. A small ViT trained from scratch on a small dataset generalises poorly, so the extra signal provided by a teacher could be particularly valuable, and the size of the capacity gap could be particularly harmful.

**Hierarchical ViTs.** The Swin Transformer [@liu2021swin] computes attention within local windows that shift between consecutive layers, and it merges patches to build a multi-scale feature pyramid. Its cost is linear in image size and it serves as a general backbone for detection and segmentation. Window attention is itself an efficient-attention mechanism, a sparse, local pattern, but it changes the architecture throughout and is not a drop-in replacement for global attention.

### 2.3.3 Compression of Vision Transformers

Approaches to compressing ViTs fall into four families. They are complementary and can be combined.

**Pruning** removes parts of a trained network that contribute little to its output. *Unstructured* pruning zeroes individual weights by magnitude or sensitivity. It reduces storage but gives speed-ups only with sparse kernels. *Structured* pruning removes whole attention heads, MLP neurons or blocks, and yields dense, smaller models. For ViTs, a third form is specific and effective: *token pruning or merging*, which drops or merges uninformative patch tokens as depth increases and so reduces $n$ and the quadratic attention cost. Pruning usually needs fine-tuning, often with distillation from the unpruned model, to recover accuracy. <!-- TODO(cite): add pruning / token-pruning references to references.bib (e.g. head pruning, DynamicViT, ToMe). -->

**Quantisation** represents weights, and often activations, with fewer bits, for example 8-bit integers instead of 32-bit floats. This reduces model size by up to 4× and enables integer arithmetic. Post-training quantisation needs only a small calibration set. Quantisation-aware training simulates the reduced precision during training. ViTs pose specific difficulties, chiefly the heavy-tailed distributions of post-softmax and post-LayerNorm activations, which have led to specialised quantisers. Quantisation is orthogonal to the question studied here: a distilled student can be quantised afterwards. <!-- TODO(cite): add ViT quantisation references to references.bib (e.g. PTQ4ViT, FQ-ViT). -->

**Efficient architecture design** builds small models directly. MobileViT [@mehta2022mobilevit] interleaves MobileNet-style convolutions with Transformer blocks that operate on unfolded patches, combining local inductive bias with global processing in a model of a few million parameters suited to mobile devices. TinyViT [@wu2022tinyvit] designs a family of small hierarchical ViTs (5M–21M parameters) and pretrains them by distillation on ImageNet-21k.

**Knowledge distillation** is the fourth family and the focus of this thesis. DeiT [@touvron2021deit] showed that ViTs can be trained competitively on ImageNet-1k alone with strong augmentation and regularisation, and that distillation improves them further. DeiT adds a *distillation token* to the input sequence alongside the CLS token. The distillation token interacts with the patch tokens through attention, and its output head is trained to reproduce the teacher's prediction. With hard-label distillation the objective is

$$
\mathcal{L}_{\text{DeiT}} = \tfrac{1}{2}\, \mathcal{L}_{\text{CE}}\big(\psi(z_{\text{cls}}), y\big) + \tfrac{1}{2}\, \mathcal{L}_{\text{CE}}\big(\psi(z_{\text{dist}}), y_{\mathcal{T}}\big),
$$

where $\psi$ is the softmax. Interestingly, a CNN teacher (RegNet) produced better ViT students than a ViT teacher, presumably because it transfers the convolutional inductive bias that the student lacks. TinyViT [@wu2022tinyvit] distils *during pretraining* and avoids the cost of running the large teacher at every step by **storing the teacher's sparse top-$k$ logits and the augmentation parameters in advance**. The stored augmentations are replayed, so the student sees the same view the teacher saw. This is the closest prior work to the view-bank protocol of this thesis. TinyViT stores the augmentation *parameters* and regenerates the views. We store the views themselves, together with dense logits, pooled hidden features and attention maps, so that feature- and attention-level knowledge can also be distilled offline.

These works focus on designing a strong student *architecture* and recipe. In contrast, this thesis keeps the student family fixed and varies the **distillation pipeline**, the **type of knowledge** and the **attention mechanism** in a controlled way.

## 2.4 Progressive and Teacher-Assistant Distillation

### 2.4.1 Teacher-assistant knowledge distillation

Mirzadeh et al. [@mirzadeh2020takd] addressed the capacity gap directly. Instead of distilling a large teacher $\mathcal{T}$ straight into a small student $\mathcal{S}$, they first distil $\mathcal{T}$ into a *teacher assistant* $\mathcal{A}$ of intermediate size and then distil $\mathcal{A}$ into $\mathcal{S}$:

$$
\mathcal{T} \;\xrightarrow{\;\text{KD}\;}\; \mathcal{A} \;\xrightarrow{\;\text{KD}\;}\; \mathcal{S}.
$$

In experiments with plain CNNs and ResNets on CIFAR-10, CIFAR-100 and ImageNet, TAKD consistently outperformed both direct KD and supervised training of the student. They also found that the best assistant size lies roughly midway between teacher and student in terms of accuracy. Chains of several assistants improved results further, with diminishing returns. They explained the benefit by two arguments. The assistant's outputs are easier for the student to fit, so the student's *approximation* error is lower. The assistant, distilled from the teacher, also regularises better than the teacher's own output would.

### 2.4.2 Multiple assistants and curricula

Densely guided KD (DGKD) [@son2021dgkd] observed an error-avalanche problem in TA chains: a mistake made by an assistant propagates to every later model in the chain. In DGKD, each model in the chain is distilled from *all* larger models simultaneously, the teacher and all previous assistants, and some of these guides are dropped stochastically during training, which acts as a regulariser. DGKD improved on TAKD for ResNet, VGG and WRN students on CIFAR-100 and ImageNet. CES-KD [@amara2022ceskd] uses a curriculum: training samples are ranked by difficulty, and each sample is assigned to one teacher from a set of different sizes, easy samples to the larger and hard samples to the smaller, so that a student is guided by the teacher best suited to each sample.

### 2.4.3 Progressive and multi-stage distillation in other settings

Progressive, multi-stage distillation appears in many other contexts.

- **Blockwise CNN compression.** Counterclockwise block-by-block KD [@lan2025counterclockwise] compresses a CNN one block at a time, from the deepest block back towards the input. Each block is distilled while the remaining blocks are kept from the teacher, and results are reported for VGG-16 and ResNet-18 on CIFAR-10 and Tiny-ImageNet.
- **Generative models.** P-KDGAN [@zhang2020pkdgan] distils a GAN-based one-class novelty detector progressively in two steps, first transferring the generator and then refining the full model, on CIFAR-10, MNIST and Fashion-MNIST.
- **Dense retrieval.** PROD [@lin2023prod] distils a retrieval model through a sequence of increasingly strong teachers (*teacher progressive*) and with a sample curriculum that concentrates on the examples where the student still differs from the teacher (*data progressive*).
- **Language models.** Iterative structured KD [@musaeus2025iskd] compresses GPT-2 and Phi-1 layer by layer, distilling one replaced layer at a time.
- **Vision–language models.** HKD4VLM [@zhang2025hkd4vlm] combines pyramid-like progressive distillation with ternary-coupled refinement for hallucination and factuality detection in multimodal models.

These studies show that progressive distillation helps across modalities and tasks. **None of them, however, examines ViT students, efficient attention in the student, or medical images.** The CNN results on TAKD and DGKD also need not transfer to ViTs. A ViT student trained from scratch on a small dataset has very different optimisation dynamics and inductive biases. A ViT assistant is itself a data-hungry ViT trained from scratch, so it may be a weaker intermediate teacher than a CNN assistant. Whether the benefit of the intermediate step survives in this regime is the subject of RQ1.

### 2.4.4 Knowledge type along the chain

In TAKD and DGKD, distillation along the chain is response-based. When feature-based knowledge is used, a choice arises: should the student's features be matched to the assistant's or to the teacher's? If the assistant is trained with output knowledge only, its intermediate features are not shaped by the teacher at all, and using them as hints for the student transfers only what the assistant learned by itself. A consistent design trains the assistant with the same knowledge type that is later used for the student, so that feature knowledge flows from teacher to assistant to student. Chapter 3 adopts this design: one assistant per knowledge type. To our knowledge, the interaction between knowledge type and progressive distillation (RQ2) has not been measured for ViTs.

## 2.5 Efficient Attention Mechanisms

### 2.5.1 Taxonomy

Tay et al. [@tay2022efficient] survey the large literature on efficient Transformers and classify the approaches by how they reduce the $O(n^2)$ cost of attention:

1. **Fixed or learned sparse patterns.** Each token attends to a subset of tokens: local windows, strided or dilated patterns, global tokens, or content-based buckets. Swin's shifted windows [@liu2021swin] are a vision example.
2. **Low-rank and projection methods.** The attention matrix or the keys and values are projected to a lower dimension along the sequence axis, as in Linformer [@wang2020linformer].
3. **Kernel and feature-map methods.** The softmax kernel is replaced by a product of feature maps, so the product $QK^\top$ is never formed, as in Performer [@choromanski2021performer].
4. **Landmark and Nyström methods.** The attention matrix is approximated from a small set of landmark tokens, as in Nyströmformer [@xiong2021nystromformer].
5. **Recurrence and memory.** Segments of a long sequence are processed with a recurrent memory.

Separately from these *approximate* methods, IO-aware implementations such as FlashAttention [@dao2022flashattention] compute **exact** attention much faster. They tile the computation so that the $n \times n$ matrix is never written to slow GPU memory, which reduces the memory to $O(n)$ and the wall-clock time substantially. The arithmetic cost remains $O(n^2 d)$. Fused exact-attention kernels are now standard in deep-learning frameworks, for example PyTorch's scaled-dot-product attention (SDPA). Any approximate method must therefore be compared against a *fused* exact baseline, not against a naive implementation that materialises the attention matrix. Otherwise its practical benefit is overstated.

### 2.5.2 Linformer

Wang et al. [@wang2020linformer] observed that the attention matrix $P$ is approximately low-rank: its spectrum decays quickly, and most of its energy lies in a few singular values. Using the Johnson–Lindenstrauss lemma, they argued that $P$ can be approximated to within $\epsilon$ by a matrix of rank $O(\log n / \epsilon^2)$. Linformer exploits this with two learnable projections $E, F \in \mathbb{R}^{k \times n}$ that compress the keys and values *along the sequence axis*:

$$
\mathrm{Attn}_{\text{Lin}}(Q, K, V) = \mathrm{softmax}\Big( \frac{Q (EK)^\top}{\sqrt{d_h}} \Big) (FV) .
$$

The attention matrix is now $n \times k$, so time and memory are $O(nkd)$ and $O(nk)$, linear in $n$ for fixed $k$. Linformer offers several parameter-sharing schemes: separate $E, F$ per head, *headwise* sharing (one $E, F$ per layer, shared across heads), key–value sharing ($E = F$) and layerwise sharing. Performance was close to a standard Transformer on GLUE and SQuAD with $k$ as small as 128–256 for $n = 512$. Two properties matter for vision. First, $E$ and $F$ are tied to a fixed sequence length $n$, so a Linformer model cannot be applied at a different resolution without re-learning them. Second, because the sequence axis is compressed, Linformer never forms token-to-token attention. Each query attends to $k$ *mixtures* of tokens, so per-token attention maps are not directly available.

### 2.5.3 Performer

Choromanski et al. [@choromanski2021performer] write softmax attention as a kernel. The unnormalised attention between query $q$ and key $k$ is $\kappa(q, k) = \exp(q^\top k)$. If a random feature map $\varphi: \mathbb{R}^{d_h} \to \mathbb{R}^m$ satisfies $\kappa(q, k) = \mathbb{E}_\omega[\varphi(q)^\top \varphi(k)]$, attention can be computed in the order

$$
\widehat{\mathrm{Attn}}(Q, K, V) = \hat{D}^{-1}\, \varphi(Q)\big(\varphi(K)^\top V\big), \qquad \hat{D} = \mathrm{diag}\big(\varphi(Q)\, \varphi(K)^\top \mathbf{1}_n\big),
$$

where the $m \times d_h$ matrix $\varphi(K)^\top V$ is computed first and the $n \times n$ matrix is never formed. Time is $O(nmd)$ and memory $O(nm + md)$. The classical trigonometric random features $\sin$ and $\cos$ give an unbiased estimator but can produce negative kernel estimates. Their variance is high exactly where the kernel is small, which makes the normalisation unstable. The FAVOR+ mechanism instead uses *positive* random features,

$$
\varphi(x) = \frac{1}{\sqrt{m}} \exp\Big( -\frac{\|x\|_2^2}{2} \Big) \big[\exp(\omega_1^\top x), \dots, \exp(\omega_m^\top x)\big]^\top, \qquad \omega_i \sim \mathcal{N}(0, I_{d_h}),
$$

which are unbiased for the softmax kernel and always positive. Variance is reduced further by drawing the $\omega_i$ *orthogonal* to each other (with norms re-drawn from the appropriate $\chi$ distribution). Queries and keys are scaled by $d_h^{-1/4}$ so that $\varphi(q)^\top\varphi(k)$ estimates $\exp(q^\top k / \sqrt{d_h})$. The random features can be redrawn periodically during training, which acts as a regulariser and prevents the model from overfitting to one draw. Performers were evaluated on protein modelling, language modelling and image generation, and the authors noted they had not yet been evaluated thoroughly for discriminative vision tasks.

### 2.5.4 Nyströmformer and other mechanisms

Nyströmformer [@xiong2021nystromformer] approximates the softmax attention matrix by the Nyström method. The sequence is divided into $l$ segments, and the segment means of queries and keys serve as *landmarks* $\tilde{Q}, \tilde{K} \in \mathbb{R}^{l \times d_h}$. Then

$$
\hat{P} = \mathrm{softmax}\Big(\frac{Q\tilde{K}^\top}{\sqrt{d_h}}\Big)\; \mathrm{softmax}\Big(\frac{\tilde{Q}\tilde{K}^\top}{\sqrt{d_h}}\Big)^{+}\; \mathrm{softmax}\Big(\frac{\tilde{Q}K^\top}{\sqrt{d_h}}\Big),
$$

where $^{+}$ is the Moore–Penrose pseudo-inverse, computed iteratively. The cost is $O(nld)$. Unlike Linformer, Nyströmformer does not depend on a fixed sequence length, and it performed well on the Long Range Arena benchmark. Sparse and local mechanisms (window, block and dilated patterns) and hashing-based approaches are reviewed by Tay et al. [@tay2022efficient]. They are not drop-in replacements for global attention in a plain ViT and are not studied here.

### 2.5.5 Complexity comparison

Table 2.1 summarises the per-layer cost of the mechanisms discussed, for $n$ tokens, width $d$, $h$ heads and head width $d_h = d/h$.

**Table 2.1.** Per-layer complexity of attention mechanisms (attention operator only; the $O(nd^2)$ projections and MLP are common to all).

| Mechanism | Time | Memory (attention) | Exact? | Fixed $n$ required? | Token-to-token map available? |
|---|---|---|---|---|---|
| Standard softmax [@vaswani2017attention] | $O(n^2 d)$ | $O(hn^2)$ | yes | no | yes |
| Fused / FlashAttention [@dao2022flashattention] | $O(n^2 d)$ | $O(n d)$ (no $n \times n$ matrix stored) | yes | no | only if recomputed |
| Linformer, rank $k$ [@wang2020linformer] | $O(nkd)$ | $O(hnk)$ | no (low-rank) | yes ($E, F \in \mathbb{R}^{k \times n}$) | no |
| Performer, $m$ features [@choromanski2021performer] | $O(nmd)$ | $O(h(nm + m d_h))$ | no (unbiased estimate) | no | yes, implicitly ($\varphi(Q)\varphi(K)^\top$) |
| Nyströmformer, $l$ landmarks [@xiong2021nystromformer] | $O(nld)$ | $O(h(nl + l^2))$ | no (Nyström) | no | yes, implicitly |
| Window attention, window $w^2$ [@liu2021swin] | $O(n w^2 d)$ | $O(h n w^2)$ | exact within window | no | local only |

A practical consequence follows from this table and from Section 2.3.1. The total cost of a block is $12nd^2 + 2n^2 d$ MACs for standard attention, so the quadratic term exceeds the linear term only when $n > 6d$. For a student with $d = 192$, that is above about 1150 tokens. At the 64–256 tokens of typical low- and medium-resolution image classification, linear attention can save at most a small fraction of the total arithmetic. Its feature maps, projections and lack of kernel fusion can even make it *slower* than fused exact attention. The advantage appears only at long sequences, i.e. at high resolution or with small patches. This is why the thesis complements its main experiments with a scaling benchmark from 64 to 4096 tokens.

### 2.5.6 Efficient attention and distillation

Little work combines efficient attention and distillation. Brown et al. [@brown2023efficient] distilled standard Transformer language models into efficient-attention students (Longformer, Nyströmformer) on GLUE, SQuAD and named-entity recognition. Distilled efficient students retained most of the teacher's performance and were well suited to long inputs. Their study is limited to NLP and direct distillation. In vision, efficient attention has mostly been evaluated with supervised training. Whether a Linformer or Performer ViT student can absorb a teacher's knowledge as well as a standard-attention student, under direct and under progressive distillation, is unknown. That is RQ3 of this thesis. Distilling into an efficient student also raises a technical issue for feature-level knowledge: attention transfer requires token-to-token attention maps, which Linformer does not produce. Feature hints on pooled hidden states, however, apply to any attention mechanism.

## 2.6 Knowledge Distillation in Medical Imaging

### 2.6.1 Need for compact medical models

Deep learning is now central to medical image analysis, including chest radiograph interpretation, dermoscopic lesion classification and diabetic-retinopathy screening from fundus photographs. Transformers have rapidly gained ground in all of these areas. Shamshad et al. [@shamshad2023transformers] review their use for classification, segmentation, detection, reconstruction and report generation, and identify computational cost and the need for large pretraining data as major obstacles to clinical deployment. Many clinical settings need models that run on portable or embedded hardware: point-of-care ultrasound, handheld fundus cameras, mobile dermatoscopes, or hospital workstations without GPUs. In such settings the model must be small and fast, but also *reliable*. A miscalibrated model that is confidently wrong is dangerous, and class imbalance means that accuracy alone can hide poor sensitivity for rare but critical conditions.

KD has been used to build compact medical models. Qin et al. [@qin2021efficient], for example, distil semantic region information from a heavy segmentation network into a lightweight one for CT and MRI segmentation, with large reductions in parameters and computation and small losses in accuracy. Most published medical KD work, however, uses CNNs and a single direct distillation step. Systematic comparisons of distillation *strategies* and *knowledge types* for medical ViTs are rare. Efficient attention in medical ViT students has hardly been studied in a distillation context.

### 2.6.2 Medical tasks and their evaluation

The three clinical problems targeted by the proposal differ in structure, and each needs appropriate metrics:

- **Chest X-ray diagnosis** (NIH ChestX-ray14 [@wang2017chestxray]): 14 thoracic findings, mined from radiology reports, that can co-occur. This is a *multi-label* problem with strong label imbalance. The established metric is the mean per-label AUROC, complemented by sensitivity and specificity at an operating threshold and by average precision.
- **Dermoscopic lesion classification** (HAM10000 [@tschandl2018ham10000], the data of the ISIC 2018 challenge [@codella2019isic2018]): seven diagnostic categories, dominated by melanocytic nevi. Accuracy is misleading under this imbalance, so balanced accuracy (mean per-class recall) and macro-F1 are more informative.
- **Diabetic-retinopathy grading** (DeepDRiD [@liu2022deepdrid]): five *ordinal* severity grades. Confusing grade 0 with grade 4 is far worse than confusing grade 1 with grade 2, so quadratic-weighted Cohen's kappa, which penalises disagreements by the square of their distance, is the standard metric.

For all of these tasks, calibration is clinically important: the expected calibration error (ECE) [@guo2017calibration], the negative log-likelihood and the Brier score. Guo et al. [@guo2017calibration] showed that modern deep networks are often over-confident. Distillation is known to change calibration, because the soft targets act as a learned label smoothing, so calibration must be measured for distilled medical students.

### 2.6.3 MedMNIST

MedMNIST v2 [@yang2023medmnist] is a collection of standardised, pre-processed public medical datasets with official training, validation and test splits, including patient-level splits where patient identifiers exist. It covers 12 2D and 6 3D datasets. ChestMNIST derives from NIH ChestX-ray14, DermaMNIST from HAM10000 and RetinaMNIST from DeepDRiD. The original release used $28 \times 28$ images. MedMNIST+ [@doerrich2025medmnistplus] provides the same datasets at $64^2$, $128^2$ and $224^2$ and benchmarks CNNs and ViTs across resolutions, training schemes and compute budgets. It finds that higher resolutions help but with diminishing returns, and that at reduced resolution, models can be prototyped and compared at a fraction of the cost. MedMNIST+ therefore makes it possible to cover the three clinical tasks of the proposal with fixed, reproducible splits and no credentialed or competition-gated download, at a cost compatible with a study of over a hundred training runs. The price is lower resolution and, for two tasks, a different image source than proposed (HAM10000 instead of ISIC 2019, DeepDRiD instead of APTOS 2019). Chapter 3 discusses this trade-off.

## 2.7 Summary of Related Work

Table 2.2 extends Table 1 of the approved proposal. For each work, it lists the models, domain and datasets, and the limitations relevant to this thesis. The last column indicates which of the thesis's three factors the work addresses: progressive KD (P), feature knowledge (F) and efficient attention (E), plus whether it evaluates on medical images (M).

**Table 2.2.** Related work on knowledge distillation, ViT compression and efficient attention, with limitations relevant to this thesis.

| Year | Work | Models | Area | Datasets | Limitations w.r.t. this thesis | P/F/E/M |
|---|---|---|---|---|---|---|
| 2015 | KD, Hinton et al. [@hinton2015distilling] | Deep MLPs, acoustic models | Classification, speech | MNIST, speech recognition | Response-based, single step; no ViTs | –/–/–/– |
| 2015 | FitNets [@romero2015fitnets] | Thin, deep CNNs | Image classification | CIFAR-10/100, SVHN, MNIST | Hints for CNNs only; single step | –/F/–/– |
| 2017 | Attention transfer [@zagoruyko2017attention] | WRNs, ResNets | Image classification | CIFAR-10, ImageNet, fine-grained sets | CNN activation-based maps; single step | –/F/–/– |
| 2019 | Relational KD [@park2019relational] | ResNets | Metric learning, classification | CUB, Cars, CIFAR-100, Tiny-ImageNet | Relation-based, CNN only; single step | –/F/–/– |
| 2019 | Efficacy of KD [@cho2019efficacy] | ResNets, WRNs | Image classification | CIFAR-10, ImageNet | Diagnoses capacity gap; remedy is early stopping, not assistants | –/–/–/– |
| 2020 | TAKD [@mirzadeh2020takd] | Plain CNNs, ResNets | Image classification | CIFAR-10/100, ImageNet | CNNs only; output KD only; no efficient attention; no medical data | P/–/–/– |
| 2020 | P-KDGAN [@zhang2020pkdgan] | Encoder–decoder GANs | Novelty detection | CIFAR-10, MNIST, FMNIST | GAN focus; no transformers or attention; no output-vs-feature study | P/F/–/– |
| 2020 | Linformer [@wang2020linformer] | Transformer (RoBERTa-style) | NLP | GLUE, SQuAD (pretraining on BookCorpus/Wiki) | NLP only; not evaluated in KD or vision | –/–/E/– |
| 2021 | Performer [@choromanski2021performer] | Transformer variants | Proteins, NLP, image generation | TrEMBL, PG-19, ImageNet64 | Not evaluated in a KD pipeline; little discriminative vision | –/–/E/– |
| 2021 | Nyströmformer [@xiong2021nystromformer] | Transformer | NLP, long sequences | GLUE, Long Range Arena | NLP only; no KD | –/–/E/– |
| 2021 | DeiT [@touvron2021deit] | DeiT-Ti/S/B, RegNet teacher | Image classification | ImageNet, CIFAR, transfer sets | Single-step KD; output only; standard attention; natural images | –/–/–/– |
| 2021 | DGKD [@son2021dgkd] | ResNets, VGG, WRNs | Image classification | CIFAR-100, ImageNet | CNNs only; output KD; no efficient attention; no medical data | P/–/–/– |
| 2021 | PS-KD [@kim2021pskd] | PyramidNet, ResNet, DenseNet, ResNeXt | Classification, detection, MT | CIFAR-100, ImageNet, PASCAL VOC | Self-distillation (no compression); no teacher–student chain | P/–/–/– |
| 2021 | Does KD work? [@stanton2021does] | ResNets | Image classification | CIFAR-100, ImageNet | Analysis of fidelity; no progressive KD or ViTs | –/–/–/– |
| 2021 | Efficient medical segmentation via KD [@qin2021efficient] | CNN segmentation nets | Medical segmentation | CT / MRI datasets | CNNs; segmentation; direct KD only | –/F/–/M |
| 2022 | Patient and consistent KD [@beyer2022patient] | BiT ResNets | Image classification | ImageNet, Flowers, Pets, others | Online KD (teacher run every step); CNNs; single step | –/–/–/– |
| 2022 | TinyViT [@wu2022tinyvit] | TinyViT (5–21M) | Pretraining distillation | ImageNet-21k/1k | Single step; output (top-$k$ logits) only; hierarchical attention | –/–/–/– |
| 2022 | Target-aware transformer [@lin2022targetaware] | ResNet/MobileNet students, DeepLabV3+ | Classification, segmentation | ImageNet, CIFAR-100, COCO-Stuff, Pascal VOC | Feature KD only; single step; no efficient attention; natural images | –/F/–/– |
| 2022 | CES-KD [@amara2022ceskd] | ResNets, multiple teachers | Image classification | CIFAR-10/100, Tiny-ImageNet, ImageNet | CNNs; per-sample teacher selection, not chained ViTs | P/–/–/– |
| 2022 | MobileViT [@mehta2022mobilevit] | Hybrid CNN–Transformer | Mobile vision | ImageNet, COCO, VOC | Architecture design; no KD study | –/–/–/– |
| 2023 | PROD [@lin2023prod] | BERT-style retrievers | Dense retrieval | MS MARCO, NQ, others | NLP retrieval only; no vision or efficient attention | P/–/–/– |
| 2023 | Efficient Transformer KD review [@brown2023efficient] | Longformer, Nyströmformer | NLP | GLUE, SQuAD, NER | Direct KD only; NLP only; no vision or medical data | –/–/E/– |
| 2023 | MedMNIST v2 [@yang2023medmnist] | ResNets, AutoML | Medical classification | 18 MedMNIST datasets | Benchmark; no distillation | –/–/–/M |
| 2025 | TopKD [@wang2025topkd] | ResNets, WRNs, VGGs, MobileNets, ShuffleNets | Model compression | CIFAR-100, ImageNet, STL-10, Tiny-ImageNet | Single-step KD; no progressive KD; no efficient attention; natural images | –/–/–/– |
| 2025 | Counterclockwise block-by-block KD [@lan2025counterclockwise] | VGG-16, ResNet-18 | Image classification | CIFAR-10, Tiny-ImageNet | CNNs; natural images only; no efficient attention; no output-vs-feature ablation | P/F/–/– |
| 2025 | Iterative structured KD [@musaeus2025iskd] | GPT-2, Phi-1 | Language models | CBT, HellaSwag | NLP only; no efficient attention; no vision | P/F/–/– |
| 2025 | HKD4VLM [@zhang2025hkd4vlm] | Qwen-2.5-VL family | Multimodal VLMs | Hallucination / factuality tasks | VLMs; no Linformer/Performer; no output-vs-feature ablation | P/F/–/– |
| 2025 | MedMNIST+ [@doerrich2025medmnistplus] | CNNs, ViTs | Medical classification | MedMNIST at $64^2$–$224^2$ | Benchmark of training schemes; no KD strategies | –/–/–/M |
| **2026** | **This thesis** | ViT-B/16 → ViT TA → ViT students (std / Linformer / Performer) | Compression, natural + medical | CIFAR-100, Tiny-ImageNet, ChestMNIST, DermaMNIST, RetinaMNIST | Low resolution, MedMNIST substitutes, limited seeds (Section 1.8) | **P/F/E/M** |

Three patterns stand out in Table 2.2. First, progressive distillation (P) has been studied almost only for CNNs, language models and multimodal models, never for ViT students. Second, efficient attention (E) has been studied in distillation only for NLP, and never with progressive pipelines or feature knowledge. Third, medical evaluations (M) are confined to benchmarks or to CNN distillation for segmentation. No prior work combines more than two of the four columns.

## 2.8 Research Gap

The review identifies the following gaps, which this thesis addresses.

1. **Progressive distillation for ViTs is untested.** Teacher-assistant and multi-step distillation improve CNN students when the capacity gap is large [@mirzadeh2020takd; @son2021dgkd], but it is not known whether they help ViT students. ViT students are data-hungry and trained from scratch, and their assistants are themselves ViTs trained from scratch. It is also unknown how the benefit scales with the compression ratio (RQ1).
2. **The value of feature knowledge in progressive pipelines is unknown.** Feature hints and attention transfer help CNN students [@romero2015fitnets; @zagoruyko2017attention], but their contribution on top of logit matching has not been measured in a progressive ViT pipeline, where the hint targets come from a distilled assistant rather than from the teacher (RQ2).
3. **Efficient-attention students have not been studied in vision distillation.** Linformer and Performer remove the quadratic bottleneck [@wang2020linformer; @choromanski2021performer], but their ability to absorb distilled knowledge has been studied only in NLP [@brown2023efficient], not for ViT students, not under progressive distillation and not against fused exact-attention baselines on realistic hardware (RQ3).
4. **Cross-domain evidence is missing.** KD studies are confined to natural images. Whether conclusions about strategy, knowledge type and attention hold for multi-label, imbalanced and ordinal medical tasks, evaluated with clinically relevant and calibration metrics, is not known (RQ4).
5. **There are no controlled comparisons and practical guidelines.** Existing works change the architecture, the recipe and the distillation method together, which makes their findings hard to attribute. A controlled factorial study, in which one student family is trained from scratch with identical recipes and only the factors of interest vary, is needed to give practitioners reliable guidance (RQ5).

A methodological gap lies alongside these: there is no **affordable protocol for consistent offline distillation of feature-level knowledge**. Online KD is consistent but runs the teacher at every step. Precomputing targets on clean images is cheap but inconsistent [@beyer2022patient]. TinyViT [@wu2022tinyvit] replays stored augmentations but stores only sparse logits. The view-bank protocol introduced in Chapter 3 fills this gap and makes a controlled study of this size feasible on limited hardware.

## 2.9 Chapter Summary

This chapter introduced knowledge distillation formally, from response-based soft-target matching to feature hints, attention transfer and relational knowledge, and reviewed the evidence that distillation is limited by the capacity gap and by inconsistent teaching. It presented the Vision Transformer, its data hunger and the main approaches to compressing it, with DeiT and TinyViT as the most relevant distillation methods. Teacher-assistant and progressive distillation were reviewed as remedies for the capacity gap, so far established only for CNNs and non-vision models. Efficient attention mechanisms were analysed, including Linformer, Performer and Nyströmformer, together with their complexity. The analysis showed that their advantage over fused exact attention depends strongly on sequence length. Finally, the chapter discussed the need for compact and reliable models in medical imaging and the MedMNIST benchmarks. The summary table and research gap show that no prior work studies progressive distillation, feature knowledge and efficient attention together for ViTs, across natural and medical images. Chapter 3 describes the method designed to fill this gap.

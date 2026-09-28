# DCB-FasterViT: Enhancing FasterViT with Dense Capacity Blocks

A course project exploring whether **stronger local feature extraction in the early stages of FasterViT** can improve image classification performance without changing its later Hierarchical Attention stages.

The proposed variant, **FasterViT-Dense**, replaces the original convolutional blocks in Stages 1–2 with custom **Dense Capacity Blocks (DCB)** while keeping the remaining FasterViT architecture unchanged.

> Course: **Deep Learning Techniques and Applications (CS431.Q22)**  
> University of Information Technology, VNU-HCM

---

## Overview

FasterViT combines convolutional stages for efficient local feature extraction with Hierarchical Attention for global representation learning.

In the original architecture, the early convolutional stages are intentionally lightweight. This project investigates a simple question:

> **Can we improve local feature representation in the early stages while preserving FasterViT's attention-based backbone?**

To test this, we designed a **Dense Capacity Block** inspired by dense feature reuse and residual learning.

---

## Proposed Dense Capacity Block

Each Dense Capacity Block uses:

- three consecutive `3×3` convolution layers;
- Batch Normalization and GELU activations;
- local feature reuse through additive dense connections;
- a global residual connection;
- Dropout (`p = 0.1`) for regularization.

Instead of concatenating features as in DenseNet, the block uses **addition** to reuse intermediate features without increasing the output channel dimension.

A simplified formulation is:

```text
o1 = GELU(BN(Conv1(x)))
o2 = GELU(BN(Conv2(o1)))
o3 = GELU(BN(Conv3(o1 + Drop(o2))))
y  = Drop(o3) + x
```

### Integration into FasterViT

The original blocks in `levels[0]` and `levels[1]` are replaced with Dense Capacity Blocks using the same channel dimensions and the same number of blocks.

The following components are left unchanged:

- downsampling layers;
- Stage 3–4 Hierarchical Attention;
- classification head.

This isolates the effect of improving early-stage local feature extraction.

```mermaid
flowchart LR
    A[Input Image] --> B[Stem]
    B --> C[Stage 1<br/>Dense Capacity Blocks]
    C --> D[Downsample]
    D --> E[Stage 2<br/>Dense Capacity Blocks]
    E --> F[Downsample]
    F --> G[Stage 3<br/>Hierarchical Attention]
    G --> H[Downsample]
    H --> I[Stage 4<br/>Hierarchical Attention]
    I --> J[Classification Head]
```

---

## Experimental Setup

The baseline FasterViT models and FasterViT-Dense variants were trained **from scratch**.

### Datasets

- **CIFAR-10**
  - 60,000 RGB images
  - 10 classes
  - training split further divided into 80% train / 20% validation
  - standard 10,000-image test set
  - images resized to `224×224`

- **TeaLeafBD**
  - 5,278 images
  - 7 classes: 6 tea-leaf disease categories + healthy leaves
  - 80% train / 10% validation / 10% test
  - images resized to `224×224`

### Training

| Setting | CIFAR-10 | TeaLeafBD |
|---|---:|---:|
| Optimizer | AdamW | AdamW |
| Learning rate | `1e-3` | `1e-4` |
| Weight decay | `1e-2` | `1e-4` |
| Scheduler | CosineAnnealingLR | CosineAnnealingLR |
| Loss | CrossEntropyLoss | CrossEntropyLoss |
| Batch size | 128 | 128 |
| Epochs | 20 | 40 |
| Mixed precision | FP16 | FP16 |
| Pretrained weights | No | No |
| Seed | 42 | 42 |

Training used RandAugment and RandomHorizontalFlip for the training set, while validation and test data were evaluated without augmentation.

---

## Results

### CIFAR-10

| Model | Params (M) | GFLOPs | Training Time | Test Accuracy | F1 |
|---|---:|---:|---:|---:|---:|
| FasterViT-0 | 30.90 | 3.46 | 18m37s | 88.31% | 0.8829 |
| **FasterViT-0 Dense** | **31.42** | **4.04** | **19m04s** | **88.73%** | **0.8870** |
| FasterViT-1 | 52.73 | 5.44 | 21m17s | 88.58% | 0.8856 |
| **FasterViT-1 Dense** | **53.48** | **6.17** | **22m14s** | **88.96%** | **0.8892** |
| FasterViT-2 | 75.17 | 8.91 | 22m48s | 89.26% | 0.8924 |
| **FasterViT-2 Dense** | **76.41** | **10.48** | **23m22s** | **89.41%** | **0.8940** |

The Dense variants improved test accuracy across all three FasterViT configurations. The gains were modest on CIFAR-10, with a small increase in model size and compute.

One notable result is that **FasterViT-0 Dense reached 88.73% accuracy with 31.42M parameters**, slightly outperforming the larger **FasterViT-1 baseline at 88.58% with 52.73M parameters**.

### TeaLeafBD

| Model | Params (M) | GFLOPs | Training Time | Test Accuracy | F1 |
|---|---:|---:|---:|---:|---:|
| FasterViT-0 | 30.90 | 3.46 | 28m48s | 86.38% | 0.8634 |
| FasterViT-1 | 52.73 | 5.44 | 29m17s | 86.60% | 0.8657 |
| **FasterViT-0 Dense** | **31.41** | **4.04** | **28m43s** | **88.04%** | **0.8798** |

On TeaLeafBD, FasterViT-0 Dense improved test accuracy from **86.38% to 88.04% (+1.66 percentage points)** and F1 from **0.8634 to 0.8798**.

The result suggests that increasing early-stage local feature capacity can be useful for datasets where fine local patterns are important, such as disease spots and texture changes on leaves.

---

## Demo Application

A tea-leaf disease classification demo was built with **Gradio** and published through **Hugging Face Spaces**.

The application takes a tea-leaf image as input and predicts one of seven categories.

> Add your Hugging Face Space URL here:
>
> `[https://huggingface.co/spaces/<your-space>](https://huggingface.co/spaces/viethung21IT/Phan-loai-benh-la-tra)`

---

## Key Takeaways

- Dense Capacity Blocks consistently improved accuracy and F1 over the tested FasterViT baselines.
- The strongest gain was observed on TeaLeafBD: **+1.66 percentage points in test accuracy**.
- The improvement came with a moderate increase in parameters and GFLOPs.
- Training time remained close to the baseline in the reported experiments.
- Results are encouraging, but the experiments were conducted on relatively small datasets and limited training schedules.

---

## Limitations

This project is an academic experiment rather than a claim of a new state-of-the-art architecture.

The current evaluation is limited by:

- relatively small datasets compared with large-scale vision benchmarks;
- 20 training epochs on CIFAR-10 and 40 epochs on TeaLeafBD;
- evaluation on a limited number of datasets and model variants;
- no large-scale ImageNet evaluation.

Future work could evaluate the block on larger datasets and higher-resolution images, and explore alternatives such as different dropout settings or depthwise convolutions.

---

## Tech Stack

- Python
- PyTorch
- FasterViT
- Mixed-precision training (`torch.cuda.amp`)
- Gradio
- Hugging Face Spaces

---

## Project Team

- Nguyen Viet Nguyen
- **Nguyen Viet Hung**
- Nguyen Thanh Nhan

**Supervisors**
- Dr. Nguyen Vinh Tiep
- M.Sc. Che Quang Huy

---

## Acknowledgment

This project was completed as part of the **Deep Learning Techniques and Applications (CS431.Q22)** course at the **University of Information Technology, VNU-HCM**.

The implementation builds on the FasterViT architecture introduced by NVIDIA:

> A. Hatamizadeh, G. Heinrich, H. Yin, A. Tao, J. M. Alvarez, J. Kautz, and P. Molchanov,  
> *FasterViT: Fast Vision Transformers with Hierarchical Attention*, ICLR 2024.

---

## License

No license is specified in the project report. Add a license here only if you have selected one for the repository.

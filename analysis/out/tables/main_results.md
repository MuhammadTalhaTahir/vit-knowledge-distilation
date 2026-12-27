# Main results (test set, mean ± std over seeds)


## CIFAR-100 (primary: top1)

Teacher ViT-B/16: top1=92.49, top5=99.33, macro_f1=92.48, balanced_acc=92.49, auroc=99.91, ece=9.08

| Model | Attn | Strategy | Knowledge | Params (M) | top1 | top5 | macro_f1 | balanced_acc | auroc | ece | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nano | Standard | direct | output | 0.82 | 54.11 ± 0.24 | 80.26 ± 0.10 | 54.05 ± 0.25 | 54.11 ± 0.24 | 95.08 ± 0.16 | 9.79 ± 0.52 | 2 |
| nano | Standard | direct | output+feature | 0.82 | 58.17 ± 0.33 | 84.23 ± 0.37 | 58.09 ± 0.34 | 58.17 ± 0.33 | 96.54 ± 0.01 | 6.47 ± 0.03 | 2 |
| nano | Standard | none | none | 0.82 | 51.83 ± 0.45 | 80.17 ± 0.01 | 51.67 ± 0.49 | 51.83 ± 0.45 | 96.81 ± 0.04 | 17.27 ± 0.89 | 2 |
| nano | Standard | progressive | output | 0.82 | 53.51 ± 0.02 | 79.46 ± 0.54 | 53.43 ± 0.05 | 53.51 ± 0.02 | 94.62 ± 0.20 | 12.04 ± 0.29 | 2 |
| nano | Standard | progressive | output+feature | 0.82 | 55.49 ± 0.30 | 81.22 ± 0.65 | 55.45 ± 0.32 | 55.49 ± 0.30 | 95.17 ± 0.18 | 11.94 ± 0.16 | 2 |
| s | Linformer | direct | output+feature | 2.72 | 60.61 ± 0.58 | 83.72 ± 0.28 | 60.59 ± 0.57 | 60.61 ± 0.58 | 95.75 ± 0.12 | 12.00 ± 0.34 | 3 |
| s | Linformer | none | none | 2.72 | 53.93 ± 1.02 | 80.14 ± 0.64 | 53.73 ± 0.96 | 53.93 ± 1.02 | 96.72 ± 0.21 | 24.88 ± 0.68 | 3 |
| s | Linformer | progressive | output+feature | 2.72 | 57.25 ± 0.47 | 79.64 ± 0.43 | 57.21 ± 0.51 | 57.25 ± 0.47 | 93.85 ± 0.24 | 17.73 ± 0.39 | 3 |
| s | Performer | direct | output+feature | 2.71 | 56.06 ± 0.73 | 80.95 ± 0.33 | 55.98 ± 0.76 | 56.06 ± 0.73 | 94.86 ± 0.07 | 12.40 ± 0.38 | 3 |
| s | Performer | none | none | 2.71 | 47.15 ± 0.17 | 75.42 ± 0.55 | 46.94 ± 0.13 | 47.15 ± 0.17 | 95.58 ± 0.08 | 26.13 ± 0.63 | 3 |
| s | Performer | progressive | output+feature | 2.71 | 52.49 ± 0.50 | 77.04 ± 0.36 | 52.41 ± 0.55 | 52.49 ± 0.50 | 92.83 ± 0.24 | 19.05 ± 0.55 | 3 |
| s | Standard | direct | output | 2.71 | 56.46 ± 0.58 | 80.08 ± 0.24 | 56.41 ± 0.62 | 56.46 ± 0.58 | 94.26 ± 0.18 | 14.90 ± 0.30 | 3 |
| s | Standard | direct | output+feature | 2.71 | 61.92 ± 0.24 | 84.42 ± 0.22 | 61.93 ± 0.28 | 61.92 ± 0.24 | 96.07 ± 0.13 | 11.08 ± 0.33 | 3 |
| s | Standard | direct | output+feature+AT | 2.71 | 64.31 ± 0.11 | 86.45 ± 0.05 | 64.29 ± 0.05 | 64.31 ± 0.11 | 96.69 ± 0.05 | 9.57 ± 0.04 | 2 |
| s | Standard | none | none | 2.71 | 54.34 ± 0.24 | 80.81 ± 0.24 | 54.16 ± 0.25 | 54.34 ± 0.24 | 96.81 ± 0.02 | 25.45 ± 0.08 | 3 |
| s | Standard | progressive | output | 2.71 | 55.77 ± 0.63 | 79.09 ± 0.48 | 55.75 ± 0.64 | 55.77 ± 0.63 | 93.72 ± 0.15 | 17.75 ± 0.48 | 3 |
| s | Standard | progressive | output+feature | 2.71 | 58.08 ± 0.69 | 80.46 ± 0.56 | 58.06 ± 0.63 | 58.08 ± 0.69 | 94.16 ± 0.09 | 17.92 ± 0.27 | 3 |
| s | Standard | progressive | output+feature+AT | 2.71 | 60.91 ± 0.16 | 82.91 ± 0.10 | 60.92 ± 0.18 | 60.91 ± 0.16 | 95.15 ± 0.13 | 15.45 ± 0.27 | 2 |
| ta | Standard | direct | output | 10.73 | 56.72 | 79.07 | 56.64 | 56.72 | 93.77 | 16.61 | 1 |
| ta | Standard | direct | output+feature | 10.73 | 62.13 | 84.23 | 62.14 | 62.13 | 95.77 | 13.34 | 1 |
| ta | Standard | none | none | 10.73 | 47.42 | 74.76 | 47.14 | 47.42 | 95.25 | 30.19 | 1 |

## TinyImageNet (primary: top1)

Teacher ViT-B/16: top1=90.42, top5=97.93, macro_f1=90.44, balanced_acc=90.42, auroc=99.82, ece=8.79

| Model | Attn | Strategy | Knowledge | Params (M) | top1 | top5 | macro_f1 | balanced_acc | auroc | ece | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s | Linformer | direct | output+feature | 2.77 | 43.78 ± 0.30 | 68.86 ± 0.21 | 43.36 ± 0.18 | 43.79 ± 0.30 | 93.76 ± 0.07 | 8.44 ± 0.47 | 2 |
| s | Linformer | none | none | 2.77 | 36.26 ± 0.92 | 61.83 ± 0.78 | 35.89 ± 0.98 | 36.26 ± 0.92 | 94.46 ± 0.22 | 20.99 ± 0.03 | 2 |
| s | Linformer | progressive | output+feature | 2.77 | 43.60 ± 0.23 | 67.64 ± 0.10 | 43.49 ± 0.28 | 43.61 ± 0.23 | 92.59 ± 0.23 | 13.84 ± 0.05 | 2 |
| s | Performer | direct | output+feature | 2.76 | 40.47 ± 0.34 | 66.59 ± 0.05 | 39.61 ± 0.49 | 40.47 ± 0.34 | 93.82 ± 0.04 | 4.84 ± 0.07 | 2 |
| s | Performer | none | none | 2.76 | 32.72 ± 0.23 | 59.23 ± 0.77 | 31.90 ± 0.21 | 32.72 ± 0.23 | 94.05 ± 0.05 | 11.64 ± 0.07 | 2 |
| s | Performer | progressive | output+feature | 2.76 | 39.68 ± 0.48 | 64.59 ± 0.60 | 39.31 ± 0.57 | 39.68 ± 0.48 | 92.02 ± 0.02 | 12.68 ± 0.41 | 2 |
| s | Standard | direct | output | 2.76 | 40.84 ± 0.18 | 64.84 ± 0.35 | 40.54 ± 0.20 | 40.84 ± 0.18 | 92.27 ± 0.03 | 10.29 ± 0.49 | 2 |
| s | Standard | direct | output+feature | 2.76 | 45.12 ± 0.28 | 69.91 ± 0.21 | 44.73 ± 0.39 | 45.12 ± 0.28 | 94.18 ± 0.12 | 7.53 ± 0.91 | 2 |
| s | Standard | none | none | 2.76 | 37.55 ± 0.34 | 63.43 ± 0.61 | 37.10 ± 0.33 | 37.55 ± 0.34 | 94.83 ± 0.24 | 19.38 ± 0.07 | 2 |
| s | Standard | progressive | output | 2.76 | 41.61 ± 0.08 | 65.11 ± 0.13 | 41.38 ± 0.14 | 41.61 ± 0.08 | 92.03 ± 0.12 | 13.50 ± 0.35 | 2 |
| s | Standard | progressive | output+feature | 2.76 | 44.98 ± 0.35 | 68.79 ± 0.10 | 44.89 ± 0.34 | 44.98 ± 0.35 | 92.81 ± 0.06 | 14.49 ± 0.47 | 2 |
| ta | Standard | direct | output | 10.82 | 41.19 | 63.45 | 41.23 | 41.19 | 90.56 | 16.81 | 1 |
| ta | Standard | direct | output+feature | 10.82 | 47.64 | 69.86 | 47.66 | 47.64 | 93.32 | 13.12 | 1 |

## ChestMNIST (primary: auroc)

Teacher ViT-B/16: macro_f1=5.52, auroc=79.79, map=19.25

| Model | Attn | Strategy | Knowledge | Params (M) | macro_f1 | auroc | map | n |
|---|---|---|---|---|---|---|---|---|
| s | Linformer | direct | output+feature | 2.71 | 3.19 ± 0.04 | 77.49 ± 0.07 | 16.26 ± 0.06 | 2 |
| s | Linformer | none | none | 2.71 | 0.21 ± 0.06 | 71.77 ± 0.26 | 11.50 ± 0.12 | 2 |
| s | Linformer | progressive | output+feature | 2.71 | 3.81 ± 0.04 | 78.26 ± 0.06 | 17.01 ± 0.04 | 2 |
| s | Performer | direct | output+feature | 2.70 | 2.92 ± 0.12 | 77.06 ± 0.25 | 15.67 ± 0.28 | 2 |
| s | Performer | none | none | 2.70 | 0.00 ± 0.00 | 69.37 ± 0.34 | 10.33 ± 0.27 | 2 |
| s | Performer | progressive | output+feature | 2.70 | 3.68 ± 0.07 | 78.11 ± 0.06 | 16.88 ± 0.01 | 2 |
| s | Standard | direct | output | 2.70 | 3.20 ± 0.04 | 77.79 ± 0.06 | 16.31 ± 0.06 | 2 |
| s | Standard | direct | output+feature | 2.70 | 3.45 ± 0.11 | 78.00 ± 0.18 | 16.73 ± 0.18 | 2 |
| s | Standard | none | none | 2.70 | 0.60 ± 0.05 | 71.26 ± 0.73 | 11.66 ± 0.43 | 2 |
| s | Standard | progressive | output | 2.70 | 3.37 ± 0.02 | 77.87 ± 0.05 | 16.47 ± 0.02 | 2 |
| s | Standard | progressive | output+feature | 2.70 | 3.87 ± 0.04 | 78.40 ± 0.06 | 17.27 ± 0.06 | 2 |
| ta | Standard | direct | output | 10.70 | 3.71 | 78.34 | 16.95 | 1 |
| ta | Standard | direct | output+feature | 10.70 | 3.96 | 78.66 | 17.52 | 1 |

## DermaMNIST (primary: top1)

Teacher ViT-B/16: top1=90.47, top5=99.40, macro_f1=84.23, balanced_acc=82.57, auroc=98.39, ece=6.37

| Model | Attn | Strategy | Knowledge | Params (M) | top1 | top5 | macro_f1 | balanced_acc | auroc | ece | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s | Linformer | direct | output+feature | 2.95 | 75.30 ± 0.76 | 98.60 ± 0.26 | 50.13 ± 0.15 | 49.30 ± 0.36 | 91.64 ± 0.35 | 7.60 ± 0.32 | 3 |
| s | Linformer | none | none | 2.95 | 75.16 ± 0.48 | 99.37 ± 0.08 | 51.00 ± 2.18 | 49.47 ± 1.62 | 92.51 ± 0.04 | 2.63 ± 0.03 | 3 |
| s | Linformer | progressive | output+feature | 2.95 | 78.27 ± 0.73 | 98.79 ± 0.33 | 55.94 ± 1.69 | 54.45 ± 1.10 | 92.51 ± 0.48 | 6.33 ± 0.82 | 3 |
| s | Performer | direct | output+feature | 2.76 | 77.01 ± 0.52 | 99.04 ± 0.10 | 51.69 ± 0.83 | 51.64 ± 1.22 | 92.94 ± 0.30 | 6.15 ± 0.59 | 3 |
| s | Performer | none | none | 2.76 | 75.81 ± 0.30 | 99.27 ± 0.20 | 49.21 ± 0.39 | 48.82 ± 1.22 | 93.00 ± 0.10 | 2.47 ± 0.74 | 3 |
| s | Performer | progressive | output+feature | 2.76 | 77.66 ± 0.45 | 98.84 ± 0.08 | 55.41 ± 0.97 | 54.07 ± 0.84 | 93.46 ± 0.22 | 7.19 ± 0.24 | 3 |
| s | Standard | direct | output | 2.76 | 79.48 ± 0.60 | 98.49 ± 0.47 | 60.47 ± 1.87 | 59.79 ± 2.05 | 93.20 ± 0.90 | 6.13 ± 0.95 | 3 |
| s | Standard | direct | output+feature | 2.76 | 80.22 ± 0.69 | 98.70 ± 0.13 | 61.81 ± 0.51 | 60.53 ± 0.86 | 93.11 ± 0.54 | 6.38 ± 0.46 | 3 |
| s | Standard | none | none | 2.76 | 79.14 ± 0.39 | 99.33 ± 0.13 | 59.30 ± 0.93 | 57.98 ± 0.90 | 94.57 ± 0.19 | 5.58 ± 0.50 | 3 |
| s | Standard | progressive | output | 2.76 | 79.02 ± 0.35 | 99.15 ± 0.22 | 59.97 ± 0.79 | 58.55 ± 0.81 | 93.43 ± 0.11 | 6.26 ± 0.37 | 3 |
| s | Standard | progressive | output+feature | 2.76 | 79.88 ± 0.06 | 98.97 ± 0.08 | 60.98 ± 0.53 | 60.49 ± 0.73 | 93.86 ± 0.08 | 6.66 ± 0.35 | 3 |
| ta | Standard | direct | output | 10.82 | 77.86 | 98.30 | 57.80 | 56.95 | 92.50 | 6.88 | 1 |
| ta | Standard | direct | output+feature | 10.82 | 78.40 | 98.60 | 56.69 | 55.65 | 93.34 | 6.64 | 1 |

## RetinaMNIST (primary: top1)

Teacher ViT-B/16: top1=62.25, macro_f1=53.46, balanced_acc=51.21, auroc=83.68, qwk=0.72, ece=12.49

| Model | Attn | Strategy | Knowledge | Params (M) | top1 | macro_f1 | balanced_acc | auroc | qwk | ece | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s | Linformer | direct | output+feature | 2.73 | 52.75 ± 1.32 | 37.52 ± 3.43 | 37.65 ± 2.71 | 74.04 ± 1.39 | 0.546 ± 0.032 | 9.08 ± 0.87 | 3 |
| s | Linformer | none | none | 2.73 | 50.50 ± 0.66 | 35.32 ± 2.09 | 35.75 ± 1.80 | 72.71 ± 0.54 | 0.522 ± 0.015 | 10.49 ± 0.36 | 3 |
| s | Linformer | progressive | output+feature | 2.73 | 53.50 ± 0.87 | 38.52 ± 2.39 | 38.30 ± 1.45 | 74.54 ± 1.15 | 0.582 ± 0.024 | 9.31 ± 1.56 | 3 |
| s | Performer | direct | output+feature | 2.72 | 51.75 ± 1.09 | 34.68 ± 1.26 | 35.79 ± 1.47 | 73.15 ± 0.33 | 0.527 ± 0.011 | 9.61 ± 0.32 | 3 |
| s | Performer | none | none | 2.72 | 48.58 ± 1.01 | 32.68 ± 1.51 | 32.81 ± 1.35 | 72.59 ± 0.55 | 0.512 ± 0.029 | 11.61 ± 1.83 | 3 |
| s | Performer | progressive | output+feature | 2.72 | 52.17 ± 0.63 | 38.52 ± 2.03 | 38.01 ± 1.13 | 73.77 ± 0.16 | 0.547 ± 0.007 | 11.30 ± 0.98 | 3 |
| s | Standard | direct | output | 2.72 | 49.58 ± 3.69 | 33.09 ± 4.97 | 33.16 ± 4.21 | 70.12 ± 1.20 | 0.476 ± 0.052 | 19.80 ± 4.74 | 3 |
| s | Standard | direct | output+feature | 2.72 | 49.08 ± 1.88 | 33.35 ± 2.11 | 33.48 ± 2.04 | 71.76 ± 0.49 | 0.470 ± 0.085 | 17.33 ± 2.54 | 3 |
| s | Standard | none | none | 2.72 | 49.00 ± 2.14 | 34.55 ± 2.25 | 34.57 ± 2.21 | 71.56 ± 0.34 | 0.465 ± 0.029 | 21.95 ± 1.08 | 3 |
| s | Standard | progressive | output | 2.72 | 49.67 ± 1.61 | 34.65 ± 1.98 | 34.51 ± 1.70 | 71.98 ± 0.80 | 0.465 ± 0.047 | 15.05 ± 1.35 | 3 |
| s | Standard | progressive | output+feature | 2.72 | 52.00 ± 0.90 | 37.40 ± 0.97 | 37.01 ± 0.82 | 73.07 ± 0.40 | 0.550 ± 0.009 | 14.90 ± 1.38 | 3 |
| ta | Standard | direct | output | 10.75 | 47.50 | 31.26 | 31.26 | 71.62 | 0.375 | 20.28 | 1 |
| ta | Standard | direct | output+feature | 10.75 | 50.75 | 36.17 | 35.75 | 71.80 | 0.495 | 14.13 | 1 |
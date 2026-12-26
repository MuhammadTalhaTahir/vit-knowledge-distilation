# Main results (test set, mean ± std over seeds)


## CIFAR-100 (primary: top1)

Teacher ViT-B/16: top1=92.49, top5=99.33, macro_f1=92.48, balanced_acc=92.49, auroc=99.91, ece=9.08

| Model | Attn | Strategy | Knowledge | Params (M) | top1 | top5 | macro_f1 | balanced_acc | auroc | ece | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s | Linformer | direct | output+feature | 2.72 | 60.84 | 83.93 | 60.80 | 60.84 | 95.76 | 11.79 | 1 |
| s | Linformer | none | none | 2.72 | 53.41 | 79.73 | 53.29 | 53.41 | 96.60 | 25.50 | 1 |
| s | Linformer | progressive | output+feature | 2.72 | 57.66 | 80.13 | 57.63 | 57.66 | 94.11 | 17.59 | 1 |
| s | Performer | direct | output+feature | 2.71 | 55.61 | 80.69 | 55.47 | 55.61 | 94.82 | 12.68 | 1 |
| s | Performer | none | none | 2.71 | 47.00 | 75.14 | 46.87 | 47.00 | 95.50 | 26.57 | 1 |
| s | Performer | progressive | output+feature | 2.71 | 52.46 | 76.85 | 52.39 | 52.46 | 92.75 | 19.45 | 1 |
| s | Standard | direct | output | 2.71 | 56.49 | 80.07 | 56.46 | 56.49 | 94.18 | 14.85 | 1 |
| s | Standard | direct | output+feature | 2.71 | 61.65 | 84.17 | 61.61 | 61.65 | 95.97 | 11.45 | 1 |
| s | Standard | none | none | 2.71 | 54.61 | 80.63 | 54.45 | 54.61 | 96.82 | 25.54 | 1 |
| s | Standard | progressive | output | 2.71 | 55.97 | 79.39 | 55.91 | 55.97 | 93.73 | 17.67 | 1 |
| s | Standard | progressive | output+feature | 2.71 | 58.77 | 81.02 | 58.70 | 58.77 | 94.26 | 17.68 | 1 |
| ta | Standard | direct | output | 10.73 | 56.72 | 79.07 | 56.64 | 56.72 | 93.77 | 16.61 | 1 |
| ta | Standard | direct | output+feature | 10.73 | 62.13 | 84.23 | 62.14 | 62.13 | 95.77 | 13.34 | 1 |

## RetinaMNIST (primary: top1)

| Model | Attn | Strategy | Knowledge | Params (M) | top1 | macro_f1 | balanced_acc | auroc | qwk | ece | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s | Linformer | none | none | 2.73 | 52.00 | 37.14 | 37.35 | 74.63 | 0.581 | 10.98 | 1 |
| s | Standard | direct | output | 2.72 | 50.25 | 34.75 | 35.08 | 72.26 | 0.462 | 20.07 | 1 |
| s | Standard | direct | output+feature | 2.72 | 49.25 | 33.96 | 33.74 | 71.49 | 0.437 | 15.11 | 1 |
| s | Standard | none | none | 2.72 | 48.75 | 34.65 | 35.41 | 72.63 | 0.513 | 22.52 | 1 |
| ta | Standard | direct | output+feature | 10.75 | 51.75 | 38.35 | 37.62 | 73.49 | 0.510 | 16.01 | 1 |
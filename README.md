# Efficient Compression of Vision Transformers via Progressive Knowledge Distillation

MSCS thesis (UET Lahore, 2024-MSCS-227): Muhammad Talha Tahir · Supervisor: Dr. Syed Khaldoon Khurshid

The thesis compares **direct vs. progressive (teacher-assistant) knowledge distillation**, **output-only vs. output + feature distillation**, and **standard vs. efficient (Linformer / Performer) attention** in ViT students. It runs on natural (CIFAR-100, TinyImageNet) and medical (ChestMNIST, DermaMNIST, RetinaMNIST) images.

* Plan and design decisions: [`docs/PLAN.md`](docs/PLAN.md)
* Code: [`vitkd/`](vitkd): data/view bank, models, losses, metrics, training, grid
* Colab runner: [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb)
* Results: [`results/`](results) (JSON per run), analysis in `analysis/`
* Paper (Springer LNCS): `paper/` · Thesis: `thesis/` · Slides: `slides/`

## Quick start
```bash
uv venv -p 3.12 .venv && uv pip install torch torchvision timm medmnist scikit-learn scipy pandas matplotlib
python -m vitkd.data --datasets retinamnist          # build dataset + view bank
python -m vitkd.grid --dataset retinamnist --stage all  # teacher → caches → TAs → students → ablations
```

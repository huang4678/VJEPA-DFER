# Parameter-Efficient Downstream Adaptation of Frozen Video Representations for Dynamic Facial Expression Recognition

Training and validation code for CREMA-D, RAVDESS, and FERV39k. A frozen V-JEPA
ViT-H encoder is adapted through a shared low-dimensional projection, temporal
segment attention (TSA), and a query-based expression readout.

## Method

```text
Frozen V-JEPA ViT-H
  -> ordered segment features [B, 1568, 1280]
  -> shared Linear(1280, 512) -> GELU -> LayerNorm(512)
  -> temporal segment context and gated residual enhancement
  -> query pooling and expression classification
```

## Installation

Use Python 3.10 or newer with a CUDA-compatible PyTorch/torchvision installation.

```bash
python -m pip install -r requirements.txt
```

## Data and Pretrained Weights

- [CREMA-D dataset](https://github.com/CheyneyComputerScience/CREMA-D).
- [RAVDESS dataset](https://zenodo.org/records/1188976).
- [FERV39k dataset and access instructions](https://github.com/wangyanckxx/FERV39k).
- [V-JEPA ViT-H pretrained weights](https://dl.fbaipublicfiles.com/jepa/vith16-384/vith16-384.pth.tar),
  listed in the [official V-JEPA model zoo](https://github.com/facebookresearch/jepa#model-zoo).

## Training

Run the commands from the repository root. Add `--resume` to continue from the
last completed epoch. Each run writes its configuration, log, and metrics
to a separate directory under `outputs/`.

### CREMA-D and RAVDESS

CREMA-D, fold 0:

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python -u train.py \
  --fname configs/crema_d/fold_0.yaml --devices cuda:0
```

RAVDESS, fold 0:

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python -u train.py \
  --fname configs/ravdess/fold_0.yaml --devices cuda:0
```

Use `fold_1.yaml` through `fold_4.yaml` for the remaining folds.

### FERV39k

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python -u train.py \
  --fname configs/ferv39k.yaml --devices cuda:0
```

## License

See [LICENSE](LICENSE) for the project license. The timm-derived portions of
`src/datasets/utils/video/randaugment.py` and
`src/datasets/utils/video/randerase.py` retain their Apache License 2.0 terms.
The complete license is bundled in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt),
with applicable source and copyright attributions in [NOTICE](NOTICE).
These third-party terms are not replaced by the project license. Existing
copyright notices remain applicable. Dataset and pretrained weight terms apply
separately.

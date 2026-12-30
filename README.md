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

### CREMA-D and RAVDESS

Prepare the five-fold split files under:

```text
data/splits/crema_d/split_0.csv ... split_4.csv
data/splits/ravdess/fold_0/train.csv ... fold_4/train.csv
data/splits/ravdess/fold_0/val.csv   ... fold_4/val.csv
```

Split files are headerless and space-separated, with one video path and integer
label per row:

```text
data/videos/crema_d/example.mp4 0
```

Configuration paths and relative video paths are resolved from the repository
root. Absolute paths are also accepted. Video paths must not contain spaces.

| Dataset | Label Order |
| --- | --- |
| CREMA-D | 0=ANG, 1=DIS, 2=FEA, 3=HAP, 4=NEU, 5=SAD |
| RAVDESS | 0=NEU, 1=CALM, 2=HAP, 3=SAD, 4=ANG, 5=FEA, 6=DIS, 7=SUR |

### FERV39k

Keep the face crops in their original ZIP archive. Use either the extracted
split directory below or `data/FERV39k/4_setups.zip`.

```text
data/FERV39k/2_ClipsforFaceCrop.zip
data/FERV39k/4_setups/All_scenes/train_All.csv
data/FERV39k/4_setups/All_scenes/test_All.csv
```

Each split row contains a relative clip directory and an emotion name, for
example `Crime/Angry/0063 Angry`. The class order is Angry, Disgust, Fear,
Happy, Neutral, Sad, Surprise. The loader reads frames in numeric order.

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

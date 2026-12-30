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

Each segment contains 16 frames at 224 x 224 pixels. The encoder remains frozen;
only the downstream adapter is optimized. Training minimizes the mean of the
per-segment cross-entropy losses. Video predictions average class probabilities over segments and
spatial views. Results are reported as weighted average recall (WAR) and
unweighted average recall (UAR).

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

Place the pretrained checkpoint at `model_weights/vith16-384.pth.tar`. The
configurations retain this checkpoint and use 224 x 224 inputs. Datasets, split
manifests, and pretrained weights are not distributed with this code.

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

Use `fold_1.yaml` through `fold_4.yaml` for the remaining folds. Both datasets
use eight segments with a frame step of four, 20 epochs, batch size 4, AdamW,
learning rate 0.001, and weight decay 0.01.
The `use_bfloat16` option retains FP16 automatic mixed precision. Training uses
one spatial view; validation uses three views with the same temporal sampler.
The first ten epochs monitor 60 randomly selected validation videos per epoch;
the remaining epochs evaluate the complete validation fold and select the best
model by WAR. Checkpoints retain the best and latest model only.

### FERV39k

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python -u train.py \
  --fname configs/ferv39k.yaml --devices cuda:0
```

Training uses all 31,088 official training videos for 12 epochs on one GPU
with BF16, batch size 8, and AdamW. Training and validation use one spatial
view and four evenly spaced 16-frame clips with a frame step of one. Short
clips repeat the final frame. A single random horizontal flip is applied
consistently across each training video with probability 0.5.

Epochs 1-5 monitor the same 80 videos from the official test split. Epochs
6-12 evaluate all 7,847 test videos once per epoch. The test split is used
for checkpoint selection: highest WAR, then highest UAR on ties.

The two checkpoints are stored in `model_weights/downstream_adaptation/ferv39k/`:

- `ferv39k_best.tar`: the selected model.
- `ferv39k_last.tar`: the most recently completed epoch and optimizer state
  for resuming training. After training, this is the epoch 12 model.

## License

See [LICENSE](LICENSE) for the project license. The timm-derived portions of
`src/datasets/utils/video/randaugment.py` and
`src/datasets/utils/video/randerase.py` retain their Apache License 2.0 terms.
The complete license is bundled in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt),
with applicable source and copyright attributions in [NOTICE](NOTICE).
These third-party terms are not replaced by the project license. Existing
copyright notices remain applicable. Dataset and pretrained weight terms apply
separately.

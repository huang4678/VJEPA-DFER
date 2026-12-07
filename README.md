# Parameter-Efficient Downstream Adaptation of Frozen Video Representations for Dynamic Facial Expression Recognition

Training code accompanying the paper on CREMA-D and RAVDESS. A frozen V-JEPA
ViT-H encoder is adapted through a shared low-dimensional projection, temporal
segment attention (TSA), and a query-based expression readout.

## Method

```text
Frozen V-JEPA ViT-H
  -> ordered segment features [B, 1568, 1280]
  -> shared Linear(1280, D) -> GELU -> LayerNorm(D)
  -> temporal segment context and gated residual enhancement
  -> query pooling and expression classification
```

The default model uses eight temporal segments and a downstream dimension of
512. Each segment contains 16 frames sampled with a frame step of 4. Inputs are
224 x 224 pixels. The encoder remains frozen; only the downstream adapter is
optimized. Video predictions average class probabilities over segments and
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
- [V-JEPA ViT-H pretrained weights](https://dl.fbaipublicfiles.com/jepa/vith16-384/vith16-384.pth.tar),
  listed in the [official V-JEPA model zoo](https://github.com/facebookresearch/jepa#model-zoo).

Place the pretrained checkpoint at `model_weights/vith16-384.pth.tar`. The
configurations retain this checkpoint and use 224 x 224 inputs. Datasets, split
manifests, and pretrained weights are not distributed with this code.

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

## Training

Run from the repository root. CREMA-D, fold 0:

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python -u train.py \
  --fname configs/crema_d/fold_0.yaml --devices cuda:0
```

RAVDESS, fold 0:

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python -u train.py \
  --fname configs/ravdess/fold_0.yaml --devices cuda:0
```

Use `fold_1.yaml` through `fold_4.yaml` for the remaining folds. Default training
uses 20 epochs, batch size 4, AdamW, learning rate 0.001, and weight decay 0.01.
The `use_bfloat16` option retains FP16 automatic mixed precision. Training uses
one spatial view; validation uses three views with the same temporal sampler.
The first ten epochs monitor 60 randomly selected validation videos per epoch;
the remaining epochs evaluate the complete validation fold and select the best
model by WAR. Checkpoints retain the best and latest model only. Add `--resume`
to resume from the latest checkpoint.

## License

See [LICENSE](LICENSE) for the project license. The timm-derived portions of
`src/datasets/utils/video/randaugment.py` and
`src/datasets/utils/video/randerase.py` retain their Apache License 2.0 terms.
The complete license is bundled in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt),
with applicable source and copyright attributions in [NOTICE](NOTICE).
These third-party terms are not replaced by the project license. Existing
copyright notices remain applicable. Dataset and pretrained weight terms apply
separately.

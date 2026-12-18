# YOLO-GQ

[中文说明](README.zh-CN.md) · [Architecture](yolo_gq/configs/yolo-gq.yaml) · [Dataset template](configs/grapes.yaml)

The core task is **multi-attribute grape bunch detection**: YOLO-GQ localizes grape bunches and predicts visible damage, bunch compactness, and color-based visual maturity. The maturity label describes visible berry coloration, not harvest maturity. This repository contains the Fourier-based YOLO-GQ model architecture, with **3,444,266 parameters**, 20 top-level layers and three detection scales. The command-line tools use `imgsz=640` and provide a standalone workflow; they do not reproduce the paper’s full five-fold protocol by default. No dataset or pretrained weights are included. Bring your own annotated data or a trusted matching checkpoint.

## Install and check

Use a fresh Python 3.11 environment. Run these commands in the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tests/smoke.py
```

The last command trains for one epoch on temporary synthetic images, reloads the selected checkpoint, validates and predicts on CPU. It checks the pipeline without measuring accuracy. Ultralytics may download a font on first use.

For CUDA training, install compatible GPU builds of PyTorch 2.7.1 and torchvision 0.22.1 before installing the requirements. The integration targets Ultralytics 8.4.56. Optional `python -m pip install .` makes `yolo_gq` importable outside the checkout.

## Annotate a bunch

Copy [grapes.yaml](configs/grapes.yaml) into your dataset root. The paths in the template resolve relative to that copy. Pair images and labels by filename, such as `images/train/001.jpg` and `labels/train/001.txt`. Use separate train, validation and held-out test images.

```text
data/
  grapes.yaml
  images/{train,val,test}/
  labels/{train,val,test}/
```

| Attribute | Class IDs in output order |
| --- | --- |
| Damage | `0 Damaged`, `1 Intact` |
| Firmness | `2 Tight`, `3 Loose` |
| Maturity | `4 Immature`, `5 Mature`, `6 MediumMaturity` |

Each bunch has **three five-column rows with identical coordinates**. Each row contains `class_id center_x center_y width height`, with coordinates normalized to the image dimensions. An intact, tight, mature bunch would have these rows.

```text
1 0.5000 0.5000 0.4200 0.5700
2 0.5000 0.5000 0.4200 0.5700
5 0.5000 0.5000 0.4200 0.5700
```

Repeat this pattern for each additional bunch. Keep the class IDs and spelling in the template. The training and validation scripts check the class mapping.

## Train and evaluate

```bash
python train.py --data data/grapes.yaml --device 0
python val.py --data data/grapes.yaml --weights runs/train/weights/best.pt --split val --device 0
python val.py --data data/grapes.yaml --weights runs/train/weights/best.pt --split test --device 0
```

The default training configuration starts from scratch with 300 epochs, batch 64, AdamW, an initial learning rate of 0.001, cosine decay, seed 0, AMP and image caching. It selects `best.pt` on the validation split. Evaluate the test split after model selection. Repeated runs get numbered output directories. Use the checkpoint path printed at the end of training.

For smaller machines, try `--batch 4 --no-cache`. For a CPU check, pass `--device cpu --batch 2 --epochs 1 --no-amp --no-cache --no-plots` to `train.py`.

[Validation](val.py) uses the Ultralytics `DetectionValidator` with its standard multi-label NMS and writes `attributes.json` in the evaluation directory. It reports official class-averaged mAP and individual AP50 and AP50–95 scores. The additional `attribute_macro` metric averages the classes within each group, then gives each group one third of the weight. Missing classes yield `null` for the affected group and macro average. These metrics assess attribute detections separately.

## Predict

```bash
python predict.py --weights runs/train/weights/best.pt --source data/images/test --device 0 --conf 0.25
```

Annotated images and label files go under `runs/predict/`. The predictor preserves multiple scores above the threshold using class-aware NMS. Each text row contains `class_id center_x center_y width height confidence`. Overlapping rows can describe the same bunch. Thresholding can retain more or fewer than three labels per bunch.

## Implementation

| Source | Role |
| --- | --- |
| [spectral.py](yolo_gq/spectral.py) and [blocks.py](yolo_gq/blocks.py) | Eight SQSFEB blocks combine local statistics and Fourier features with quality gating and cross-branch interaction. |
| [lcga.py](yolo_gq/lcga.py) | Local curvature-guided attention in the backbone. |
| [hffe.py](yolo_gq/hffe.py) | Four feature fusion blocks connect the pyramid levels. |
| [head.py](yolo_gq/head.py) | Shared box regression with 16 DFL bins and independent 2, 2 and 3 channel attribute branches. |
| [model.py](yolo_gq/model.py) | Builds the resolved graph and connects it to the standard detection loss, trainer and validator without modifying the installed package. |

Use `from yolo_gq import YOLOGQ` and `YOLOGQ()` for a fresh model or `YOLOGQ("runs/train/weights/best.pt")` for a trusted checkpoint. The supplied YAML uses resolved channel widths and repeats. Load it through `YOLOGQ` so the custom layers are available. Historical branch names remain in the state dictionary for compatibility. The dataset class IDs above define their meaning.

See [source and licensing notes](NOTICE.md) and the [GNU AGPL v3 license](LICENSE).

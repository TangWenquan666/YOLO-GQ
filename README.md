# YOLO-GQ

[中文说明](README.zh-CN.md) · [Architecture](yolo_gq/configs/yolo-gq.yaml) · [Dataset template](configs/grapes.yaml)

YOLO-GQ localizes grape bunches and predicts **visible damage, compactness and visual maturity based on berry skin coloration**. Visual maturity describes color only. The released Fourier model has 20 top-level layers and 3,444,266 total parameters, including 16 fixed DFL parameters. The complexity command below uses the unfused model at 640×640 and Ultralytics THOP 2.0.19, counting two operations per MAC. Unsupported operators may be omitted.

## Repository guide

| Path | Purpose |
| --- | --- |
| [configs/grapes.yaml](configs/grapes.yaml) | Dataset paths and seven-class definition template |
| [configs/train_paper.yaml](configs/train_paper.yaml) | Section 3.6 training specification for train.py |
| [scripts/eval_paper_metrics.py](scripts/eval_paper_metrics.py) | Reference metric and paired-statistics implementation |
| [yolo_gq/configs/yolo-gq.yaml](yolo_gq/configs/yolo-gq.yaml) | Resolved 3.44 M architecture |

## Data availability

The repository provides the model implementation, class definitions, training configuration, and a reference evaluation workflow. The image filename manifests for the training, validation, and test sets described in Table 1 are available in [splits/](splits/). Raw vineyard imagery and complete annotations are laboratory research assets and are not publicly hosted. For controlled, non-commercial academic access, contact the corresponding author. Institutional approval and a data-use agreement are required. No checkpoints or training results are distributed.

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
| Compactness | `2 Tight`, `3 Loose` |
| Maturity | `4 Immature`, `5 Mature`, `6 MediumMaturity` |

Each bunch has **three five-column rows with identical coordinates**. Each row contains `class_id center_x center_y width height`, with coordinates normalized to the image dimensions. An intact, tight, mature bunch would have these rows.

```text
1 0.5000 0.5000 0.4200 0.5700
2 0.5000 0.5000 0.4200 0.5700
5 0.5000 0.5000 0.4200 0.5700
```

Repeat this pattern for each additional bunch. Keep the class IDs and spelling in the template. The training and validation scripts check the class mapping.

## Reference workflow based on Section 3.6

Use authorised data arranged into train, validation and test directories. This is a reference implementation of the described settings, not the verified historical pipeline that generated the manuscript tables. Use a trusted local COCO YOLO26n checkpoint with matching backbone tensor names and shapes. The neck, head and unmatched layers retain their fresh initialization. Training uses SGD and linear decay. Validation mAP_attr@0.5 selects the best checkpoint and controls early stopping. The paper trainer explicitly applies torchvision RandomErasing independently to each training image after normalization with probability 0.4. This is a new implementation choice because the upstream detection pipeline ignores this option.

Use seed 0 for screening (Tables 2, 3, 5 and 6). For the Table 4 ablation, follow-up checks and Tables 7 to 9, use seeds 0 through 4 separately on the same split with different run names. Evaluate test data only after locking the model on validation. Only the full model is implemented here.

```bash
python train.py --config configs/train_paper.yaml --data data/grapes.yaml --coco weights/yolo26n.pt --device 0 --seed 0 --name paper0
python scripts/eval_paper_metrics.py eval --weights runs/paper0/weights/best.pt --data data/grapes.yaml --split val --device 0
python scripts/eval_paper_metrics.py eval --weights runs/paper0/weights/best.pt --data data/grapes.yaml --split test --device 0 --output runs/paper0/test.json
python scripts/eval_paper_metrics.py stats local.csv --reference Base --candidate YOLO-GQ --split test --metric mAP_attr@0.5
python -c "from yolo_gq import YOLOGQ; from ultralytics.utils.torch_utils import get_flops; m=YOLOGQ().model.eval(); print(sum(p.numel() for p in m.parameters()), get_flops(m,640))"
```

The evaluator takes the seven decoded sigmoid scores directly. The following candidate limits are explicit implementation choices. Per image, retain up to 300 anchors by maximum score, then up to 300 anchor/class pairs by score, both with a floor of 0.001 and no NMS. For Box AP, rank each candidate anchor once by its maximum and collapse duplicate ground-truth coordinates. At each IoU from 0.50 to 0.95 in steps of 0.05, a candidate takes the highest-IoU available target in its class in descending confidence order. AP uses the Ultralytics interpolated precision envelope across scores. Only P, R and F1 use the paper operating point (IoU 0.50, confidence ≥ 0.35). JSON includes AP50, AP75, AP50_95, class and box P/R/F1, the seven-class mean and the mean of the three within-attribute means. Metrics are fractions. The optional `marginalize12` helper sums combination scores by state using `6*d + 3*c + m` with zero-based within-group indices.

Supply your own CSV with columns `model,seed,split,mAP_attr@0.5` or select a different numeric column using `--metric`. Use one row per model, seed and split and values in [0,1]. The `paired_csv` function returns means, sample SD and two-sided Student t intervals (95%) in percent, paired gains and their intervals in percentage points, and an unadjusted two-sided paired t-test with four degrees of freedom. Constant differences give a null p-value.

## General examples without --config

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

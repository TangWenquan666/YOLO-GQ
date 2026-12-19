# MultiLabel-GrapeCluster Split Manifests

These manifests provide the fixed image-level train/validation/test split (4,319 images in total) corresponding to Table 1 of the manuscript.

| File | Images | Role |
| --- | ---: | --- |
| `train.txt` | 2,973 | Model training |
| `val.txt` | 449 | Component screening and model selection |
| `test.txt` | 897 | Held-out final evaluation |

## Format

- Each file is UTF-8 encoded with one image basename per line (including file extension), without directory paths, headers, bounding-box coordinates, or attribute labels.
- Every filename is unique across all three lists (no filename overlap across splits).
- Line order does not prescribe training sampling order.

## Data Availability

This directory contains filename manifests only and does not include raw vineyard images or ground-truth annotations. Because the raw imagery and full annotations of MultiLabel-GrapeCluster are institutional research assets governed by laboratory ownership policies, they are not hosted publicly. Requests for controlled, non-commercial academic access may be directed to the corresponding author subject to institutional approval and a data-use agreement.

Once approved images are arranged by split, use [configs/grapes.yaml](https://github.com/TangWenquan666/YOLO-GQ/blob/paper-3.44M/configs/grapes.yaml) as the dataset configuration template.
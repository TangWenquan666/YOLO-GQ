"""Dataset order, label checks and aggregation of official per-class AP."""

from pathlib import Path
from statistics import mean

import yaml

NAMES = ("Damaged", "Intact", "Tight", "Loose", "Immature", "Mature", "MediumMaturity")
GROUPS = {"damage": [0, 1], "firmness": [2, 3], "maturity": [4, 5, 6]}


def check_names(names):
    if isinstance(names, dict):
        names = {int(key): value for key, value in names.items()}
        names = [names.get(i) for i in range(len(names))]
    if not isinstance(names, (list, tuple)) or tuple(names) != NAMES:
        raise ValueError(f"Expected class IDs 0 to 6 in this order: {NAMES}")


def data_path(path, split):
    """Return an absolute YAML path so paths without a root resolve beside it."""
    path = Path(path).expanduser().resolve(strict=True)
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    check_names(data.get("names"))
    if data.get("label_groups", GROUPS) != GROUPS:
        raise ValueError(f"Expected label_groups {GROUPS}")
    if not data.get(split):
        raise ValueError(f"Missing {split!r} split in {path}")
    return str(path)


def summarize(box):
    """Average classes inside each attribute, then give each attribute 1/3 weight."""
    rows = {int(cls): i for i, cls in enumerate(box.ap_class_index)}
    missing = sorted(set(range(len(NAMES))) - rows.keys())
    report = {
        "official": {"mAP50": float(box.map50), "mAP50-95": float(box.map)},
        "missing_class_ids": missing,
        "per_class": {},
        "per_attribute": {},
        "attribute_macro": None,
    }
    for cls, i in rows.items():
        report["per_class"][NAMES[cls]] = {"AP50": float(box.ap50[i]), "AP50-95": float(box.ap[i])}
    for group, ids in GROUPS.items():
        group_ap = None
        if all(i in rows for i in ids):
            group_ap = {
                key: mean(report["per_class"][NAMES[i]][key] for i in ids) for key in ("AP50", "AP50-95")
            }
        report["per_attribute"][group] = group_ap
    if not missing:
        report["attribute_macro"] = {
            key: mean(group[key] for group in report["per_attribute"].values()) for key in ("AP50", "AP50-95")
        }
    return report

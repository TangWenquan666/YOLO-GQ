"""Section 3.6 method implementation for the released YOLO-GQ graph."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from scipy.stats import t, ttest_rel

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import ap_per_class, box_iou
from ultralytics.utils.ops import xywh2xyxy

from yolo_gq import YOLOGQ
from yolo_gq.attributes import NAMES, check_names, data_path

GROUPS = {"Damage": [0, 1], "Compactness": [2, 3], "Maturity": [4, 5, 6]}
THRESHOLDS = np.linspace(0.50, 0.95, 10)
FLOOR, LIMIT, OPERATING = 0.001, 300, 0.35


def marginalize12(scores):
    """Input probabilities in 6*damage + 3*compactness + maturity order."""
    if scores.shape[-1] != 12:
        raise ValueError("Expected 12 scores per box")
    x = scores.reshape(*scores.shape[:-1], 2, 2, 3)
    return torch.cat([x.sum((-2, -1)), x.sum((-3, -1)), x.sum((-3, -2))], -1)


def candidates(boxes, scores):
    """Pre-NMS decoded xyxy boxes and seven sigmoid scores, one image at a time."""
    if scores.shape != (len(boxes), 7):
        raise ValueError("Expected seven decoded scores per box")
    maximum = scores.amax(1)
    anchors = maximum.argsort(descending=True, stable=True)[:LIMIT]
    anchors = anchors[maximum[anchors] >= FLOOR]
    pairs = scores[anchors].flatten()
    order = pairs.argsort(descending=True, stable=True)[:LIMIT]
    order = order[pairs[order] >= FLOOR]
    classes = dict(bboxes=boxes[anchors[order // 7]], conf=pairs[order], cls=(order % 7).float())
    locations = dict(bboxes=boxes[anchors], conf=maximum[anchors], cls=torch.zeros_like(maximum[anchors]))
    return classes, locations


def matches(pred, gt):
    """Greedy same-class matching by score, reset for each image and IoU."""
    hits = np.zeros((len(pred["conf"]), 10), dtype=bool)
    if not len(hits) or not len(gt["cls"]):
        return hits
    overlap = box_iou(pred["bboxes"].float(), gt["bboxes"].float())
    overlap[pred["cls"][:, None] != gt["cls"][None, :]] = -1
    overlap = overlap.cpu().numpy()
    order = np.argsort(-pred["conf"].cpu().numpy(), kind="stable")
    for k, threshold in enumerate(THRESHOLDS):
        used = np.zeros(overlap.shape[1], dtype=bool)
        for j in order[overlap[order].max(1) >= threshold]:
            row = np.where(used, -1, overlap[j])
            target = row.argmax()
            if row[target] >= threshold:
                hits[j, k] = used[target] = True
                if used.all():
                    break
    return hits


def operating_point(tp, conf, pred_cls, target_cls, c):
    keep = (pred_cls == c) & (conf >= OPERATING)
    correct = int(tp[keep, 0].sum())
    count, support = int(keep.sum()), int((target_cls == c).sum())
    return {"P": correct / max(count, 1), "R": correct / max(support, 1),
            "F1": 2 * correct / max(count + support, 1)}


def ap_row(ap):
    return {"AP50": float(ap[0]), "AP75": float(ap[5]), "AP50_95": float(ap.mean())}


def report(ap, box_ap, stats, loc):
    rows = {name: {**ap_row(ap[i]), **operating_point(*stats, i)} for i, name in enumerate(NAMES)}
    attributes = {name: {k: mean(rows[NAMES[i]][k] for i in ids) for k in rows[NAMES[0]]}
                  for name, ids in GROUPS.items()}
    macro = {k: mean(row[k] for row in rows.values()) for k in rows[NAMES[0]]}
    equal = {k: mean(row[k] for row in attributes.values()) for k in rows[NAMES[0]]}
    box = {**ap_row(box_ap), **operating_point(*loc, 0)}
    values = {}
    for key, suffix in zip(("AP50", "AP75", "AP50_95"), ("0.5", "0.75", "0.5:0.95")):
        values[f"mAP@{suffix}"] = macro[key]
        values[f"mAP_attr@{suffix}"] = equal[key]
        values[f"Box AP@{suffix}"] = box[key]
    return dict(metrics=values, per_class=rows, per_attribute=attributes, box=box,
                seven_class=macro, equal_attribute=equal, operating_conf=OPERATING, operating_iou=0.50)


class PaperValidator(DetectionValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        check_names(self.names)
        self.location_stats = []

    def postprocess(self, preds):
        decoded = preds[0] if isinstance(preds, (tuple, list)) else preds
        if decoded.ndim != 3 or decoded.shape[1] != 11:
            raise ValueError("Expected [batch, 4+7, anchors] from YOLO-GQ")
        # Detect._inference already applied sigmoid. No objectness multiplier or NMS.
        pairs = [candidates(xywh2xyxy(row[:, :4]), row[:, 4:]) for row in decoded.float().transpose(1, 2)]
        self.locations = [location for _, location in pairs]
        return [pred for pred, _ in pairs]

    def _process_batch(self, preds, batch):
        return {"tp": matches(preds, batch)}

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for i, pred in enumerate(self.locations):
            gt = self._prepare_batch(i, batch)
            unique = torch.unique(gt["bboxes"], dim=0)
            target = dict(bboxes=unique, cls=gt["cls"].new_zeros(len(unique)))
            self.location_stats.append((matches(pred, target), pred["conf"].cpu().numpy(),
                                        np.zeros(len(pred["conf"])), np.zeros(len(unique))))

    def get_stats(self):
        stats = tuple(np.concatenate(self.metrics.stats[k]) for k in ("tp", "conf", "pred_cls", "target_cls"))
        loc = tuple(np.concatenate(a) for a in zip(*self.location_stats))
        result = super().get_stats()
        if not np.array_equal(self.metrics.box.ap_class_index, np.arange(7)):
            raise ValueError("All seven ground-truth classes are required for a complete report")
        self.paper = report(self.metrics.box.all_ap, ap_per_class(*loc)[5][0], stats, loc)
        fitness = self.paper["metrics"]["mAP_attr@0.5"]
        result.update({"fitness": fitness, "metrics/mAP_attr50": fitness})
        return result


def compare(rows, reference, candidate, metric, split):
    if reference == candidate:
        raise ValueError("Two distinct models are required")
    groups = {reference: {}, candidate: {}}
    for row in rows:
        if row["split"] != split or row["model"] not in groups:
            continue
        group = groups[row["model"]]
        seed, value = int(row["seed"]), float(row[metric])
        if seed in group or not 0 <= value <= 1:
            raise ValueError("Duplicate seed, non-finite value or metric outside [0,1]")
        group[seed] = value
    if any(set(g) != set(range(5)) for g in groups.values()):
        raise ValueError("Each model needs exactly seeds 0 through 4 on the same split")
    x, y = ([g[i] for i in range(5)] for g in groups.values())
    delta = [b - a for a, b in zip(x, y)]
    half = t.ppf(.975, 4) * stdev(delta) / math.sqrt(5)

    def interval(values):
        margin = t.ppf(.975, 4) * stdev(values) / math.sqrt(5)
        return [100*(mean(values)-margin), 100*(mean(values)+margin)]

    p = float(ttest_rel(y, x, alternative="two-sided").pvalue) if stdev(delta) else None
    return dict(reference_ci95_pct=interval(x), candidate_ci95_pct=interval(y),
                reference_mean_pct=100*mean(x), reference_sd_pct=100*stdev(x),
                candidate_mean_pct=100*mean(y), candidate_sd_pct=100*stdev(y),
                gain_pp=100*mean(delta), gain_sd_pp=100*stdev(delta),
                ci95_low_pp=100*(mean(delta)-half), ci95_high_pp=100*(mean(delta)+half),
                p_uncorrected=p)


def paired_csv(path, reference, candidate, metric, split="test"):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return compare(csv.DictReader(handle), reference, candidate, metric, split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    ev = subs.add_parser("eval")
    ev.add_argument("--weights", type=Path, required=True)
    ev.add_argument("--data", type=Path, required=True)
    ev.add_argument("--split", choices=("val", "test"), default="val")
    ev.add_argument("--device", default=None)
    ev.add_argument("--batch", type=int, default=64)
    ev.add_argument("--workers", type=int, default=0)
    ev.add_argument("--output", type=Path)
    stat = subs.add_parser("stats")
    stat.add_argument("csv", type=Path)
    stat.add_argument("--reference", required=True)
    stat.add_argument("--candidate", required=True)
    stat.add_argument("--split", choices=("val", "test"), default="test")
    stat.add_argument("--metric", default="mAP_attr@0.5")
    args = parser.parse_args()
    if args.command == "stats":
        result = paired_csv(args.csv, args.reference, args.candidate, args.metric, args.split)
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    model = YOLOGQ(args.weights)
    validator = PaperValidator(args=dict(data=data_path(args.data, args.split), task="detect",
                                         split=args.split, mode="val", imgsz=640, batch=args.batch,
                                         device=args.device, workers=args.workers, plots=False,
                                         conf=FLOOR, max_det=LIMIT, verbose=False, save_json=False))
    validator(model=model.model)
    payload = json.dumps({"split": args.split, **validator.paper}, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()

"""Run the official detector validator and summarize per-attribute AP."""

import argparse
import json
from pathlib import Path

from yolo_gq import YOLOGQ
from yolo_gq.attributes import data_path, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--name", help="Output directory name, defaults to the selected split")
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()

    data = data_path(args.data, args.split)
    metrics = YOLOGQ(args.weights).val(
        data=data,
        split=args.split,
        imgsz=640,
        device=args.device,
        batch=args.batch,
        workers=args.workers,
        project=str(args.project.resolve()),
        name=args.name or args.split,
        plots=args.plots,
    )
    report = {"split": args.split, **summarize(metrics.box)}
    payload = json.dumps(report, indent=2, allow_nan=False)
    target = Path(metrics.save_dir) / "attributes.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    print(f"Report: {target}")


if __name__ == "__main__":
    main()

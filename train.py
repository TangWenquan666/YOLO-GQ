"""Train YOLO-GQ from scratch with validation-based checkpoint selection."""

import argparse
from pathlib import Path

from yolo_gq import YOLOGQ
from yolo_gq.attributes import data_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Dataset YAML")
    parser.add_argument("--device", default=None, help="One CUDA device, e.g. 0, or cpu")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--name", default="train")
    parser.add_argument("--no-cache", action="store_true", help="Read images on demand")
    parser.add_argument("--no-amp", action="store_true", help="Use full precision")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    data = data_path(args.data, "train")
    model = YOLOGQ()
    model.train(
        data=data,
        project=str(args.project.resolve()),
        name=args.name,
        device=args.device,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        seed=args.seed,
        imgsz=640,
        deterministic=True,
        pretrained=False,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=3.0,
        nbs=64,
        mosaic=1.0,
        close_mosaic=10,
        mixup=0.0,
        patience=0,
        cache=not args.no_cache,
        amp=not args.no_amp,
        val=True,
        split="val",
        save=True,
        save_period=10,
        plots=not args.no_plots,
    )
    print(f"Best checkpoint: {model.trainer.best}")


if __name__ == "__main__":
    main()

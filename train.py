"""Train YOLO-GQ with validation-based checkpoint selection."""

import argparse
from pathlib import Path

from copy import copy

import yaml
from ultralytics import YOLO
from yolo_gq import YOLOGQ
from yolo_gq.model import GQTrainer
from yolo_gq.attributes import data_path


class PaperTrainer(GQTrainer):
    """Single-device Section 3.6 implementation."""

    def preprocess_batch(self, batch):
        from torchvision.transforms import RandomErasing

        batch = super().preprocess_batch(batch)
        # Detection augmentation in 8.4.56 does not consume the classification erasing option.
        erase = RandomErasing(p=self.args.erasing, inplace=True)
        for image in batch["img"]:
            erase(image)
        return batch

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        source = YOLO(self.args.pretrained, task="detect").model
        if len(source.names) != 80:
            raise ValueError("Expected an 80-class COCO source checkpoint")
        state = model.state_dict()
        limit = min(len(model.yaml["backbone"]), len(source.yaml["backbone"]))
        compatible = {
            key: value for key, value in source.float().state_dict().items()
            if key in state and key.startswith("model.") and int(key.split(".")[1]) < limit
            and value.shape == state[key].shape
        }
        if not any(k.endswith("conv.weight") for k in compatible):
            raise ValueError("No compatible backbone convolution weights")
        model.load_state_dict(compatible, strict=False)
        print(f"Loaded {len(compatible)} matching backbone tensors")
        return model

    def get_validator(self):
        from scripts.eval_paper_metrics import PaperValidator

        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return PaperValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args),
                              _callbacks=self.callbacks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Section 3.6 YAML")
    parser.add_argument("--coco", type=Path, help="Trusted local COCO YOLO26n weights for --config")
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
    selected, _ = parser.parse_known_args()
    config = {}
    if selected.config:
        if not selected.coco or not selected.coco.is_file():
            parser.error("--config requires --coco with a local YOLO26n checkpoint")
        if selected.device and "," in selected.device:
            parser.error("Use one device per seed")
        config = yaml.safe_load(selected.config.read_text(encoding="utf-8-sig"))
        parser.set_defaults(**{k: config[k] for k in ("seed", "epochs", "batch")})
    elif selected.coco:
        parser.error("--coco requires --config")
    args = parser.parse_args()

    data = data_path(args.data, "train")
    model = YOLOGQ()
    if args.config:
        if args.seed not in range(5):
            parser.error("Use seed 0 through 4")
        data_path(args.data, "val")
        config.update(epochs=args.epochs, batch=args.batch, seed=args.seed,
                      pretrained=str(args.coco.resolve()), amp=config["amp"] and not args.no_amp,
                      workers=args.workers, plots=not args.no_plots, cache=False, val=True, split="val")
        model.train(trainer=PaperTrainer, data=data, project=str(args.project.resolve()),
                    name=args.name, device=args.device, **config)
        print(f"Best checkpoint: {model.trainer.best}")
        return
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

"""Exercise the three CLI entry points on disposable synthetic images."""

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def make_dataset(root):
    shutil.copyfile(ROOT / "configs" / "grapes.yaml", root / "grapes.yaml")
    for split_id, split in enumerate(("train", "val", "test")):
        images, labels = root / "images" / split, root / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for i, ids in enumerate(((0, 2, 4), (1, 3, 5), (0, 3, 6), (1, 2, 4))):
            image = Image.new("RGB", (320, 320), (20 + split_id * 10, 40 + i * 10, 60))
            ImageDraw.Draw(image).ellipse((80, 80, 240, 240), fill=(120, 70, 30 + i * 25))
            image.save(images / f"{i}.jpg")
            (labels / f"{i}.txt").write_text(
                "".join(f"{cls} 0.5 0.5 0.5 0.5\n" for cls in ids), encoding="utf-8"
            )


def main():
    with tempfile.TemporaryDirectory(prefix="yolo-gq-") as folder:
        root = Path(folder)
        make_dataset(root)
        (root / "settings").mkdir()
        env = dict(
            os.environ,
            YOLO_OFFLINE="true",
            YOLO_AUTOINSTALL="false",
            YOLO_CONFIG_DIR=str(root / "settings"),
            CUDA_VISIBLE_DEVICES="-1",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
        )

        def run(script, *args):
            subprocess.run(
                [sys.executable, str(ROOT / script), "--device", "cpu", *args], cwd=root, env=env, check=True
            )

        data = ["--data", "grapes.yaml", "--batch", "2"]
        run("train.py", *data, "--epochs", "1", "--no-cache", "--no-amp", "--no-plots")
        train = root / "runs" / "train"
        weights = train / "weights" / "best.pt"
        assert weights.is_file()
        with (train / "results.csv").open(encoding="utf-8") as handle:
            last = list(csv.DictReader(handle))[-1]
        assert all(
            math.isfinite(float(last[k])) for k in ("train/box_loss", "train/cls_loss", "train/dfl_loss")
        )
        run("val.py", *data, "--split", "test", "--weights", str(weights))
        report = json.loads((root / "runs" / "test" / "attributes.json").read_text())
        assert len(report["per_class"]) == 7 and report["attribute_macro"] is not None
        run("predict.py", "--weights", str(weights), "--source", "images/test/0.jpg")
        assert (root / "runs" / "predict" / "0.jpg").is_file()
        print("Passed training, checkpoint reload, validation and prediction.")


if __name__ == "__main__":
    main()

"""Save annotated images and multi-label detections for YOLO-GQ."""

import argparse
from pathlib import Path

from yolo_gq import YOLOGQ


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="Image, image directory or video")
    parser.add_argument("--device", default=None)
    parser.add_argument("--conf", type=float, default=0.25, help="Minimum score for each label")
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--name", default="predict")
    args = parser.parse_args()

    model = YOLOGQ(args.weights)
    results = model.predict(
        source=str(args.source.expanduser().resolve(strict=True)),
        device=args.device,
        imgsz=640,
        conf=args.conf,
        project=str(args.project.resolve()),
        name=args.name,
        save=True,
        save_txt=True,
        save_conf=True,
        stream=True,
    )
    for result in results:
        print(f"{Path(result.path).name}: {len(result.boxes)} attribute detections")
    print(f"Predictions: {model.predictor.save_dir}")


if __name__ == "__main__":
    main()

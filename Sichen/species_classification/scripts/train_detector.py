"""Train a YOLO segmentation model to find mosquitoes, using the weak labels from
scripts/make_yolo_labels.py.

One class ("mosquito"). The point is not the detector's own score -- finding one dark insect
on a bright background is easy -- it is to get a box we can cut a high-resolution crop from,
instead of picking the largest dark blob in the frame and hoping it is the mosquito.

Outputs go to runs_detector/<name>/, which is NOT the same folder as the classifier runs.

Usage:
  python scripts/train_detector.py --epochs 5     # quick check that the plumbing works
  python scripts/train_detector.py                # full run (50 epochs)
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "data" / "processed" / "yolo_seg" / "dataset.yaml"
OUT_ROOT = ROOT / "runs_detector"


def pick_device():
    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11n-seg.pt",
                        help="nano is plenty for one easy class; -s / -m if it is not")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=800,
                        help="the images are 800x600; going lower throws away leg detail")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--name", default="seg")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if not DATA_YAML.exists():
        raise SystemExit(f"{DATA_YAML} missing -- run scripts/make_yolo_labels.py first")

    device = args.device or pick_device()
    print(f"device: {device}")

    model = YOLO(args.model)
    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(OUT_ROOT),
        name=args.name,
        exist_ok=False,
        # The mosquito is one object per image and always roughly centred-ish; mosaic glues
        # four images together and mostly teaches the model about collages we will never see.
        mosaic=0.0,
        # Our two species differ by pale scale patterns, so keep colour jitter mild, the same
        # reasoning as in the classifier's transforms.
        hsv_h=0.0, hsv_s=0.3, hsv_v=0.3,
        flipud=0.5, fliplr=0.5,
        patience=15,
        plots=True,
    )
    print(f"\ndone -> {OUT_ROOT / args.name}")


if __name__ == "__main__":
    main()

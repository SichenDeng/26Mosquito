"""Run the backbone comparison: 3 architectures x 2 kinds of crop, everything else identical.

The two questions this answers, both on val only (test stays untouched):
  1. Does a newer backbone beat ResNet-50 on the same images?
  2. Is cropping enough on its own, or does the background still have to be painted out?
     (the background of this dataset leaks the species -- see results/README.md)

Every run gets the same seed, schedule, learning rates, batch size and augmentation, so the
only thing that changes between two runs is the one thing named in its tag. Caveat worth
remembering when reading the table: identical hyperparameters are what makes the comparison
fair, but they are not necessarily the best ones for each architecture -- ConvNeXt in
particular is usually fine-tuned with a lower learning rate. A win here means "better under
our settings", not "better in general".

Usage:
  python scripts/compare_backbones.py --dry-run     # print the commands, run nothing
  python scripts/compare_backbones.py               # run all six
  python scripts/compare_backbones.py --arch convnext_tiny --images masked
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ARCHS = ["resnet50", "efficientnet_v2_s", "convnext_tiny"]
IMAGE_SETS = {
    "plain": "data/processed/ong2021_crops",
    "masked": "data/processed/ong2021_crops_masked",
}
INPUT_SIZE = ("384", "384")  # the crops are square, so no 4:3 to preserve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", action="append", choices=ARCHS,
                        help="repeatable; default is all three")
    parser.add_argument("--images", action="append", choices=sorted(IMAGE_SETS),
                        help="repeatable; default is both")
    parser.add_argument("--batch-size", default="16")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    archs = args.arch or ARCHS
    image_sets = args.images or sorted(IMAGE_SETS)

    jobs = [(a, s) for s in image_sets for a in archs]
    print(f"{len(jobs)} runs: {', '.join(a + '/' + s for a, s in jobs)}\n")

    for arch, image_set in jobs:
        tag = f"{arch}_{image_set}"
        command = [sys.executable, "train.py",
                   "--arch", arch,
                   "--image-dir", IMAGE_SETS[image_set],
                   "--input-size", *INPUT_SIZE,
                   "--batch-size", args.batch_size,
                   "--tag", tag]
        print("$ " + " ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)

    if args.dry_run:
        return

    print("\n==== best val accuracy per run (val only, test untouched) ====")
    rows = []
    for run_dir in sorted((ROOT / "runs").iterdir()):
        history = run_dir / "history.csv"
        if not history.exists():
            continue
        with open(history) as f:
            epochs = list(csv.DictReader(f))
        if not epochs:
            continue
        # the saved checkpoint is the lowest val loss, so report that epoch's accuracy
        best = min(epochs, key=lambda e: float(e["val_loss"]))
        rows.append((run_dir.name, float(best["val_loss"]), float(best["val_acc"]),
                     int(best["epoch"])))
    for name, loss, acc, epoch in rows:
        print(f"{name:<44} val loss {loss:.3f}  val acc {acc:.3f}  (epoch {epoch})")
    print("\nval is 180 images from 45 mosquitoes: one mosquito wrong is about 2 points, "
          "so gaps of 1-2 points are noise.")


if __name__ == "__main__":
    main()

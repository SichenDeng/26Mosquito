"""Cut each mosquito out of the FULL-SIZE original and save a crop for the classifier.

The point of detect-then-classify: a classifier resizes whatever it is given down to its input
size, so feeding it the whole frame spends most of those pixels on empty background and leaves
the mosquito a few dozen pixels across. The median box here is 292 px wide in the 800 px copy,
which is ~1200 px in the 3280 px original -- so cropping from the original, not from the 800 px
copy, is what actually buys the resolution.

Two versions are written, so the next experiment can change one thing at a time:
  ong2021_crops         the crop as it is (background still visible inside the box)
  ong2021_crops_masked  same crop, background replaced by background_test.FILL_COLOR

Why both: the background of this dataset leaks the species (see results/README.md). Cropping
already removes most of it; masking removes the rest but also throws away context. Which one
wins is a question for the classifier comparison, not something to decide here.

Boxes come from data/processed/yolo_seg/boxes.csv (the weak labels) by default, so the crops
are deterministic and no detector error gets mixed into the classifier comparison. Pass
--from-detector <weights.pt> to cut the crops from the detector's own predictions instead,
which is what the real pipeline will do.

Usage:
  python scripts/make_crops.py
  python scripts/make_crops.py --from-detector runs_detector/seg/weights/best.pt
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from background_test import FILL_COLOR, mosquito_mask  # noqa: E402
from scripts.make_yolo_labels import CLOSE_RADIUS  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "ong2021"
SMALL_DIR = ROOT / "data" / "processed" / "ong2021_800"
BOXES_CSV = ROOT / "data" / "processed" / "yolo_seg" / "boxes.csv"
OUT_PLAIN = ROOT / "data" / "processed" / "ong2021_crops"
OUT_MASKED = ROOT / "data" / "processed" / "ong2021_crops_masked"

# Margin around the box, as a fraction of its longer side. The labels miss a detached leg tip
# by up to ~66 px (90th percentile) in the 800 px frame, which is ~22% of the median box, so a
# margin this size puts almost all of those back without dragging in much background.
MARGIN_FRAC = 0.12
CROP_SIZE = 384  # the crop is square, so the classifier can resize it without distortion


def square_box(x1, y1, x2, y2, width, height):
    """Smallest square around the box plus a margin, pushed inside the image if it overflows."""
    side = max(x2 - x1, y2 - y1) * (1 + 2 * MARGIN_FRAC)
    side = min(side, width, height)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = min(max(cx - side / 2, 0), width - side)
    top = min(max(cy - side / 2, 0), height - side)
    return round(left), round(top), round(left + side), round(top + side)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-detector", help="weights of a trained YOLO seg model")
    parser.add_argument("--size", type=int, default=CROP_SIZE)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    with open(BOXES_CSV) as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    detector = None
    if args.from_detector:
        from ultralytics import YOLO
        detector = YOLO(args.from_detector)

    records, missed = [], 0
    for i, row in enumerate(rows, 1):
        rel = row["path"]
        small = Image.open(SMALL_DIR / rel).convert("RGB")
        sw, sh = small.size

        if detector is not None:
            result = detector.predict(SMALL_DIR / rel, verbose=False, conf=0.25)[0]
            if len(result.boxes) == 0:
                missed += 1
                continue
            best = int(result.boxes.conf.argmax())
            x1, y1, x2, y2 = (float(v) for v in result.boxes.xyxy[best])
            mask_small = None
            if result.masks is not None:
                mask_small = result.masks.data[best].cpu().numpy() > 0.5
                mask_small = cv2.resize(mask_small.astype(np.uint8), (sw, sh),
                                        interpolation=cv2.INTER_NEAREST) > 0
        else:
            x1, y1, x2, y2 = (float(row[k]) for k in ("full_x1", "full_y1", "full_x2", "full_y2"))
            mask_small = mosquito_mask(small)
            kernel = np.ones((2 * CLOSE_RADIUS + 1,) * 2, np.uint8)
            mask_small = cv2.morphologyEx(mask_small.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0

        raw_path = RAW_DIR / rel
        source = Image.open(raw_path).convert("RGB") if raw_path.exists() else small
        if not raw_path.exists() and i == 1:
            print(f"!! {RAW_DIR} not found -- falling back to the 800 px copies, which throws "
                  f"away the resolution this script exists for")
        rw, rh = source.size
        scale_x, scale_y = rw / sw, rh / sh

        box = square_box(x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y, rw, rh)
        crop = source.crop(box).resize((args.size, args.size), Image.LANCZOS)

        dest = OUT_PLAIN / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        crop.save(dest, quality=95)

        if mask_small is not None:
            # The mask was computed on the 800 px copy; scale it up to the crop. Edges come out
            # a little blocky, which does not matter for painting the background over.
            big = cv2.resize(mask_small.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST)
            mask_crop = Image.fromarray(big * 255).crop(box).resize(
                (args.size, args.size), Image.NEAREST)
            pixels = np.asarray(crop).copy()
            pixels[np.asarray(mask_crop) == 0] = FILL_COLOR
            dest_m = OUT_MASKED / rel
            dest_m.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(dest_m, quality=95)

        records.append({"path": rel, "split": row["split"], "species": row["species"],
                        "src_w": rw, "src_h": rh,
                        "crop_px": box[2] - box[0], "upscaled": box[2] - box[0] < args.size})
        if i % 200 == 0 or i == len(rows):
            print(f"{i}/{len(rows)}", flush=True)

    sizes = np.array([r["crop_px"] for r in records])
    upscaled = sum(r["upscaled"] for r in records)
    print(f"\nwrote {len(records)} crops to {OUT_PLAIN} and {OUT_MASKED}")
    if missed:
        print(f"{missed} images where the detector found nothing")
    print(f"crop side in source pixels: median {np.median(sizes):.0f}, "
          f"5th-95th {np.percentile(sizes, 5):.0f}-{np.percentile(sizes, 95):.0f}")
    print(f"{upscaled} crops were smaller than {args.size} px and had to be upscaled")


if __name__ == "__main__":
    main()

"""Turn the threshold segmentation into YOLO segmentation labels, so no image has to be
labelled by hand.

Why a detector at all: feeding the whole 800x600 image to a classifier wastes resolution --
the network resizes it down and the mosquito ends up a few dozen pixels across, which is far
too coarse for the scale patterns that tell the two species apart. A box lets us cut the crop
out of the full-size original instead.

These are WEAK LABELS: they come from background_test.segment(), not from a human, so on this
dataset the detector can only imitate that segmenter.

Worth keeping in mind: every training image here is a single dark object on a bright, empty
background, so "dark elongated thing" is close to a complete description of the target. A
detector trained only on this will have no reason to reject dark clutter it has never seen.
Images with other species, other insects and busier backgrounds are the fix for that.

One class only ("mosquito"), not one per species: species is the classifier's job, and a
species-agnostic detector keeps working when Culex / Anopheles specimens arrive.

Writes into data/processed/yolo_seg/:
  images/{train,val,test}/<name>.jpg   symlinks to data/processed/ong2021_800 (no copies)
  labels/{train,val,test}/<name>.txt   "0 x1 y1 x2 y2 ..." normalised polygon
  dataset.yaml                         ultralytics config
  boxes.csv                            one row per image: box in 800x600 pixels + mask stats,
                                       used later to cut crops out of the full-size originals
  preview.jpg                          a few labels drawn on the images, to check by eye

Usage:  python scripts/make_yolo_labels.py [--limit N]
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
from background_test import mosquito_mask  # noqa: E402

IMAGE_DIR = ROOT / "data" / "processed" / "ong2021_800"
SPLITS_CSV = ROOT / "data" / "splits.csv"
OUT_DIR = ROOT / "data" / "processed" / "yolo_seg"

# cv2.approxPolyDP tolerance in pixels. Small, because mosquito legs are thin and a coarse
# polygon would cut them off; ultralytics turns the polygon back into a mask anyway.
POLY_EPSILON = 1.0
PREVIEW_N = 12
# The pale bands on the legs are not dark enough to pass the segmenter's weak threshold, so a
# leg comes out as a row of dashes and the largest contour ends up being the body alone -- its
# box then misses most of the legs (box IoU with the true extent was only 0.77). Closing the
# mask first reconnects the dashes. Radius 8 was the knee of the curve on a 120-image sample:
# contours 7.9 -> 1.8, box IoU 0.77 -> 0.94, mask area only 1.17x. Larger radii bridge parts
# that are not connected. Side effect, a welcome one: the pale bands end up inside the mask,
# and leg banding is one of the features that separates the two species.
CLOSE_RADIUS = 8


def polygon_from_mask(mask):
    """Largest outer contour of the closed mask, as an (N, 2) int array, plus sanity numbers."""
    kernel = np.ones((2 * CLOSE_RADIUS + 1, 2 * CLOSE_RADIUS + 1), np.uint8)
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, {}
    areas = [cv2.contourArea(c) for c in contours]
    best = int(np.argmax(areas))
    poly = cv2.approxPolyDP(contours[best], POLY_EPSILON, closed=True).reshape(-1, 2)
    stats = {
        "n_contours": len(contours),
        # how much of the mask the chosen contour covers; well below 1 means the mask fell
        # apart and the label is missing pieces of the mosquito
        "largest_area_frac": round(areas[best] / max(sum(areas), 1e-6), 4),
        "n_points": len(poly),
    }
    return poly, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only the first N images, for a quick check")
    args = parser.parse_args()

    with open(SPLITS_CSV) as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    for split in ("train", "val", "test"):
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    records, previews = [], []
    for i, row in enumerate(rows, 1):
        rel, split = row["path"], row["split"]
        name = Path(rel).stem
        src = IMAGE_DIR / rel

        image = Image.open(src).convert("RGB")
        width, height = image.size
        mask = mosquito_mask(image)
        poly, stats = polygon_from_mask(mask)
        if poly is None or len(poly) < 3:
            print(f"  !! no contour for {rel}, skipped")
            continue

        x1, y1 = poly[:, 0].min(), poly[:, 1].min()
        x2, y2 = poly[:, 0].max(), poly[:, 1].max()

        # The polygon is the largest contour only, so thin leg tips that got detached are
        # outside it. Record the box around the whole mask too, to see how much is lost.
        mys, mxs = np.nonzero(mask)
        mx1, my1, mx2, my2 = mxs.min(), mys.min(), mxs.max(), mys.max()
        grow = max(x1 - mx1, y1 - my1, mx2 - x2, my2 - y2)

        # label: class, then the polygon as x/width y/height pairs
        flat = (poly.astype(np.float64) / [width, height]).clip(0, 1).reshape(-1)
        label_path = OUT_DIR / "labels" / split / f"{name}.txt"
        label_path.write_text("0 " + " ".join(f"{v:.6f}" for v in flat) + "\n")

        link = OUT_DIR / "images" / split / f"{name}.jpg"
        if not link.exists():
            link.symlink_to(src.resolve())

        records.append({
            "path": rel, "split": split, "species": row["species"],
            "specimen_id": row["specimen_id"],
            "img_w": width, "img_h": height,
            "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
            "box_w": int(x2 - x1), "box_h": int(y2 - y1),
            "box_area_frac": round(float((x2 - x1) * (y2 - y1)) / (width * height), 4),
            # box around every mask pixel, including pieces the polygon left out
            "full_x1": int(mx1), "full_y1": int(my1), "full_x2": int(mx2), "full_y2": int(my2),
            "outside_poly_px": int(grow),
            "mask_px": int(mask.sum()), **stats,
        })
        if len(previews) < PREVIEW_N and i % max(len(rows) // PREVIEW_N, 1) == 0:
            previews.append((np.asarray(image).copy(), poly, name))
        if i % 200 == 0 or i == len(rows):
            print(f"{i}/{len(rows)}", flush=True)

    with open(OUT_DIR / "boxes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    (OUT_DIR / "dataset.yaml").write_text(
        f"path: {OUT_DIR}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: mosquito\n"
    )

    if previews:
        tiles = []
        for image, poly, name in previews:
            cv2.polylines(image, [poly], True, (255, 0, 0), 2)
            x1, y1, x2, y2 = poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max()
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(image, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
            tiles.append(cv2.resize(image, (400, 300)))
        rows_of_tiles = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles) - 3, 4)]
        Image.fromarray(np.vstack(rows_of_tiles)).save(OUT_DIR / "preview.jpg", quality=92)

    boxes = np.array([[r["box_w"], r["box_h"]] for r in records])
    fracs = np.array([r["box_area_frac"] for r in records])
    split_pieces = sum(r["largest_area_frac"] < 0.9 for r in records)
    outside = np.array([r["outside_poly_px"] for r in records])
    print(f"\nwrote {len(records)} labels to {OUT_DIR}")
    print(f"box width  px: median {np.median(boxes[:, 0]):.0f}  "
          f"5th-95th {np.percentile(boxes[:, 0], 5):.0f}-{np.percentile(boxes[:, 0], 95):.0f}")
    print(f"box height px: median {np.median(boxes[:, 1]):.0f}  "
          f"5th-95th {np.percentile(boxes[:, 1], 5):.0f}-{np.percentile(boxes[:, 1], 95):.0f}")
    print(f"box covers {100 * np.median(fracs):.1f}% of the image (median); "
          f"largest {100 * fracs.max():.1f}%, smallest {100 * fracs.min():.1f}%")
    print(f"{split_pieces} masks where the main contour holds <90% of the mask area "
          f"-> check these in preview.jpg")
    print(f"mask pixels outside the polygon box: median {np.median(outside):.0f} px, "
          f"90th {np.percentile(outside, 90):.0f} px, worst {outside.max()} px "
          f"({(outside > 20).sum()} images over 20 px) -> crops need a margin at least this big")


if __name__ == "__main__":
    main()

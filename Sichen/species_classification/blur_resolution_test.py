"""How much blur and how little resolution can the species pipeline tolerate? (simulation)

A simulated camera image keeps the field of view and the 4:3 shape of the raw image:
  raw image (3280x2464) -> Gaussian blur (sigma in RAW pixels) -> resize to WIDTH x WIDTH*3/4
Blur comes first because in a real camera the optics blur the scene before the sensor samples it.
The raw images are not perfectly sharp themselves, so sigma is blur ADDED to what they already have.

Every simulated image then goes through the normal pipeline, unchanged:
  resize to 800x600 -> segment (background_test.py) -> keep_mosquito -> model
Because every condition ends at 800x600 with the same field of view, a mask from the sharp image
can be reused directly on a degraded one (no coordinate mapping needed).

Sigma is kept in raw pixels. Converting to micrometres on the mosquito needs the field of view,
which for Ong 2021 is only estimated (see ESTIMATED_FOV_MM), so any um value is an estimate.

Needs the raw val images in data/raw/ong2021/ (same folder structure as data/splits.csv).

Step 1 (now): previews, to check by eye that the path works and the masks still look right.
  python blur_resolution_test.py runs/<run>/best.pt --preview
  -> runs/<run>/blur_resolution_val/preview_<image>.jpg
"""
import argparse
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageFilter

from background_test import keep_mosquito, mosquito_mask
from dataset import CLASSES, ROOT, SPLITS_CSV, eval_transform
from train import get_device, load_checkpoint

RAW_DIR = ROOT / "data" / "raw" / "ong2021"
PIPELINE_SIZE = (800, 600)   # the size segment() and the training images use
ESTIMATED_FOV_MM = 30        # rough guess of the Ong 2021 frame width; only for labelling, not used in the test

DEFAULT_WIDTHS = [3280, 1920, 1280, 800, 640, 480, 320]
PREVIEW_SIGMAS = [0, 4, 8, 16]


def simulate_camera(raw, sigma_px, width):
    """raw: full-resolution PIL image. Returns the image a camera with this blur and width would give."""
    image = raw.filter(ImageFilter.GaussianBlur(sigma_px)) if sigma_px > 0 else raw
    if width != raw.width:
        height = round(width * raw.height / raw.width)  # same field of view, same 4:3 shape
        image = image.resize((width, height), Image.BICUBIC)  # PIL low-pass filters when shrinking
    return image


def to_pipeline_size(image):
    return image.resize(PIPELINE_SIZE, Image.BICUBIC)


@torch.no_grad()
def albopictus_scores(model, transform, images, device):
    batch = torch.stack([transform(im) for im in images]).to(device)
    return torch.softmax(model(batch), dim=1)[:, CLASSES.index("albopictus")].cpu().tolist()


def iou(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else 1.0


def preview(rows, model, transform, device, widths, sigmas, out_dir):
    """One figure per image: rows = sigma, columns = width. Each panel is what the model sees
    (masked, 800x600), cropped around the mosquito. Title: albopictus score and mask IoU vs sharp."""
    for row in rows:
        raw = Image.open(RAW_DIR / row["path"]).convert("RGB")
        sharp_mask = mosquito_mask(to_pipeline_size(raw))
        ys, xs = np.nonzero(sharp_mask)
        box = (max(xs.min() - 20, 0), max(ys.min() - 20, 0),
               min(xs.max() + 20, PIPELINE_SIZE[0]), min(ys.max() + 20, PIPELINE_SIZE[1]))

        panels = []
        for sigma in sigmas:
            for width in widths:
                image = to_pipeline_size(simulate_camera(raw, sigma, width))
                mask = mosquito_mask(image)
                panels.append((sigma, width, keep_mosquito(image, mask), iou(mask, sharp_mask)))
        scores = albopictus_scores(model, transform, [p[2] for p in panels], device)

        truth = row["species"]
        fig, axes = plt.subplots(len(sigmas), len(widths), figsize=(2.2 * len(widths), 2.0 * len(sigmas)),
                                 squeeze=False)
        for ax, (sigma, width, masked, overlap), score in zip(axes.flat, panels, scores):
            predicted = "albopictus" if score >= 0.5 else "aegypti"
            ax.imshow(masked.crop(box))
            ax.set_title(f"p_alb={score:.2f}  IoU={overlap:.2f}", fontsize=8,
                         color="green" if predicted == truth else "red")
            ax.set_xticks([]), ax.set_yticks([])
        for ax, width in zip(axes[0], widths):
            ax.set_title(f"{width} px wide\n" + ax.get_title(), fontsize=8, color=ax.title.get_color())
        for ax, sigma in zip(axes[:, 0], sigmas):
            ax.set_ylabel(f"sigma={sigma} raw px", fontsize=9)
        fig.suptitle(f"{row['path']}  (true: {truth})", fontsize=10)
        fig.tight_layout()
        path = out_dir / f"preview_{Path(row['path']).stem}.jpg"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print("wrote", path, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--split", default="val")
    parser.add_argument("--preview", action="store_true", help="only write preview figures")
    parser.add_argument("--n-per-class", type=int, default=2, help="preview images per species")
    parser.add_argument("--widths", type=int, nargs="+", default=DEFAULT_WIDTHS)
    parser.add_argument("--sigmas", type=float, nargs="+", default=PREVIEW_SIGMAS)
    args = parser.parse_args()

    device = get_device()
    model, ckpt = load_checkpoint(args.checkpoint, device)
    transform = eval_transform(ckpt["input_size"], ckpt["mean"], ckpt["std"])
    with open(SPLITS_CSV) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]

    # Only the images this run will open have to be present. A preview uses a handful, and the
    # raw images are 4 GB that live on one machine only, so do not demand the whole split for it.
    if args.preview:
        rng = random.Random(0)
        needed = [r for c in CLASSES for r in rng.sample([r for r in rows if r["species"] == c], args.n_per_class)]
    else:
        needed = rows
    missing = [r["path"] for r in needed if not (RAW_DIR / r["path"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of the {len(needed)} raw images this run needs are missing "
                         f"in {RAW_DIR}:\n  " + "\n  ".join(missing[:10]))

    out_dir = Path(args.checkpoint).parent / f"blur_resolution_{args.split}"
    out_dir.mkdir(exist_ok=True)
    if args.preview:
        preview(needed, model, transform, device, args.widths, args.sigmas, out_dir)
    else:
        raise SystemExit("Full evaluation is the next step; run with --preview for now.")


if __name__ == "__main__":
    main()

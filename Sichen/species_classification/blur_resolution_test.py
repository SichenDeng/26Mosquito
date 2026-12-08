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

Two variants per condition, so segmentation and classifier failures can be told apart:
  end_to_end  segment the degraded image itself (what would really happen)
  sharp_mask  reuse the mask of the sharp, full-width image (only the classifier sees the degradation)

Statistics (val only; test stays untouched): image accuracy, per-class recall, accuracy of a
per-mosquito vote (mean score of its 4 images), and a 95 % CI from a bootstrap that resamples
MOSQUITOES (all 4 images of one specimen together). Labels in summary.csv:
  candidate  accuracy >= 70 % AND both class recalls >= 70 %   -> worth checking with real photos
  confirmed  candidate AND the CI lower bound >= 70 %
The recall condition matters: heavy blur makes the model call almost everything aegypti, which can
push accuracy over 70 % while albopictus is at chance.

Needs the raw images in data/raw/ong2021/ (scripts/download_ong2021.py --split val).

  python blur_resolution_test.py runs/<run>/best.pt --preview         previews of 4 images, ~2 min
  python blur_resolution_test.py runs/<run>/best.pt                   full grid (resumes if stopped)
  python blur_resolution_test.py runs/<run>/best.pt --summarize-only  redo tables/figures only
Writes into runs/<run>/blur_resolution_<split>/:
  predictions.csv        one row per image x width x sigma x variant
  summary.csv            one row per width x sigma x variant
  heatmap.png            accuracy and worse-class recall over width x sigma, both variants
  blur_full_res_*.jpg    what the blur looks like at full resolution, centred on the body
"""
import argparse
import csv
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageFilter

from background_test import dilate, keep_mosquito, mosquito_mask, segment
from dataset import CLASSES, ROOT, SPLITS_CSV, eval_transform
from train import get_device, load_checkpoint

RAW_DIR = ROOT / "data" / "raw" / "ong2021"
PIPELINE_SIZE = (800, 600)   # the size segment() and the training images use
ESTIMATED_FOV_MM = 30        # rough guess of the Ong 2021 frame width; only for labelling, not used in the test

DEFAULT_WIDTHS = [3280, 1920, 1280, 800, 640, 480, 320]
PREVIEW_SIGMAS = [0, 4, 8, 16]
DEFAULT_SIGMAS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24]
VARIANTS = ["end_to_end", "sharp_mask"]
TARGET = 0.70          # SR-5 species accuracy target
N_BOOTSTRAP = 2000


def blur(raw, sigma_px):
    return raw.filter(ImageFilter.GaussianBlur(sigma_px)) if sigma_px > 0 else raw


def resize_to_width(image, width):
    if width == image.width:
        return image
    height = round(width * image.height / image.width)  # same field of view, same 4:3 shape
    return image.resize((width, height), Image.BICUBIC)  # PIL low-pass filters when shrinking


def simulate_camera(raw, sigma_px, width):
    """raw: full-resolution PIL image. Returns the image a camera with this blur and width would give."""
    return resize_to_width(blur(raw, sigma_px), width)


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


# ---------------------------------------------------------------- full grid

FIELDS = ["path", "species", "specimen_id", "width", "sigma_raw_px", "variant", "p_albopictus", "mask_iou"]


def evaluate_grid(rows, model, transform, device, widths, sigmas, csv_path):
    """Append one CSV row per image x width x sigma x variant. Images already complete are skipped,
    so a stopped run can be restarted. Each sigma is blurred once and reused for every width
    (identical images to simulate_camera, just without repeating the full-resolution blur)."""
    per_image = len(widths) * len(sigmas) * len(VARIANTS)
    done = {}
    if csv_path.exists():
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                done[r["path"]] = done.get(r["path"], 0) + 1
    todo = [r for r in rows if done.get(r["path"], 0) != per_image]
    if any(0 < done.get(r["path"], 0) < per_image for r in todo):
        raise SystemExit(f"{csv_path} has partly written images; delete it and start again")
    print(f"{len(rows) - len(todo)} images already done, {len(todo)} to go", flush=True)

    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(FIELDS)
        start = time.time()
        for i, row in enumerate(todo, 1):
            raw = Image.open(RAW_DIR / row["path"]).convert("RGB")
            sharp_mask = mosquito_mask(to_pipeline_size(raw))
            images, meta = [], []
            for sigma in sigmas:
                blurred = blur(raw, sigma)
                for width in widths:
                    image = to_pipeline_size(resize_to_width(blurred, width))
                    mask = mosquito_mask(image)
                    images += [keep_mosquito(image, mask), keep_mosquito(image, sharp_mask)]
                    meta += [(width, sigma, "end_to_end", iou(mask, sharp_mask)), (width, sigma, "sharp_mask", 1.0)]
            scores = []
            for k in range(0, len(images), 32):
                scores += albopictus_scores(model, transform, images[k:k + 32], device)
            for (width, sigma, variant, overlap), score in zip(meta, scores):
                writer.writerow([row["path"], row["species"], row["specimen_id"], width, sigma, variant,
                                 f"{score:.4f}", f"{overlap:.3f}"])
            f.flush()
            elapsed = time.time() - start
            print(f"{i}/{len(todo)}  {elapsed / 60:.1f} min, ~{elapsed / i * (len(todo) - i) / 60:.0f} min left",
                  flush=True)


def summarize(csv_path, out_dir):
    """summary.csv + metrics.txt from predictions.csv."""
    groups = {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            key = (int(r["width"]), float(r["sigma_raw_px"]), r["variant"])
            groups.setdefault(key, []).append(r)

    rng = np.random.default_rng(0)
    summary = []
    for (width, sigma, variant), rs in sorted(groups.items(), key=lambda kv: (kv[0][2], -kv[0][0], kv[0][1])):
        correct = np.array([(float(r["p_albopictus"]) >= 0.5) == (r["species"] == "albopictus") for r in rs])
        recall = {c: correct[[r["species"] == c for r in rs]].mean() for c in CLASSES}

        specimens = {}
        for r, ok in zip(rs, correct):
            s = specimens.setdefault(r["specimen_id"], {"right": 0, "n": 0, "scores": [], "species": r["species"]})
            s["right"] += ok
            s["n"] += 1
            s["scores"].append(float(r["p_albopictus"]))
        counts = np.array([[s["right"], s["n"]] for s in specimens.values()])
        idx = rng.integers(0, len(counts), size=(N_BOOTSTRAP, len(counts)))  # resample mosquitoes
        boot = counts[idx, 0].sum(axis=1) / counts[idx, 1].sum(axis=1)
        low, high = np.percentile(boot, [2.5, 97.5])
        vote = np.mean([(np.mean(s["scores"]) >= 0.5) == (s["species"] == "albopictus") for s in specimens.values()])

        accuracy = correct.mean()
        candidate = accuracy >= TARGET and min(recall.values()) >= TARGET
        summary.append({
            "width": width, "sigma_raw_px": sigma,
            "sigma_um_est": round(sigma * ESTIMATED_FOV_MM * 1000 / 3280),
            "px_per_mm_est": round(width / ESTIMATED_FOV_MM, 1),
            "variant": variant, "n_images": len(rs), "n_mosquitoes": len(specimens),
            "accuracy": round(accuracy, 4), "ci_low": round(low, 4), "ci_high": round(high, 4),
            "recall_aegypti": round(recall["aegypti"], 4), "recall_albopictus": round(recall["albopictus"], 4),
            "mosquito_vote_accuracy": round(vote, 4),
            "mean_mask_iou": round(np.mean([float(r["mask_iou"]) for r in rs]), 3),
            "label": "confirmed" if candidate and low >= TARGET else ("candidate" if candidate else ""),
        })

    with open(out_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print("wrote", out_dir / "summary.csv")
    return summary


def save_heatmap(summary, path):
    """Rows = width, columns = sigma. Left: accuracy, right: the worse of the two class recalls.
    One sequential hue (light = low, dark = high); labels marked with symbols, not color alone."""
    widths = sorted({s["width"] for s in summary}, reverse=True)
    sigmas = sorted({s["sigma_raw_px"] for s in summary})
    lookup = {(s["variant"], s["width"], s["sigma_raw_px"]): s for s in summary}
    mark = {"confirmed": "\u2605", "candidate": "\u25cb", "": ""}

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)
    for row_axes, variant in zip(axes, VARIANTS):
        for ax, (metric, name) in zip(row_axes, [("accuracy", "accuracy"), ("worse_recall", "worse-class recall")]):
            grid = np.full((len(widths), len(sigmas)), np.nan)
            for i, w in enumerate(widths):
                for j, sg in enumerate(sigmas):
                    s = lookup.get((variant, w, sg))
                    if s:
                        grid[i, j] = s["accuracy"] if metric == "accuracy" else min(s["recall_aegypti"], s["recall_albopictus"])
            image = ax.imshow(grid, cmap="Blues", vmin=0.3, vmax=1.0, aspect="auto")
            for i, w in enumerate(widths):
                for j, sg in enumerate(sigmas):
                    s = lookup.get((variant, w, sg))
                    if s is None:
                        continue
                    text = f"{grid[i, j]:.2f}" + (" " + mark[s["label"]] if metric == "accuracy" and s["label"] else "")
                    ax.text(j, i, text, ha="center", va="center", fontsize=7.5,
                            color="white" if grid[i, j] > 0.75 else "#222222")
            ax.set_xticks(range(len(sigmas)), [f"{sg:g}" for sg in sigmas])
            ax.set_yticks(range(len(widths)), [f"{w} px" for w in widths])
            ax.set_xlabel("Gaussian sigma (raw px, at 3280 wide)")
            ax.set_ylabel("image width (same field of view)")
            ax.set_title(f"{variant}: {name}", fontsize=10)
            fig.colorbar(image, ax=ax, shrink=0.8)
    fig.suptitle("Blur x resolution, val split.  \u2605 confirmed (CI low >= 70%, both recalls >= 70%)   "
                 "\u25cb candidate (accuracy and both recalls >= 70%)", fontsize=10)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("wrote", path)


def body_centre(image):
    """(x, y) of the mosquito body in an 800x600 image: erode the mosquito until the thin legs
    and antennae are gone, then take the middle of what is left."""
    core = segment(image)[0]
    for radius in (8, 5, 3, 0):
        body = ~dilate(~core, radius) if radius else core  # erosion = dilation of the background
        if body.any():
            ys, xs = np.nonzero(body)
            return xs.mean(), ys.mean()
    return PIPELINE_SIZE[0] / 2, PIPELINE_SIZE[1] / 2


def save_blur_figure(row, sigmas, out_dir, crop=1000):
    """The blur itself, at full resolution and without masking, in a crop centred on the body."""
    raw = Image.open(RAW_DIR / row["path"]).convert("RGB")
    x, y = body_centre(to_pipeline_size(raw))
    scale = raw.width / PIPELINE_SIZE[0]
    left = int(min(max(x * scale - crop / 2, 0), raw.width - crop))
    top = int(min(max(y * scale - crop / 2, 0), raw.height - crop))
    box = (left, top, left + crop, top + crop)
    fig, axes = plt.subplots(1, len(sigmas), figsize=(2.8 * len(sigmas), 3.2), squeeze=False)
    for ax, sigma in zip(axes[0], sigmas):
        ax.imshow(blur(raw, sigma).crop(box))
        ax.set_title(f"sigma = {sigma:g} raw px\n~{sigma * ESTIMATED_FOV_MM * 1000 / 3280:.0f} um (est.)", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{row['path']} ({row['species']}): {crop}x{crop} raw-px crop at full resolution, no masking",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))  # leave room for the suptitle
    path = out_dir / f"blur_full_res_{Path(row['path']).stem}.jpg"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("wrote", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--split", default="val")
    parser.add_argument("--preview", action="store_true", help="only write preview figures")
    parser.add_argument("--n-per-class", type=int, default=2, help="preview images per species")
    parser.add_argument("--widths", type=int, nargs="+", default=DEFAULT_WIDTHS)
    parser.add_argument("--sigmas", type=float, nargs="+", help=f"default: {PREVIEW_SIGMAS} for --preview, "
                        f"{DEFAULT_SIGMAS} for the full grid")
    parser.add_argument("--summarize-only", action="store_true", help="redo summary and figures from predictions.csv")
    args = parser.parse_args()
    sigmas = args.sigmas or (PREVIEW_SIGMAS if args.preview else DEFAULT_SIGMAS)

    out_dir = Path(args.checkpoint).parent / f"blur_resolution_{args.split}"
    out_dir.mkdir(exist_ok=True)
    if args.summarize_only:
        save_heatmap(summarize(out_dir / "predictions.csv", out_dir), out_dir / "heatmap.png")
        return

    device = get_device()
    model, ckpt = load_checkpoint(args.checkpoint, device)
    transform = eval_transform(ckpt["input_size"], ckpt["mean"], ckpt["std"])
    with open(SPLITS_CSV) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]

    # Only the images this run will open have to be present. A preview uses a handful, and the
    # raw images are 4 GB, so do not demand the whole split for it.
    if args.preview:
        rng = random.Random(0)
        needed = [r for c in CLASSES for r in rng.sample([r for r in rows if r["species"] == c], args.n_per_class)]
    else:
        needed = rows
    missing = [r["path"] for r in needed if not (RAW_DIR / r["path"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of the {len(needed)} raw images this run needs are missing "
                         f"in {RAW_DIR}:\n  " + "\n  ".join(missing[:10]))

    if args.preview:
        preview(needed, model, transform, device, args.widths, sigmas, out_dir)
        return
    for name in ("albopictus19b.jpg", "aegypti33c.jpg"):  # one per species, both used in the previews
        example = next((r for r in rows if r["path"].endswith(name)), None)
        if example:
            save_blur_figure(example, [0, 2, 4, 8, 16, 24], out_dir)
    evaluate_grid(rows, model, transform, device, args.widths, sigmas, out_dir / "predictions.csv")
    save_heatmap(summarize(out_dir / "predictions.csv", out_dir), out_dir / "heatmap.png")


if __name__ == "__main__":
    main()

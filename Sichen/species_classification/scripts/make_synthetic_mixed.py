"""Build synthetic frames that hold mosquitoes AND other insects on the same background.

The problem this solves. Our detector has only ever seen one dark object on an empty bright
background, so "dark elongated thing" is almost a complete description of its target. The
obvious fix is to show it other insects, but the public sets that have them were shot on other
rigs: the flies (Ong & Ahmad 2022) are pinned museum specimens under white studio light at
224x224, while ours are mosquitoes under a Pi NoIR camera with a blue cast at 800x600. Dropping
those images in as-is teaches the detector to separate two cameras, not two insects.

So the insects are cut out and pasted onto our own backgrounds instead:

  * background plates come from Ong train images with the mosquito erased (keep_background)
  * mosquito cutouts come from other Ong train images
  * fly cutouts come from Ong & Ahmad 2022, segmented the same way (the mount pin comes along
    with the fly, which is useful -- a pin is exactly the kind of dark bar we want ignored)
  * every pasted insect, mosquito or fly, goes through the SAME paste pipeline

That last point is the one that matters. If only the flies were pasted, "has paste artefacts"
would line up perfectly with "is not a target" and the detector could learn that instead of
learning what a mosquito looks like. Pasting both makes the artefact useless as a shortcut.

Only the mosquitoes get labels. The flies appear with no label, so the detector is trained to
leave them alone -- in the same frame, same background, same lighting, same scale as a mosquito
it must find.

Fly specimens are split by individual (not by image) between train and val, so the val frames
measure whether the detector rejects flies it has never seen.

Writes into data/processed/yolo_seg/ alongside the real images:
  images/{train,val}/synth_*.jpg   labels/{train,val}/synth_*.txt
  synthetic_preview.jpg

Run scripts/make_yolo_labels.py first. Usage:
  python scripts/make_synthetic_mixed.py [--n-train 400] [--n-val 80]
"""
import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from background_test import mosquito_mask  # noqa: E402
from scripts.make_yolo_labels import CLOSE_RADIUS, POLY_EPSILON  # noqa: E402

IMAGE_DIR = ROOT / "data" / "processed" / "ong2021_800"
YOLO_DIR = ROOT / "data" / "processed" / "yolo_seg"
BOXES_CSV = YOLO_DIR / "boxes.csv"
FLY_DIR = ROOT / "data" / "external" / "ong2022_flies" / "specimens" / "Individual specimen"
PISE_DIR = (ROOT / "data" / "external" / "pise2022_vectors" / "originals" /
            "Original Images Mendeley")

# A pasted insect is scaled so its longer side lands in this range, which is where the real
# mosquito boxes sit (median 292 px, 5th-95th 169-429 in the 800 px frame).
SCALE_RANGE = (170, 430)
FEATHER = 2          # px of alpha ramp at the cutout edge, so there is no hard seam to detect
MAX_MASK_FRACTION = 0.35   # a mask bigger than this means the segmenter failed on that image
# The mask is grown by this much before the original mosquito is erased from a plate. The faint
# tips of its legs fall below the segmenter's threshold and survive erasure otherwise, and a
# half-erased mosquito sitting in a frame with no label would teach the detector to ignore
# exactly the faint legs it is supposed to find.
ERASE_EXTRA = 14


def closed_mask(image):
    m = mosquito_mask(image)
    kernel = np.ones((2 * CLOSE_RADIUS + 1,) * 2, np.uint8)
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0


def cutout(image, mask):
    """Crop image+mask to the mask's bounding box. Returns (RGB array, float alpha 0-1)."""
    ys, xs = np.nonzero(mask)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgb = np.asarray(image)[y1:y2, x1:x2]
    alpha = mask[y1:y2, x1:x2].astype(np.float32)
    if FEATHER:
        alpha = cv2.GaussianBlur(alpha, (2 * FEATHER + 1,) * 2, 0)
    return rgb, alpha


def match_colour(patch, alpha, target_rgb, target_std):
    """Give the patch the mean and spread of a real mosquito in the frame it is pasted into.

    Without this the flies keep their neutral studio colour and their green metallic sheen,
    while everything of ours carries the NoIR blue cast -- and colour alone would say which
    insect is which. Matching the standard deviation as well as the mean also pulls down the
    saturated highlights that a mean-only gain leaves behind.
    """
    weight = alpha[..., None]
    total = max(weight.sum(), 1e-6)
    mean = (patch * weight).sum(axis=(0, 1)) / total
    var = (((patch - mean) ** 2) * weight).sum(axis=(0, 1)) / total
    std = np.sqrt(np.maximum(var, 1e-6))
    # square root = move the contrast halfway to the target. Matching it exactly flattens a
    # fly until it is barely visible, which is its own kind of giveaway.
    gain = np.clip(np.sqrt(np.asarray(target_std, np.float32) / std), 0.5, 1.8)
    out = (patch.astype(np.float32) - mean) * gain + np.asarray(target_rgb, np.float32)
    return np.clip(out, 0, 255)


def paste(canvas, patch, alpha, top_left):
    y, x = top_left
    h, w = alpha.shape
    region = canvas[y:y + h, x:x + w].astype(np.float32)
    a = alpha[..., None]
    canvas[y:y + h, x:x + w] = (a * patch + (1 - a) * region).astype(np.uint8)


def random_place(canvas_shape, patch_shape, rng, taken, tries=40):
    """A position whose box does not overlap anything placed already."""
    ch, cw = canvas_shape[:2]
    ph, pw = patch_shape[:2]
    if ph >= ch or pw >= cw:
        return None
    for _ in range(tries):
        y, x = rng.randrange(0, ch - ph), rng.randrange(0, cw - pw)
        box = (x, y, x + pw, y + ph)
        if all(box[0] >= b[2] or b[0] >= box[2] or box[1] >= b[3] or b[1] >= box[3]
               for b in taken):
            return y, x, box
    return None


def transform(rgb, alpha, rng):
    """Random flip, quarter-turn and rescale, applied to the cutout and its alpha together."""
    if rng.random() < 0.5:
        rgb, alpha = rgb[:, ::-1], alpha[:, ::-1]
    if rng.random() < 0.5:
        rgb, alpha = rgb[::-1], alpha[::-1]
    turns = rng.randrange(4)
    if turns:
        rgb, alpha = np.rot90(rgb, turns), np.rot90(alpha, turns)
    target = rng.randint(*SCALE_RANGE)
    scale = target / max(rgb.shape[:2])
    size = (max(round(rgb.shape[1] * scale), 8), max(round(rgb.shape[0] * scale), 8))
    rgb = cv2.resize(np.ascontiguousarray(rgb), size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(np.ascontiguousarray(alpha), size, interpolation=cv2.INTER_AREA)
    return rgb, alpha


def polygon_label(alpha, width, height, offset):
    """YOLO polygon line for a pasted insect, from the alpha it was pasted with."""
    contours, _ = cv2.findContours((alpha > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    poly = cv2.approxPolyDP(max(contours, key=cv2.contourArea), POLY_EPSILON, True).reshape(-1, 2)
    if len(poly) < 3:
        return None
    poly = poly + np.array(offset)[::-1]          # offset is (y, x)
    flat = (poly.astype(np.float64) / [width, height]).clip(0, 1).reshape(-1)
    return "0 " + " ".join(f"{v:.6f}" for v in flat)


def load_fly_cutouts(rng):
    """Segment the flies, grouped by specimen folder so the split is by individual."""
    by_specimen = {}
    for genus_dir in sorted(p for p in FLY_DIR.iterdir() if p.is_dir()):
        for specimen_dir in sorted(p for p in genus_dir.iterdir() if p.is_dir()):
            images = sorted(specimen_dir.glob("*.jpg"))
            rng.shuffle(images)
            cutouts = []
            for path in images[:12]:               # a dozen views per specimen is plenty
                image = Image.open(path).convert("RGB")
                # upscale: the released files are 224 px, we need ~170-430 px insects
                image = image.resize((448, 448), Image.LANCZOS)
                mask = closed_mask(image)
                if not mask.any() or mask.mean() > MAX_MASK_FRACTION:
                    continue
                cutouts.append(cutout(image, mask))
            if cutouts:
                by_specimen[f"{genus_dir.name}/{specimen_dir.name}"] = cutouts
    return by_specimen


def load_pise_cutouts(rng):
    """Culex quinquefasciatus and Anopheles stephensi from Pise et al. 2022, split by image.

    These are mosquitoes, so they are pasted WITH a label: the detector should learn that a
    mosquito is still a mosquito when it is not one of our two Aedes species. Only 44 real
    photos exist (the "2640 images" advertised for that dataset are augmented copies of them).

    Caveat recorded on purpose: the dataset does not publish specimen identities, only
    species_N.jpg filenames over 22 specimens, so this splits by image and two photos of one
    specimen can land on both sides. For a one-class detector that is a small risk; it would
    not be acceptable for a species classifier.
    """
    by_split = {"train": [], "val": []}
    if not PISE_DIR.exists():
        return by_split
    for species_dir in sorted(p for p in PISE_DIR.iterdir() if p.is_dir()):
        images = sorted(species_dir.glob("*.jpg"))
        for i, path in enumerate(images):
            image = Image.open(path).convert("RGB")
            scale = 800 / max(image.size)
            image = image.resize((round(image.width * scale), round(image.height * scale)),
                                 Image.LANCZOS)
            mask = closed_mask(image)
            # the segmenter fails outright on a few of these (textured cloth read as "dark"),
            # which shows up as a mask covering most of the frame
            if not mask.any() or mask.mean() > MAX_MASK_FRACTION or mask.mean() < 0.002:
                continue
            by_split["train" if i % 10 < 7 else "val"].append(cutout(image, mask))
    return by_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train", type=int, default=400)
    parser.add_argument("--n-val", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pise", action="store_true",
                        help="use only Ong mosquitoes as the labelled insects")
    args = parser.parse_args()
    rng = random.Random(args.seed)

    if not FLY_DIR.exists():
        raise SystemExit(f"{FLY_DIR} missing -- download the flies dataset first")

    with open(BOXES_CSV) as f:
        rows = list(csv.DictReader(f))
    by_split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val")}

    print("segmenting flies...", flush=True)
    flies = load_fly_cutouts(rng)
    names = sorted(flies)
    rng.shuffle(names)
    # 3 of the 5 specimens per genus to train, 2 to val -- split by individual, not by image
    fly_split = {"train": [], "val": []}
    per_genus = {}
    for name in sorted(names):
        genus = name.split("/")[0]
        per_genus.setdefault(genus, []).append(name)
    for genus, members in per_genus.items():
        for i, name in enumerate(members):
            fly_split["train" if i < 3 else "val"].extend(flies[name])
    print(f"{len(flies)} fly specimens -> {len(fly_split['train'])} train cutouts, "
          f"{len(fly_split['val'])} val cutouts")

    pise = {"train": [], "val": []}
    if not args.no_pise:
        print("segmenting Pise vectors (Culex / Anopheles / Aedes)...", flush=True)
        pise = load_pise_cutouts(rng)
        print(f"pise usable cutouts -> {len(pise['train'])} train, {len(pise['val'])} val")

    previews = []
    for split, count in (("train", args.n_train), ("val", args.n_val)):
        made = 0
        for i in range(count):
            source = rng.choice(by_split[split])
            image = Image.open(IMAGE_DIR / source["path"]).convert("RGB")
            mask = closed_mask(image)
            wide = cv2.dilate(mask.astype(np.uint8),
                              np.ones((2 * ERASE_EXTRA + 1,) * 2, np.uint8))
            # cv2.inpaint grows the fill inward from the hole's edge. background_test's own
            # keep_background blurs the surrounding pixels instead, and once the hole is wider
            # than the blur reaches, the middle of it gets no weight and comes out black.
            plate = cv2.inpaint(np.asarray(image)[:, :, ::-1].copy(), wide, 8,
                                cv2.INPAINT_TELEA)[:, :, ::-1].copy()
            height, width = plate.shape[:2]
            # colour of a real mosquito in this frame: what pasted insects are matched to
            pixels = np.asarray(image)[mask] if mask.any() else None
            target_rgb = pixels.mean(axis=0) if pixels is not None else np.array([90.] * 3)
            target_std = pixels.std(axis=0) if pixels is not None else np.array([30.] * 3)

            taken, lines = [], []
            for _ in range(rng.randint(1, 2)):                       # mosquitoes, labelled
                # one in three is a Culex / Anopheles from Pise, so "mosquito" does not come
                # to mean "one of the two Aedes species in Ong"
                if pise[split] and rng.random() < 0.34:
                    source_cut = rng.choice(pise[split])
                else:
                    donor = rng.choice(by_split[split])
                    donor_image = Image.open(IMAGE_DIR / donor["path"]).convert("RGB")
                    donor_mask = closed_mask(donor_image)
                    if not donor_mask.any():
                        continue
                    source_cut = cutout(donor_image, donor_mask)
                rgb, alpha = transform(*source_cut, rng)
                spot = random_place(plate.shape, alpha.shape, rng, taken)
                if spot is None:
                    continue
                y, x, box = spot
                paste(plate, match_colour(rgb, alpha, target_rgb, target_std), alpha, (y, x))
                taken.append(box)
                line = polygon_label(alpha, width, height, (y, x))
                if line:
                    lines.append(line)
            if not lines:
                continue
            for _ in range(rng.randint(1, 2)):                       # flies, NOT labelled
                rgb, alpha = transform(*rng.choice(fly_split[split]), rng)
                spot = random_place(plate.shape, alpha.shape, rng, taken)
                if spot is None:
                    continue
                y, x, box = spot
                paste(plate, match_colour(rgb, alpha, target_rgb, target_std), alpha, (y, x))
                taken.append(box)

            name = f"synth_{split}_{i:04d}"
            Image.fromarray(plate).save(YOLO_DIR / "images" / split / f"{name}.jpg", quality=92)
            (YOLO_DIR / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n")
            made += 1
            if len(previews) < 6 and split == "train" and i % max(count // 6, 1) == 0:
                previews.append(cv2.resize(plate, (400, 300)))
        print(f"{split}: wrote {made} synthetic frames")

    if previews:
        per_row = 3 if len(previews) > 3 else len(previews)
        chunks = [previews[i:i + per_row] for i in range(0, len(previews), per_row)]
        chunks = [c for c in chunks if len(c) == per_row]
        Image.fromarray(np.vstack([np.hstack(c) for c in chunks])).save(
            YOLO_DIR / "synthetic_preview.jpg", quality=92)
        print(f"preview -> {YOLO_DIR / 'synthetic_preview.jpg'}")


if __name__ == "__main__":
    main()

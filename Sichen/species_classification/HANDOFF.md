# Windows ↔ Mac handoff

Notes passed between the two machines (and the Claude Code sessions on them) through git.
The Mac has the raw images (`data/raw/`); the Windows laptop has the GPU and the trained models (`runs/`).
Neither folder is in git.

## How to use
1. `git pull` before reading this file.
2. Add a request under **Open requests** (newest at the top). Say which machine it is for, what to do, and where the result should go.
3. When a request is done, move it to **Done** with the date and a one-line result.
4. Commit and push. Large files (images, `best.pt`) never go through git: copy them by USB / cloud drive and say here where they are.
5. **Public repo**: never write tokens, passwords or personal details in this file.

## Open requests

### 2026-12-06 · Windows → Mac: run the blur / resolution test on the Mac
**Goal.** First estimate of how much blur and how little resolution the species pipeline tolerates
while still meeting the SR-5 target (70 % species accuracy), i.e. whether a lower-resolution camera
could work. Simulation on public data only: the device numbers must be measured and reported separately later.

**Getting the model.** The user uploads `runs/20261110_160414/best.pt` (94,348,909 bytes) to a cloud
drive; put it at the same path on the Mac and check it before use:
`shasum -a 256 runs/20261110_160414/best.pt` →
`c6b02f7e037a6a2ba480d2053382dd7d32efb05353d108f9d60b0ad98d5957a6`.

**⚠️ Which pipeline this tests.** `20261110_160414` is the OLD whole-image model (800×600 → mask →
512×384). Since 2026-12-01 the pipeline is detector → crop from the raw image → classifier, and the
crop keeps far more pixels (median crop 1,744 raw px → 384), so camera resolution matters much more
there. Results from the old model are a path check and an old-pipeline reference, **not** the basis
for choosing a camera. Hence two phases:
- **Phase 1 (now)**: preview + full run with the old model, as specified below.
- **Phase 2 (when the crop classifier from `compare_backbones.py` and the 50-epoch detector exist)**:
  same degradations, but the pipeline after `simulate_camera` is detector → crop → classifier. This
  is the result that answers the camera question. Keep `simulate_camera` shared so both phases use
  identical degraded images.

**Simulation (already in `blur_resolution_test.py`).** raw 3280×2464 → Gaussian blur σ (in RAW
pixels, blur added on top of the raw image's own) → BICUBIC resize to width W, 4:3 kept, same field
of view → normal pipeline. Blur before resizing because optics blur before the sensor samples.

**Grid.**
- W: 3280, 1920, 1280, 800, 640, 480, 320 (label the 1920 one "1920 px wide"; keep 1920 and 1280 even
  if they look the same as 3280 — the segment step may still differ).
- σ (raw px): 0, 1, 2, 3, 4, 6, 8, 12, 16, 24.
- Keep σ in raw px as the primary unit. Any px/mm or µm-on-object value is an **estimate**
  (Ong field of view ≈ 30 mm, `ESTIMATED_FOV_MM`) and must be labelled as such.
- Later, camera choice is discussed as image width (px) ÷ field-of-view width (mm) once the device's
  cameras are known.

**Two variants per condition (one variable at a time).**
1. End-to-end: segment the degraded image, then classify.
2. Sharp mask: reuse the mask from the σ=0, W=3280 image on the degraded image. Every condition ends
   at 800×600 with the same field of view, so the mask maps over directly. The gap between 1 and 2 is
   then mostly due to segmentation. Also record mask IoU vs the sharp mask.

**Data and statistics.**
- `val` only (45 mosquitoes, 180 images). **Do not touch `test`.**
- Per condition: image accuracy, per-class recall (so one species can't hide behind the total),
  per-mosquito accuracy, and a 95 % CI from a bootstrap that resamples **mosquitoes** (all 4 images
  of one specimen together).
- Two labels, kept separate: **candidate** = point estimate ≥ 70 %; **confirmed** = 95 % CI lower bound
  also ≥ 70 %. E.g. 76 % with the CI crossing 70 % means "worth checking with real photos", not "meets target".
- Sanity check: σ=0, W=3280 should land near the model's val accuracy (0.972); the raw → 800 path
  differs slightly from training (`resize_images.py` uses JPEG draft decoding), so not exactly.

**Order.**
1. `--preview` first and look at the figures (masks, legs, scores) before the full run.
2. Then add the full evaluation to `blur_resolution_test.py`, in small steps.
3. Outputs into `runs/20261110_160414/blur_resolution_val/`: a CSV with one row per image × condition
   × variant, a summary CSV, and accuracy heat maps (W × σ) for both variants with candidate /
   confirmed marked. Copy the curated results into `results/` (no images, no `best.pt`).

**Performance note.** `background_test.py` picks `DEVICE` = cuda or cpu, never mps, so segmentation
runs on the Mac CPU (cv2 fast path where available). Time the preview before starting the full grid
(180 images × 70 conditions); cache each degraded 800×600 image's mask per condition rather than redoing work.

**Real-defocus follow-up (needs the device, not part of this request).** The device already looks sharp
at ±4 mm and clearly blurry at ±8 mm, so shoot the near side and far side at 6 mm first. At each offset
photograph a slanted edge and measure the 10–90 % edge width; compare simulated and real images at the
same output size; confirm with real mosquitoes near the limit. Final report: the minimum usable pixel
density (simulation) and the near/far range actually verified on the device.

## Done

### 2026-12-06 · Mac → Windows question: where to run the full test? — answered
Run it on the Mac (no USB stick available; 94 MB of model is easier to move than 726 MB of images).
See the open request above.

### 2026-12-06 · export the raw val images — done on the Mac
Two zips are in `Sichen/species_classification/` on the **Mac** (gitignored, copy by USB / cloud drive):

| file | size | contents |
|---|---|---|
| `val_raw_preview.zip` | 44 MB | the 11 images `--preview` can ask for (`--n-per-class` 1 to 4) |
| `val_raw.zip` | 726 MB | all 180 raw val images, for the full evaluation later |

Unzip either one inside `Sichen/species_classification` — both keep the
`data/raw/ong2021/<species>_0[_testing]/...` paths, so they merge.

Two things came out of doing it:

- **The `awk` command in the original request selects nothing.** `data/splits.csv` has CRLF line
  endings, so `$4` is `val\r`, never `val` (Python's csv reader strips it, which is why no training
  script ever noticed). Working version:
  ```bash
  tr -d '\r' < data/splits.csv | awk -F, '$4=="val"{print "data/raw/ong2021/"$1}' | zip val_raw.zip -@
  ```
- **`blur_resolution_test.py` demanded all 180 raw images even for `--preview`**, which opens 4.
  It now checks only the images the run will actually open, so the 44 MB zip is enough for previews.
  Smoke-tested on the Mac with the old Nov-4 checkpoint: the path runs and the figures come out.
  Those scores mean nothing (that checkpoint is a smoke-test model), but the mask IoU does not depend
  on the model, and it falls to 0.81 at sigma 8 - the segmenter starts losing legs before the
  classifier is even reached. Worth watching in the real run.

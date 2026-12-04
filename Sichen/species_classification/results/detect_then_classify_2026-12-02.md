# Detect-then-classify pipeline — build notes and first results

2026-12-02. Follows the advisor meeting of 2026-12-01 (`Sichen/notes/advisor_meeting_2026-12-01.md`),
which recommended replacing whole-image classification with YOLO segmentation → crop → classifier,
and replacing ResNet-50 with a newer backbone.

Everything below is on the Ong et al. 2021 dataset and on **val only**. The test split is still
untouched.

## Why crop at all

A classifier resizes whatever it is given down to its input size. Feeding it the whole frame
spends almost all of those pixels on empty background:

| | mosquito's long axis reaching the network |
|---|---|
| whole 800×600 image → 512×384 input | 214 px (median) |
| crop from the 3280×2464 original → 384×384 input | 310 px, fixed by construction, from original pixels |

That is **1.45× linear, 2.1× the pixels** on the median mosquito — real but modest, because in
this dataset the mosquito already fills about half the frame. The gain scales with how small the
mosquito is in the frame: at 1/8 of the frame width the whole-image path leaves ~79 px and the
species markings are gone, while the crop path still delivers 310 px. That is the case our own
device will be in, with several mosquitoes in one wide frame.

The median crop is **1,744 source pixels** on a side (5th–95th percentile 961–2,461), downsampled
to 384. No crop had to be upscaled, so the 384 px input is filled entirely with real detail.
Visually, the abdominal and tarsal banding is now countable by eye; at the old scale it was not.

## 1. Labels without hand-annotation (`scripts/make_yolo_labels.py`)

The existing threshold segmenter (`background_test.segment`) produced the masks, which became
YOLO polygon labels for all 1,200 images. One class, `mosquito` — species is the classifier's
job, and a species-agnostic detector keeps working when Culex / Anopheles specimens arrive.

**Problem found and fixed.** The pale bands on the legs are not dark enough to pass the
segmenter's weak threshold, so each leg came out as a row of dashes. `findContours` then treated
every dash as its own contour and the largest one was the body alone — its box missed most of
the legs. A morphological closing before contour extraction reconnects them:

| closing radius | contours/image | box IoU with true extent | mask area |
|---|---|---|---|
| 0 | 7.9 | 0.767 | 1.00× |
| 4 | 2.9 | 0.914 | 1.06× |
| **8 (chosen)** | **1.8** | **0.943** | **1.17×** |
| 12 | 1.6 | 0.953 | 1.29× |
| 16 | 1.5 | 0.959 | 1.39× |

Radius 8 is the knee; larger radii start bridging parts that are genuinely separate. Across the
full set this cut fragmented masks from 367 images to 9, and the median mask area falling outside
the polygon box from 65 px to 0.

Side effect worth noting: the closing puts the pale leg bands back inside the mask. Leg and
abdominal banding is one of the features that separates the two species, and the current
production model (`20261110_160414`) masks them out. Whether that costs accuracy is untested —
it is one hypothesis for why the masked model sits at 0.972 rather than higher.

## 2. Segmentation speed (`background_test.py`)

`largest_component` was a pure-Python BFS over every pixel and `fill_holes` dilated one pixel per
iteration, needing hundreds of rounds to cross an 800 px image. Both have exact equivalents in
OpenCV connected components. Added as a fast path with the original kept as a fallback, because
the Windows conda environment has no OpenCV.

Verified pixel-identical on a random sample of 5 images; **~600× faster** (9.3 s → 0.015 s per
image). `scripts/make_masked_images.py` drops from minutes to seconds as a result.

## 3. Detector (`scripts/train_detector.py`)

`yolo11n-seg`, one class, 800 px input, mosaic off, mild colour jitter. A 3-epoch smoke run on
the Mac (MPS, 288 s/epoch):

| epoch | box mAP50 | mask mAP50 | mask mAP50-95 |
|---|---|---|---|
| 1 | 0.797 | 0.881 | 0.566 |
| 2 | 0.966 | 0.973 | 0.672 |
| 3 | 0.985 | 0.987 | 0.741 |

In-domain the task is easy, as expected: one dark insect on a bright, empty background.

## 3b. Other species and other insects, added synthetically

Both public sets that have what we lack were shot on other rigs, so mixing their frames in
would teach the detector to separate two cameras rather than two insects. The insects were cut
out and pasted onto our own backgrounds instead.

| source | content | licence | usable |
|---|---|---|---|
| [Ong & Ahmad 2022](https://doi.org/10.6084/m9.figshare.19607193.v2) | 5 fly genera, 25 specimens, 224x224, pinned, studio light | CC BY 4.0 | 300 cutouts |
| [Pise et al. 2022](https://data.mendeley.com/datasets/88s6fvgg2p/4) | Culex / Anopheles / Aedes, 44 real photos, 3000x4000, white cloth | CC BY | 22 cutouts |

Each synthetic frame is an Ong train image with its mosquito erased (`cv2.inpaint` over a mask
grown by 14 px, so no half-erased legs survive to be taught as background), then:

- 1-2 **labelled** mosquitoes, a third of them Culex / Anopheles from Pise, so "mosquito" does
  not come to mean "one of Ong's two Aedes species"
- 1-2 **unlabelled** flies, so the detector must leave them alone in the same frame, same
  background, same lighting and same scale as a mosquito it has to find

Both are pasted through the same pipeline on purpose. If only the flies were pasted, "has paste
artefacts" would line up exactly with "is not a target" and the detector could learn that
instead. Cutouts are colour-matched to the mosquito pixels of the frame they land in (mean
fully, standard deviation halfway — matching it exactly flattens a fly until it is invisible).
Fly specimens are split by individual: 3 of 5 per genus to train, 2 to val.

### Result: 3 epochs each, same val

| model | val subset | P | R | box mAP50 | mask mAP50 |
|---|---|---|---|---|---|
| baseline | real Ong (180) | 0.949 | 0.978 | 0.985 | 0.987 |
| baseline | synthetic (80) | 0.700 | 0.812 | 0.755 | 0.750 |
| with synthetic | real Ong (180) | 0.964 | 0.983 | **0.985** | 0.985 |
| with synthetic | synthetic (80) | 0.940 | 0.928 | **0.982** | 0.974 |

Unchanged on the original task, much better on frames containing insects it must ignore.

Counted per object over the same 80 synthetic val frames at conf 0.25: **67 → 10** false
detections and 4 → 2 missed mosquitoes.

### Is that just the generator's fingerprint?

The synthetic val frames come from the same generator as the synthetic training frames, so some
of the gain could be style adaptation rather than learning what a fly is. Checked on RAW fly
photos — no paste artefacts, held-out specimens, a domain neither model trained on:

| model | frames with a false detection | false boxes |
|---|---|---|
| baseline | 172/200 (86.0%) | 288 |
| with synthetic | 111/200 (55.5%) | 163 |

So the effect is real, not only a fingerprint. It is also only partial: the detector still calls
a fly a mosquito on more than half of those frames. That is a harsh out-of-domain test (white
studio background), and it is not evidence about how it would do on flies shot on our own rig.

### Caveats

- 3 epochs each. The synthetic run also saw 48% more images per epoch (1240 vs 840), so it got
  more gradient updates; the identical real-val scores suggest that is not where the gain came
  from, but it is not controlled for.
- Only 22 of Pise's 44 photos survive segmentation, and most of the failures are Culex — the
  mosquito fills more of the frame than the background-estimation blur spans, so the "local
  background" is dragged dark and nothing is found. Rescaling recovered only 2 more. Culex is
  the species that matters most for the trap (most of a Florida catch is not Aedes), so these
  22 cutouts are thin. Hand-segmenting the other 20 would be the fix.
- Pise is split by image, not by specimen: the dataset publishes no specimen identities over its
  22 individuals, so two photos of one specimen can land on both sides. Acceptable risk for a
  one-class detector, NOT acceptable for a species classifier.

## 4. Crops (`scripts/make_crops.py`)

Two variants of all 1,200 images, cut from the full-size originals and resized to 384×384 square:

- `data/processed/ong2021_crops` — 43 MB, background still visible inside the box
- `data/processed/ong2021_crops_masked` — 20 MB, background painted with `FILL_COLOR`

Box margin 12% of the longer side, which covers the 90th-percentile detached leg tip. Boxes come
from the weak labels by default so no detector error enters the classifier comparison;
`--from-detector <weights>` switches to the detector's own predictions, which is what the device
pipeline will do.

Both variants exist so the next experiment can answer a question we cannot answer by reasoning:
cropping already removes most of the background that leaks the species, so masking may no longer
be necessary — and masking also throws away context and (before the closing fix) the leg banding.

## 5. Backbone comparison — set up, not yet run

`train.py` now takes `--arch` (`resnet50`, `efficientnet_v2_s`, `convnext_tiny`), `--input-size`
and `--tag`; `load_checkpoint` rebuilds whatever architecture the checkpoint records, so
`evaluate.py` and `predict.py` work unchanged. `scripts/compare_backbones.py` runs the six
combinations with identical seed, schedule, learning rates, batch size and augmentation.

Note on the models: the advisor suggested ConvNeXt-Nano, which is a `timm` model. torchvision's
smallest ConvNeXt is `convnext_tiny` (27.8 M parameters), used here; `timm` can be added if a
smaller one is needed for the Pi.

Caveat to carry into the results: identical hyperparameters are what makes the comparison fair,
but they are not necessarily the best ones for each architecture — ConvNeXt is usually fine-tuned
with a lower learning rate. A win here means "better under our settings", not "better in general".

**Must run on the Windows RTX 4070.** On the Mac, one head-only epoch took 161 s, so the six runs
would take 6–8 hours.

## Figures

`figures_2026-12-02/` holds presentation-ready versions of everything above (pipeline diagram,
resolution comparison, the leg-closing fix, weak labels, detector predictions, how a synthetic
frame is built, the synthetic gallery with its defects visible, the detector A/B, and the raw-fly
probe). `slides_outline_2026-12-02.md` is the Chinese slide outline that uses them.

## Reproducing

```
python scripts/make_yolo_labels.py                 # ~1.5 min, needs OpenCV
python scripts/make_crops.py                       # needs data/raw/ong2021 (Mac only, 4.8 GB)
python scripts/train_detector.py --epochs 50       # GPU
python scripts/compare_backbones.py                # GPU, six runs
python scripts/detect_on_photo.py <weights> <photo> --trim-dark
```

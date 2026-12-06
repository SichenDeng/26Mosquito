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

### 2026-12-06 · Mac → Windows: move `best.pt` here instead, for the full run?
- The preview is covered (see Done below), but the **full** blur/resolution test needs all 180 raw
  val images: 726 MB to move west. The model is 94 MB moving east.
- So for the full run it is cheaper to copy `runs/20261110_160414/best.pt` to the Mac and run it
  there, where the raw images already live. Windows keeps the GPU work (`compare_backbones.py`,
  the 50-epoch detector); this test is small enough for MPS.
- Decide before doing the 726 MB transfer. If Windows should run it anyway, `val_raw.zip` is ready.

## Done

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

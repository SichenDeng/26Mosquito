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

### 2026-12-06 · Windows → Mac: export the raw val images
- **Why**: the blur / resolution test (`blur_resolution_test.py`) has to blur the full-resolution
  3280×2464 images, which only exist on the Mac. Windows has the model (`runs/20261110_160414/best.pt`).
- **Do on the Mac**, in `Sichen/species_classification`:
  ```bash
  awk -F, '$4=="val"{print "data/raw/ong2021/"$1}' data/splits.csv | zip val_raw.zip -@
  ```
  180 images, about 0.7 GB. The zip keeps the `data/raw/ong2021/<species>_0[_testing]/...` paths.
- **Deliver**: copy `val_raw.zip` to the Windows laptop (USB / cloud drive, not git) and write here where it is.
  On Windows it is unzipped inside `Sichen/species_classification`.
- **Alternative**: put a Kaggle token on Windows (`%USERPROFILE%\.kaggle\access_token`) and run
  `python scripts\download_ong2021.py --split val` there instead.

## Done
_(nothing yet)_

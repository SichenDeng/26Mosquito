# Blur × resolution tolerance (2026-12-08)

Simulation on public data (Ong 2021 val split, 180 images / 45 mosquitoes; test untouched) with the
OLD whole-image model `runs/20261110_160414`. Script: `blur_resolution_test.py`.

**Method.** Raw 3280×2464 image → Gaussian blur σ (raw px) → resize to width W (4:3, same field of
view) → normal pipeline (800×600 → segment → mask → classifier). Two variants: `end_to_end` (segment
the degraded image) and `sharp_mask` (reuse the sharp image's mask). 95 % CI by bootstrapping
mosquitoes. A condition is *confirmed* when the CI lower bound ≥ 70 % and both class recalls ≥ 70 %.

## Results
- **Resolution floor** (end_to_end): σ ≤ 2 → 240 px wide (≈ 27 px thorax); σ = 3–4 → 320 px wide
  (≈ 36 px thorax, ≈ 11 px/mm est.). Below that, *albopictus* recall collapses (called *aegypti*).
- **Blur matters more than resolution**: σ = 6 raw px (≈ 55 µm est.) only just passes at full width;
  σ ≥ 8 (≈ 73 µm) fails at every width. Accuracy can stay ≥ 70 % while *albopictus* recall is at
  chance, which is why the recall condition is part of the pass rule.
- σ = 1 and 3 show 320 as their floor only because the low-width extension was run for σ 0/2/4/8.
- Thorax length is the main-axis length of the mosquito after eroding legs, wings and abdomen
  (`thorax_length.csv`); median 374 raw px. Its mm value (~3.4 mm with the 30 mm FOV estimate) looks
  too large for a thorax, so mm / µm values are rough; px values are measured.

## Camera implications (see `camera_resolution_floor.html`, shared with the camera teammate)
- 4K not needed; target ≥ 25 px/mm (2× the floor); keep defocus within ≈ 0.1 mm edge width (10–90 %).
- Chamber 2 × 3.44 in, 0.7 in deep, mosquitoes anywhere in the depth → ±8.9 mm from mid focus.
  DOF ≈ 2 × 0.15 mm × N × (1+m)/m must be ≥ 17.8 mm.
- Candidates: ELP IMX577 USB + 5–50 mm CS varifocal with manual iris (FOV ≈ 92 × 69 mm, ≈ 42 px/mm,
  F5.6 → works on paper) vs ELP IMX317 4K + fixed 3.6 mm (fixed aperture, ≈ 22 px/mm max with enough
  DOF → not enough). Open risk for the IMX577 option: the lens's minimum focus distance (needs
  ≈ 8–10 cm at 5 mm); fallback is a C-mount machine-vision lens with an iris.

## Limits
Old whole-image model (the crop pipeline must be re-measured, may need more pixels); public lab
photos, not device photos; Gaussian blur is not real defocus (next: slanted edge + mosquitoes at
±6 / ±8 mm on the device).

# Standard plots

Made by `spectrotation measure` / `calibrate` (functions in `spectrotation/plots.py`). PNG, 300 dpi, degrees
everywhere. Colours: navy for results, grey for totals, red for flagged photos, the encoder, and the targets.

| Plot | One photo | Several photos | Needs |
|---|---|---|---|
| m1 single-image result | ✓ | with `--all-m1`, one per photo | targets |
| m2 per-photo angles vs chord | | ✓ | |
| m3 rotations w.r.t. the first setting | | ✓ | settings |
| m4 measured − encoder | | ✓ | `--encoder` (comparison only) |
| m6 error budgets | ✓ (absolute) | ✓ (absolute + each rotation) | |
| m7 calibration | at calibration | at calibration | board photos |

### m1: single-image result (`m1_single_photo_<photo>.png`)
Did this photo work, and what does it say?
- **(a)** The photo re-projected face-on onto the screen, on axes along and across the spectrum (so a rolled
  camera still gives a level view): distance from the 0th order (m) vs across (mm), with the spot centroids (circles), the model (blue curve), the 0th order (×, not used in the fit) and the
  targets with their chord (red).
- **(b)** Model − centroid per order, along and across the spectrum (mm). A few mm is normal; a trend or a jump means a
  misnumbered order or a bad fit.
- **(c)** The result: grid angle vs the chord with its fit and geometry errors, grid-to-screen distance, target
  separation, saturated spots, orders used, fit rms, flags.

### m2: per-photo angles vs chord (`m2_photo_angles.png`)
Every photo grouped by setting: the combined (multiple-image) value filled, the single-image value open, flagged photos
in red. The dashed line is the setting mean, labelled with its value ± total error.

### m3: rotations (`m3_rotations.png`)
Top: each setting's rotation w.r.t. the first, with its total error and value label; individual photos as open circles
(flagged in red). Bottom: photo − setting mean; off-scale points as edge markers. With `--encoder`, a red line and value
per setting (minus the encoder difference, since the rotator's + is our −).

### m4: measured − encoder (`m4_measured_minus_encoder.png`)
Every pair of settings with its error. Only N − 1 of the pairs are independent.

### m6: error budgets (`m6_budget_<setting>.png`, `m6_budget_absolute.png`)
One per result, largest term first, total as the grey bar on top. The terms are described in `method.md` (section 5
for rotations, section 3 for the absolute angle).

### m7: calibration (`<calibration>.png`, next to the calibration JSON)
(a) The ChArUco boards found, with corner counts (boards not used in grey). (b) The fitted geometry: focal length,
camera and beam yaw vs the screen, camera-to-screen and grid-to-screen distances, grid vertical tilt, λ/d, and the
board reprojection rms.

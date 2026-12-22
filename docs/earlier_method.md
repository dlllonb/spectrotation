# The earlier method (12-10): grid angle vs a chord

Kept for reference; the site method is in the [README](../README.md) and [method.md](method.md). The commands
`spectrotation calibrate` and `spectrotation measure` still work. A worked example with every output:
[`examples/earlier_1210/`](../examples/earlier_1210/README.md); its standard plots: [earlier_plots.md](earlier_plots.md).

## Using it
### What you need
1. **Calibration photos:** ChArUco boards (11 × 8, 20 mm squares, 15 mm markers, DICT_5X5_1000; see
   `calibrate.BoardSpec`) on the screen, seen by the camera from the position it will stay in, plus one photo of the
   spectrum (the reference). The camera must not move between calibration and measurement.
2. **Spectrum photos:** the laser spectrum on the screen with both targets visible. Keep the exposure low enough that
   most spots are not saturated (a flag is raised above 75%).
3. **Targets:** the two reference points, as full-frame pixel positions per photo (`targets.json`).
4. For several photos: which grid setting each photo belongs to (`settings.csv`). Optional, comparison only: encoder
   readings per setting (`encoder.csv`).

Without ChArUco boards, a screen plane known another way (FARO, or another target bundle) can be used:
`calibrate.from_plane(reference_photo, f_px=..., plane_point_mm=..., plane_normal=...)` (camera frame, mm).

File formats (examples for the 12-10 data in [`examples/earlier_1210/`](../examples/earlier_1210/README.md)):
```
targets.json   {"IMG_7588": [[xA, yA], [xB, yB]], ..., "*": [[...], [...]], "depth_mm": 0}
               "*" applies to photos not listed; depth_mm: targets' distance in front of the screen (one or two numbers)
settings.csv   photo,setting          e.g.  IMG_7581,Set 1   (first setting = zero of the rotations)
encoder.csv    setting,value_deg      e.g.  Set 1,165.6812   (never used in the analysis)
```

### Quickstart
```
spectrotation calibrate boards/*.JPG --reference ref.JPG --f-px 8800 --screen-offset-mm 60 -o calibration.json
spectrotation measure calibration.json photo.JPG --targets targets.json -o out_single/
spectrotation measure calibration.json photos/*.JPG --targets targets.json --settings settings.csv \
    [--encoder encoder.csv] [--all-m1] -o out/
```
`--f-px` is the focal length in pixels (focal length / pixel pitch; 50 mm on a 6240 px wide, 35.9 mm sensor gives
8700; the 12-10 calibration used 8800). `--screen-offset-mm` is how far the screen surface is in front of the boards.

The same from Python:
```python
from spectrotation import calibrate, single, multi
from spectrotation.reference import Targets

cal, report = calibrate.calibrate(board_photos, "ref.JPG", f_px=8800, screen_offset_mm=60)
r = single.measure("photo.JPG", Targets.from_pixels((xA, yA), (xB, yB)), cal)
print(r.theta_deg, r.stat_err_deg, r.flags)
res = multi.measure(paths, {"IMG_7581": "Set 1", ...}, targets, cal)
print(res.settings["Set 2"]["rotation"], res.settings["Set 2"]["rotation_err"])
```

### Outputs
| Output | Meaning | Compare to |
|---|---|---|
| `theta` (per photo, per setting) | angle of the grating vector (⊥ wires) vs the chord, both in the grid plane; deg; + = clockwise seen from the laser; 0 = wires ⊥ chord | the FARO / wall frame directly; an encoder after a one-time zero offset E0 = encoder + theta |
| `rotation` (setting vs the first setting) | difference of theta, from the multiple-image comparison | the encoder difference, sign flipped (the rotator's + is our −) |

Files written by `measure`:

| File | Contents |
|---|---|
| `results.json` | everything: per photo, per setting, error budgets, fitted geometry, notes |
| `photos.csv` | per photo: setting, combined and single-image angles, cross-check, lit, flags |
| `settings.csv` | per setting: photos used, angle ± error, rotation ± error |
| `m1_single_photo_*.png` | the spectrum on the screen with spots, model and targets; residuals; result |
| `m2_photo_angles.png` | every photo's angle, single and multiple images, flagged photos in red |
| `m3_rotations.png` | rotations w.r.t. the first setting (with the encoder if given) |
| `m4_measured_minus_encoder.png` | only with `--encoder` |
| `m6_budget_*.png` | error budget of each rotation, and of the absolute angle |

#### Errors
- **Rotations:** photo-to-photo scatter, flagged photos in vs out, centroid method, order selection, left vs right
  orders, camera registration, lighting, image-to-grid conversion. The 3-D geometry errors largely cancel.
- **Absolute angle:** statistical, plus the geometry budget (screen-plane orientation, grid tilt, target depths, focal
  length, beam pitch, lens). The screen-plane orientation is the largest term while it comes from the boards; measuring
  the screen with the FARO would remove most of it.

#### Flags
A flagged photo is reported but left out of the setting means (if a setting has no unflagged photo, all its photos are
used and a note says so).

| Flag | Meaning |
|---|---|
| fit did not converge / fewer than 15 orders / fit rms > 3 px | the single-photo fit is not trustworthy |
| more than 75% of spots saturated | lower the exposure |
| re-saved at lower resolution | the file is not the camera original |
| weak spectrum compared with the other photos | fewer outer orders or much less light than the session median |
| single and multiple-image values disagree | the single-image angle is > 3σ from the combined one |
| too few outer orders to compare with the reference | fewer than 4 of the fixed outer orders; the single-image value is used |

### Limitations
- The screen orientation comes from the boards (they disagree by 1.5–3° on the 12-10 data) and the screen is assumed
  parallel to them; this dominates the absolute error (~0.03°). Rotations are not affected.
- The grid's horizontal tilt cannot be measured from the spectrum; it enters as a ±2° systematic.
- Targets are given as pixels by hand; there is no automatic target detection or FARO input yet.
- The camera must stay fixed: registration corrects only small camera rotations between photos.

## Method

A laser passes through the wire grid, which acts as a diffraction grating (period d, wavelength λ). The orders m land
on a screen as a row of spots. The row lies perpendicular to the wires, so its direction carries the grid angle. The
camera photographs the screen from a fixed position.

### 1. Calibration (`calibrate.py`)
- ChArUco boards on the screen are found anywhere in the photos: markers are grouped by distance, each group is one
  board, and boards are matched between photos by position. Boards with fewer than 20 corners are reported, not used.
- Each board's pose (OpenCV solvePnP, focal length given) gives a plane. The screen plane is the mean of the board
  normals through the mean board centre, moved `screen_offset_mm` toward the camera.
- The diffraction model (below) is fitted to the reference photo from a grid of starting values; that solution is the
  starting point for every later photo.

### 2. Spots (`spots.py`)
- The 0th order is taken as the brightest laser glow (true when the laser passes through the grid; not in a reflection
  setup where a neighbouring order or a stray reflection is brighter). The row is searched near-horizontally from it;
  if that finds fewer than 8 spots, in every direction. Spots are fitted along it (2-D Gaussian plus
  a plane, two passes, clipped pixels masked).
- **Saturated spots** are teardrop-shaped: the Gaussian centre lands on the halo or tail. Their position is the centroid
  of the clipped core instead (the default; `Options(positions="fit")` keeps the Gaussian centres).
- **Order numbers:** the spacing is estimated from the gaps, each divided by its whole number of steps. The first
  order is placed by choosing the numbering that makes the smoothest curve through the 0th; orders are then added
  outward along a curve whose degree grows with the number of points; ±1 and ±2 near the 0th are filled last.

### 3. Single image (`geometry.py`, `single.py`)
- Model: a ray from the grid, through the screen plane, projected into the camera. Seven parameters per photo: the
  0th-order position (du, dv), grid-to-screen distance L, beam yaw θ, grid rotation ψ, s = λ/d, and grid vertical tilt.
- Fitted by weighted least squares to all numbered orders (equal weights by default).
- The two targets are turned into a direction in the screen plane (pixels → rays → screen points, or 3-D points
  directly), then projected into the grid plane. **theta = ψ − (that direction's angle)**: the grid angle relative to
  the chord, in the grid's own plane.
- Statistical error from the fit covariance. The geometry error is found by refitting under each variation (screen
  orientation from the individual boards, focal length ±2%, beam pitch ±5°, lens k1 ±0.02, grid horizontal tilt 2°,
  target depths ±30 mm) and adding the shifts in quadrature. With pixel targets, the screen distance is a pure scale and
  has no effect.

### 4. Multiple images (`register.py`, `multi.py`)
- **Registration:** the scene around the spectrum (laser masked out) is split into patches; each is located in the
  reference photo by phase correlation. A homography H and a camera-rotation-only model H_rot are fitted. H_rot maps
  every photo's spots into the reference's pixels.
- **Image rotation:** each order is paired with the same order in the reference; dy = a + t (x − x0) is fitted by
  plain least squares over a fixed list of outer orders (|x − x0| ≥ 1500 px, present in every good photo, the noisiest
  dropped). The rotation in the image is atan t. Spot positions are the same as in the single-image fit (clipped-core
  centroids for saturated spots). A photo with fewer than 4 of these orders, or none on one side, is not compared: its
  single-image value is used and it is flagged.
- **Conversion:** image rotation per grid rotation (the factor, ~1.19 on 12-10) comes from the reference photo's model
  fit; its systematic from the same geometry variations.
- **Combination:** relative angle Δ_i = image rotation / factor. Common zero Z = mean over good photos of
  (θ_single − Δ). Combined angle θ_i = Z + Δ_i. Cross-check c_i = θ_single − θ_i, flagged when |c_i| > 3σ, with σ the
  pooled single-image scatter.
- **Settings:** unflagged photos are averaged per setting; rotations are given w.r.t. the first setting.

### 5. Error budget of a rotation
| Term | How |
|---|---|
| Photo-to-photo scatter | pooled scatter of the image rotations within settings, × √(1/n + 1/n₁) |
| Flagged photos (in vs out) | inverse-variance mean of all photos minus the unflagged mean |
| Centroid method | largest change from: unsaturated spots only (independent of how saturated spots are centred), a line fit with 3σ clipping |
| Order selection | jackknife over the order list |
| Left vs right orders | half the difference of the two halves of the spectrum |
| Camera registration | full homography H instead of H_rot |
| Lighting | lit minus unlit photos within a setting (when both exist) |
| Image-to-grid conversion | rotation × (factor systematic / factor) |

All terms are converted to grid degrees and added in quadrature.

### 6. Encoder comparison (`report.py`)
Comparison only; encoder values never enter the analysis. Measured rotations are compared with minus the encoder
differences (pull = difference / error, χ² over the rotations w.r.t. the first setting), and the zero offset
E0 = encoder + θ is given per setting.

### Validation (12-10 data)
- With the 12-10 spot settings (`Options(positions="fit", weights="distance", sigma=(0.3, 2.0))`) the rotations
  reproduce the blind result (+0.1809 / −0.2261 / +0.0003 ± 0.0039 / 0.0055 / 0.0042°). With the package defaults
  (calibration from boards A and B, as in 12-10): +0.1814 / −0.2250 / +0.0005 ± 0.0043 / 0.0057 / 0.0057°; with all
  three boards (the worked example in `examples/earlier_1210/`): +0.1812 / −0.2247 / +0.0005°. Encoder (comparison only): +0.1809 / −0.2196 / +0.0089°.
- The single-image angles alone give the same rotations within 0.003° (+0.1813 / −0.2223 / +0.0010), and the
  image-to-grid factor implied by the data (1.200 ± 0.004) agrees with the model's (1.192 ± 0.021).
- The single-image scatter between photos of one setting is 0.0015° (0.0033° with the 12-10 spot settings).
- The flags pick out the four photos the blind analysis left out (three re-saved; 7584 weak, with too few outer
  orders to compare).

# spectrotation

Measure the rotation angle of a wire grid from photos of its laser diffraction spectrum on a screen.

- **Single image:** one photo gives the grid angle relative to the chord between two fixed reference points
  (e.g. FARO targets), measured in the grid's own plane, from a 3-D model fit to that photo alone.
- **Multiple images:** several photos add precise photo-to-photo rotations from comparing the spectra directly. The
  common zero is the average of the single-image values, and each photo is cross-checked against it.

How it works: [`docs/method.md`](docs/method.md). A full worked example with all outputs: [`examples/`](examples/README.md).
The standard plots: [`docs/plots.md`](docs/plots.md).

## Install
```
conda env create -f environment.yml
conda activate spectrotation
pytest                      # ~5 s; tests that need the photos are skipped
```
Or with pip into an existing environment (Python ≥ 3.10): `pip install -e .[test]`.

## What you need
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

File formats (examples for the 12-10 data in [`examples/`](examples/)):
```
targets.json   {"IMG_7588": [[xA, yA], [xB, yB]], ..., "*": [[...], [...]], "depth_mm": 0}
               "*" applies to photos not listed; depth_mm: targets' distance in front of the screen (one or two numbers)
settings.csv   photo,setting          e.g.  IMG_7581,Set 1   (first setting = zero of the rotations)
encoder.csv    setting,value_deg      e.g.  Set 1,165.6812   (never used in the analysis)
```

## Quickstart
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

### Several camera positions or cameras
- **Camera moves.** A photo taken from another camera position is detected (a wall homography from feature matches
  moves a frame corner by more than 60 px), warped close to the reference, and registered on the wall patches; the
  screen is part of the wall plane, so its spots move into the reference photo's pixels with that homography, for
  the multiple-image comparison and for the single-image fit (the calibration's pose is the reference's). If the
  wall does not match across the move (refocus, different exposure), the photo is flagged "not registered" and only
  its single-image value is reported. One run can hold photos from several camera positions.
- **All pairs** (`--network`): every setting within 2° of the zero is used as the comparison pattern in turn and
  all setting angles are fitted to all pairs at once (closure chi2 in `results.json`, "network").
- **Several runs** (`spectrotation.combine.joint`): runs (cameras, camera positions) are tied together through the
  settings they share; one generalised least-squares fit gives every setting w.r.t. the first, with the correlations
  inside a run (shared first-setting mean; one conversion scale) and the runs independent. Errors are widened by
  chi2/dof when the runs disagree beyond their errors.
```python
from spectrotation.combine import joint
J = joint({"cam1": json.load(open("cam1/results.json")), "cam2": json.load(open("cam2/results.json"))})
print(J["settings"]["Set 4"], J["chi2"], J["dof"])
```

## Outputs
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

### Errors
- **Rotations:** photo-to-photo scatter, flagged photos in vs out, centroid method, order selection, left vs right
  orders, camera registration, lighting, image-to-grid conversion. The 3-D geometry errors largely cancel.
- **Absolute angle:** statistical, plus the geometry budget (screen-plane orientation, grid tilt, target depths, focal
  length, beam pitch, lens). The screen-plane orientation is the largest term while it comes from the boards; measuring
  the screen with the FARO would remove most of it.

### Wall model from all boards and cameras (v0.1.5 / v0.2, branch dev-1214-wall)
The single-board wall model above (nominal focal length, k1 = 0, the mean of per-board normals) is the weak point on a
wide wall. Better, and what the 12-14 analysis uses:
- `spectrotation.boards.find_checker(gray, box, squares)`: checkerboard inner corners in a box around one board, no
  markers needed (ChArUco markers do not decode below ~5 px per bit cell; the checker corners still do).
- `spectrotation.bundle.fit(boards, f0, size)`: one fit of all boards in all cameras (per camera focal length, k1,
  pose; one shared board layout on the wall). `bundle.leave_one_out` + `bundle.jackknife`: the wall-model error
  (larger than the fit covariance when sheets are warped).
- `spectrotation.jointwall`: the single-camera version; `jointwall.calibration` turns a fit into a `Calibration`
  with `wall_err_deg`; targets files may carry a per-chord `wall_err_deg`. With it the budget replaces focal length,
  lens and screen-plane orientation by one measured "Wall model" term, and the grid tilt becomes symmetric
  (`grid_tilt_err_deg`).
- `measure --reject-sigma 5` drops spots whose 2-D residual exceeds 5 x 1.4826 x the median residual length (at
  least 1 px; ~8.7 sigma per axis for Gaussian residuals), refit, repeat;
  `--spot-term` adds the photo's own psi fit error as a "Spot pattern" term (the residual pattern repeats from photo
  to photo, so averaging photos does not remove it).
- `python -m spectrotation.guide <folder>`: guided wall step (boxes around the boards, confirm, fit), stored in
  `session.json`; `--run` reruns it without a display. Design of the full guided workflow: docs/GUIDED_WORKFLOW.md.

### Flags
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

## Limitations
- The screen orientation comes from the boards (they disagree by 1.5–3° on the 12-10 data) and the screen is assumed
  parallel to them; this dominates the absolute error (~0.03°). Rotations are not affected.
- The grid's horizontal tilt cannot be measured from the spectrum (freed, each camera's model systematics pull it
  to a different value); it enters as a systematic (±2° one-sided by default, ±`grid_tilt_err_deg` with a joint wall
  model). The beam pitch is invisible to the spectrum too (±5°, quadratic).
- Targets are given as pixels by hand; there is no automatic target detection or FARO input yet.
- Across a camera move the conversion (image to grid) of the reference position is used; its error is a scale of
  ~1-2% on large rotations, and two cameras' scales can differ by that much (12-11). Small rotations are not affected.
- A two-photo setting's error is its own spread if that is larger than the pooled photo scatter, else the pooled.

## Tests and data
Photos are never part of the repo. Tests that need them read the folder from `SPECTROTATION_DATA` and are skipped
otherwise (`$env:SPECTROTATION_DATA="...\upenn12-10"; pytest`, about 3 min). The small fixtures in `tests/fixtures/` are
built from the 12-10 analysis by `make_fixtures_1210.py`.

## License
MIT; see [`LICENSE`](LICENSE).

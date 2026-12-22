# Changelog

## 0.2.0 (2026-12-22): the site method
The package now measures the wires vs gravity (and vs the grid's SMRs) from a string hung beside the diffraction row,
photos and FARO tracker points. Commands: `check`, `mark`, `string`, `wires`, `combine`, `encoder`, `lens`, `demo`.

- **string:** one burst gives the string's angle to the wire normal with an error budget (photos, colour channels,
  speckle, perspective, lens, row model, string tracer, row screen) and checks. The row is straightened by its own
  physics (conical diffraction) in the view square to the screen, measured from a printed square.
- Split bursts (row in dark frames, string in lit frames) with a camera-pose check; `--square-photos` for a square
  seen only with the lights on; frames with the string removed as a check.
- Manual fallbacks: string clicked by hand (`mark --string-points`), camera tilt typed (`--tilt-deg`).
- **wires:** wires vs gravity and vs the SMRs, FARO point errors by Monte Carlo (repeated shots' scatter used), the
  site-plan estimates as named terms; `--beam-spot` checks the hang.
- **combine:** several bursts (hangs, cameras, camera poses) from the covariance between them: each error part is
  shared as it is in the set-up (speckle per camera pose, lens per camera, the perspective per camera with the sign
  of the string's side, the FARO string per hang, the row model by all); χ² tests, the error scaled up, never down,
  when the bursts scatter.
- **encoder:** rotation per setting from the SMRs and the encoder map, with settings off the map flagged.
- **lens:** k1 (k2) from straight lines, following one edge, with a picture of the points used.
- Raw files (optional `rawpy`), synthetic bursts with known answers, tests on the 12-17 high-bay photos.
- The earlier 12-10 method (`calibrate`, `measure`) still works; its docs moved to `docs/earlier_method.md` and its
  example to `examples/earlier_1210/`.

## 0.1.3 (2026-12-11)
Spot finder for speckled glows, wide patterns and wide lenses.

## 0.1.2 (2026-12-11)
Robustness and plot fixes (results unchanged).

## 0.1.0 (2026-12-11)
The 12-10 method: ChArUco calibration, grid angle vs a chord from one photo, rotations from several.

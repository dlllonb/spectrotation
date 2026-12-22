# Method (the site method)

![geometry](figures/geometry.png)

## The chain
1. The laser passes through the grid. The orders land on the screen as a row of spots; the row runs along the wire
   normal (perpendicular to the wires), bent slightly when the beam is tilted out of that plane (conical diffraction).
2. A thin string is hung on the screen beside the row. The photos measure δ, the angle from the wire normal to the
   string on the screen (`string`).
3. The FARO measures the string's two end points, points on the screen, and the grid's SMRs (`wires`).
4. The string's direction, turned by −δ about the screen normal, is the wire normal on the screen. Crossed with the
   grid normal (from the SMRs), it gives the wire direction in the FARO frame.
5. The FARO's vertical axis is gravity: the wire angle vs gravity follows, and vs the line through two SMRs.
6. Several hangs (and two cameras) are combined, with a test that they agree within their errors (`combine`).

## One burst (`string`, in `burst.py`)
- **Row:** spots are found along the marked row (`row.py`), with saturated spots at the centroid of their clipped core.
  Spots far off the row (beyond 6 × the robust rms, usually glare merged into an order) are set aside; the result with
  every spot kept is printed as a check.
- **Face-on view:** the printed square's edges give the camera's tilt to the screen (`rectify.py`). Every point is
  turned into the view square to the screen before any angle is taken, after the lens distortion is removed.
- **Row model:** in the face-on view the orders lie at `t_n = t_f + R0 tan(θ_n − θ_f)` along the row, with
  `sin θ_n = σ + n q`, and at `s = a + b t + S ρ_n` across it (`conical.py`). The direction `(1, b)` is the wire
  normal; `S = sin ψ`, ψ the beam's tilt out of the plane perpendicular to the wires (its sign follows the image
  direction of the row, so only |ψ| is used). The orders are numbered by a
  walk out from the zero order, renumbered per side if the fit says a gap was missed.
- **String:** traced in each colour channel as short chunks (`strings.py`), masked where it passes spots, gated to
  the line common to the burst (the string and the camera do not move within a burst). δ is the angle from `(1, b)`
  to the string's line, counterclockwise as seen from the camera.
- **Split bursts:** when the string only shows with the lights on, the row comes from the dark frames and the string
  and square from the lit frames. A pose check compares the row and the glare between the two sets.

## Error terms of one burst (each in the budget figure)
| Term | How it is found |
|---|---|
| photos | scatter between photos / √n (split bursts: row and string scatter, each / √n, added in quadrature); `wires` calls the whole photo error "string vs wire normal (all photo terms)" |
| colour channels | spread of the R, G, B results (each channel is a separate trace of the string) |
| speckle | the spot pattern's texture that repeats in every photo at this camera pose (it does not average down): its size from the burst-mean residuals, carried to the row direction |
| perspective | the screen normal moved by its error (from the square's edges, Monte Carlo), about each axis |
| lens | k1 (and k2) changed by their stated error, in the spots, the string and the square's fit together |
| row model | one q for the whole burst (its mean) instead of a free q per photo, and only the inner 15 orders, vs the full fit |
| string tracer | three gate widths around the burst line |
| row screen | the off-row cut at 4 × and 10 × the robust rms instead of 6 × |
| camera pose (split bursts) | how well the lit frames fix the pose (their row's scatter / √n), plus any measured dark-vs-lit turn beyond its noise |

A term that cannot be found (no square and no typed tilt, no row in the lit frames) is reported as unknown and the
checks say the error is incomplete. A camera without lens distortion set gets a warning: its lens term is 0.

Then `wires` adds the FARO point scatter (Monte Carlo on every point, each with its own error; each string end is drawn once, though it
serves both the string and the screen plane) and the site-plan estimates for what one burst cannot see: string sag,
FARO level, drift, screen flatness, beam vs rotation axis, string standoff (and SMR seating for the SMR angle). The
estimates come from the 12-14 and 12-17 data; replace them with `--estimates` when measured.

## In formulas
```
u_wn  = R(n_screen, −δ) · u_string          wire normal on the screen (R: rotation about the screen normal)
w     = u_wn × n_grid                        wire direction (n_grid from the SMRs' plane)
θ_g   = angle from h to w, counterclockwise looking along the beam,   h = beam × up (horizontal in the grid plane)
θ_SMR = the same angle from the line SMR1 → SMR2 (projected into the grid plane)
```

## Signs
- δ > 0: the string is counterclockwise of the wire normal as seen from the camera.
- θ > 0: the wires are counterclockwise of horizontal looking along the beam (right end up).
- Image coordinates are upright (as the camera displays the photo): x to the right, y down.

## Combining (`combine`)
Each burst's error is split by what it is shared with: the burst alone (photos, colour channels, string tracer, camera
pose in split bursts); its camera pose (speckle; same camera, zero order within 5 px of another burst of the pose);
its camera (preset and body, from the EXIF serial; lens; perspective,
signed by the side of the row the string is on, as seen in the upright photo); every burst (row model, row screen);
its hang (FARO string and screen points); the SMR points (when the hangs share them). The covariance between bursts
follows. The weights are the least-variance ones with every weight ≥ 0, found with each shared error at its mean
size and the perspective unsigned (so they neither cancel a shared error by opposite-sign weights nor lean on the sign
model); the error of the mean uses the true covariance, so the perspective cancels only as far as the sides balance.
The same burst given twice, or files with different estimates, are refused. The 5 px pose rule is an assumption:
the speckle is taken to change when the camera is moved by a few cm, as on 12-17 (50c-e). Each part's share of the error is listed. χ² over all bursts,
and between cameras on one hang, tests the errors; if χ²/ndf > 1 the error is scaled up by √(χ²/ndf), never down. The
site-plan estimates are the same for every burst and are added once.

The earlier 12-10 method (ChArUco calibration, grid angle vs a chord) is described in [earlier_method.md](earlier_method.md).

# Site guide

What to photograph, the command for each step, and how to read what it prints. Every command prints its checks as
**ok** (nothing to do), **warn** (usable, but fix it next time if you can) or **bad** (do not use this burst as it is),
each with the fix. Try the commands first on `spectrotation demo -o demo` (a burst with a known answer).

## 0. Before the day
- **Camera:** a preset exists for the Canon EOS RP with 50 mm and 16 mm lenses (`--camera eos-rp-50mm`, `eos-rp-16mm`;
  the presets are for the camera's JPEGs). For another camera or for raw files, measure the lens once: photograph a
  straightedge or a taut thread near the frame borders, then
  `spectrotation lens photo.JPG --line X0 Y0 X1 Y1 [--line ...] -o camera.json` (`--dark-line` for a thin dark line).
  Look at `lens_lines.png`: the points found must follow one edge along its whole length. Building edges are not
  straight enough (a door edge in the 12-17 hall bowed by 20 px).
- **Printed square:** black on white, sharp edges, taped flat on the screen beside the row. It measures the camera's
  tilt, and its size sets the perspective term. With the 50 mm lens at 4 m (string 20 px from the row):

  | square side | in the photo | perspective term, one hang |
  |---|---|---|
  | 300 mm | 660 px | 0.0014° |
  | 400 mm | 880 px | 0.0010° |
  | 600 mm | 1320 px | 0.0006° |

  Use 400 mm or more, or one square on each side of the row (their tilts are averaged). The term averages down over
  the hangs when the string alternates sides of the row. The 16 mm lens would need a 1 m square: use the 50 mm lens
  for the string. (From the package's plane fit, with a print accurate to 0.02° per side and 0.2 px edge noise:
  [`docs/figures/square_rule.py`](figures/square_rule.py); the 12-17 window, about 1000 px, agrees.)

## 1. Set up the camera and the string
Shoot one photo, mark it (step 2), then check it:
```
spectrotation check photo.JPG --marks marks.json -o check.png
```
| Line | ok when | if not |
|---|---|---|
| spots on the row | 15 or more | is the laser on, and is the row point on the row? |
| spots saturated | under 30 % | lower the exposure (shorter time or smaller aperture) |
| zero order | the glare is saturated and found | it anchors the row model: keep it in the frame |
| string from the spots | 15 px or more (about 20 is right) | closer pulls the spot centres; on the spots is bad |
| camera tilt | under 5° off square to the screen | it is corrected from the square, but square up if you can |

`check.png` shows what was found: spots (green, red × for spots set aside), the string (red), the square (navy).

## 2. Mark one photo per camera pose
```
spectrotation mark photo.JPG -o marks.json
```
A window opens and its title names each step: the centre of the zero order (glare), a spot near the far end of the
row, two points on the string far apart, the four corners of the square in order around it (and optionally a second
square). Zoom with the toolbar's magnifier, then turn it off to click. The marks hold for every photo taken from
that pose; mark again whenever the camera moves. Raw files need their own marks (the image is a different size).

## 3. One burst: the string vs the wire normal
Take the burst without touching the camera: **20 frames with the spots and the string in the same frames**. Then:
```
spectrotation string burst/*.JPG --marks marks.json -o hang1
```
It prints δ (the string's angle to the wire normal) ± its error, the checks, and writes `string_vs_wire_normal.png`
(the photo with the row and the string, the result per photo), `string_budget.png` (the error terms) and `results.json`.

| Line | ok when | if not |
|---|---|---|
| row direction steady between photos | under 0.003° | the camera or the screen moved: retake |
| string angle scatter per photo | under 0.01° | the string moved (air, touch): wait, retake |
| row model fits along the row | under 3 px rms | over 5 px: orders misnumbered (glare spots?) or too few spots; look at the picture |
| beam tilt psi | measured | reported for the hang check in step 4 |
| spots off the row | at most 3 per photo | false spots, usually glare merged into an order |
| every spot kept | close to the result | a check, not a correction: if it differs by more than the error, look at the red × in the picture |

**Why the same frames:** camera shake moves the row and the string together, so it cancels in their difference. On the
12-17 photos the photos term was 0.0009° with 10 shared frames, and twice that with the row and the string in separate
frames.

Frame counts (from the 12-17 scatter; the photos term only, other terms do not shrink with frames):

| Burst | photos term |
|---|---|
| 10 frames, string and spots in each | 0.0009° |
| 20 frames, string and spots in each | 0.0006° |
| 20 dark + 2 lit (string only in the lit frames) | 0.0023° |
| 20 dark + 20 lit | 0.0009° |

**When the square does not show in the dark frames:** take 2-5 frames with the lights on, without moving the camera,
and add `--square-photos lit/*.JPG`.

**When the string only shows with the lights on:** take as many lit frames as dark ones, with the laser still on (the
row in the lit frames checks that the camera did not move between the two sets), mark with
`spectrotation mark dark.JPG --lit lit.JPG`, and run
`spectrotation string lit/*.JPG --row-photos dark/*.JPG --marks marks.json -o hang1`.
The first check line then compares the camera pose of the two sets; bad means the camera moved: retake both.

**Optional, once per day:** 10 frames with the string removed, same pose: `--no-string-photos bare/*.JPG` checks that
the string does not pull the spot centres.

### Manual fallbacks (coarse; each is printed and recorded when used)
- **The string is not traced** (bad "string not found"): `spectrotation mark photo.JPG --string-points` and click 6-10
  points along the string. Its error comes from the click scatter.
- **No square in view:** `--tilt-deg A B` with the camera tilt `check` printed on an earlier photo from the same pose
  (or measured another way), and `--tilt-err` its error (default 0.5°).

## 4. Add the FARO: wires vs gravity and vs the SMRs
FARO the two string ends (3 shots each), at least one more point on the screen, the grid SMRs (re-seat each 4 times),
and the beam spot on the grid. Export the points as CSV `name,x,y,z` (mm, z up) or the CAM2 text export.
```
spectrotation wires faro.csv --photos hang1/results.json --string end_low end_high \
    --smrs grid1 grid2 grid3 grid4 --screen screen1 --beam-spot spot -o hang1
```
It prints the wire angle vs gravity and vs the line grid1 → grid2, each ± its full error, and the hang check: the
string ends should be within 5 mm per m of the same distance from the beam spot. The budget figures list every term;
the ones marked "(estimate)" are the site plan's estimates (string sag, FARO level, drift, ...), to be replaced by
measured values with `--estimates terms.json` when you have them.

## 5. Repeat and combine
Re-hang the string 5 times (different people, alternate sides of the row), moving each camera a few cm between hangs
(the speckle term is tied to the camera pose). Steps 2-4 for each hang and camera, then:
```
spectrotation combine hang*/wires.json -o all
```
Two cameras on the same hang are recognised from their shared FARO string ends: they are averaged first and compared
on their photo errors. Give `combine` one burst per camera per hang: repeated bursts from one camera pose share
their perspective, speckle and lens errors, and would be averaged as if they did not. The hangs must agree within their errors; if they do not, the error is scaled up (never down)
and the printout says so.

## 6. Grid settings and the encoder
At each setting FARO the SMRs (points named `<setting>_grid1` ... `_grid4`) and write down the encoder reading:
```
spectrotation encoder faro.csv --encoder encoder.csv -o encoder
```
gives the grid rotation per setting from the SMRs, the encoder map (FARO minus encoder vs angle) and flags settings
that sit off the map.

## What to write down
Time, encoder reading (also a photo of the readout), which camera, which side of the row the string is on, who hung
it, and any knock or change. Copy all files twice before leaving.

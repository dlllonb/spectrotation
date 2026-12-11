# Method

A laser passes through the wire grid, which acts as a diffraction grating (period d, wavelength λ). The orders m land
on a screen as a row of spots. The row lies perpendicular to the wires, so its direction carries the grid angle. The
camera photographs the screen from a fixed position.

## 1. Calibration (`calibrate.py`)
- ChArUco boards on the screen are found anywhere in the photos: markers are grouped by distance, each group is one
  board, and boards are matched between photos by position. Boards with fewer than 20 corners are reported, not used.
- Each board's pose (OpenCV solvePnP, focal length given) gives a plane. The screen plane is the mean of the board
  normals through the mean board centre, moved `screen_offset_mm` toward the camera.
- The diffraction model (below) is fitted to the reference photo from a grid of starting values; that solution is the
  starting point for every later photo.

## 2. Spots (`spots.py`)
- The 0th order is taken as the brightest laser glow (true when the laser passes through the grid; not in a reflection
  setup where a neighbouring order or a stray reflection is brighter). The row is searched near-horizontally from it;
  if that finds fewer than 8 spots, in every direction. Spots are fitted along it (2-D Gaussian plus
  a plane, two passes, clipped pixels masked).
- **Saturated spots** are teardrop-shaped: the Gaussian centre lands on the halo or tail. Their position is the centroid
  of the clipped core instead (the default; `Options(positions="fit")` keeps the Gaussian centres).
- **Order numbers:** the spacing is estimated from the gaps, each divided by its whole number of steps. The first
  order is placed by choosing the numbering that makes the smoothest curve through the 0th; orders are then added
  outward along a curve whose degree grows with the number of points; ±1 and ±2 near the 0th are filled last.

## 3. Single image (`geometry.py`, `single.py`)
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

## 4. Multiple images (`register.py`, `multi.py`)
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

## 5. Error budget of a rotation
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

## 6. Encoder comparison (`report.py`)
Comparison only; encoder values never enter the analysis. Measured rotations are compared with minus the encoder
differences (pull = difference / error, χ² over the rotations w.r.t. the first setting), and the zero offset
E0 = encoder + θ is given per setting.

## Validation (12-10 data)
- With the 12-10 spot settings (`Options(positions="fit", weights="distance", sigma=(0.3, 2.0))`) the rotations
  reproduce the blind result (+0.1809 / −0.2261 / +0.0003 ± 0.0039 / 0.0055 / 0.0042°). With the package defaults
  (calibration from boards A and B, as in 12-10): +0.1814 / −0.2250 / +0.0005 ± 0.0043 / 0.0057 / 0.0057°; with all
  three boards (the worked example in `examples/`): +0.1812 / −0.2247 / +0.0005°. Encoder (comparison only): +0.1809 / −0.2196 / +0.0089°.
- The single-image angles alone give the same rotations within 0.003° (+0.1813 / −0.2223 / +0.0010), and the
  image-to-grid factor implied by the data (1.200 ± 0.004) agrees with the model's (1.192 ± 0.021).
- The single-image scatter between photos of one setting is 0.0015° (0.0033° with the 12-10 spot settings).
- The flags pick out the four photos the blind analysis left out (three re-saved; 7584 weak, with too few outer
  orders to compare).

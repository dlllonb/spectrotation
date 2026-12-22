# Worked example of the earlier method: the 12-10 dataset

The earlier method (ChArUco calibration, grid angle vs a chord; [docs/earlier_method.md](../../docs/earlier_method.md)).
The site method is in the main [README](../../README.md).

Thirteen photos of the diffraction spectrum taken on 2026-12-10 at four grid settings (Set 1: 7581–7585, Set 2:
7586–7589, Set 3: 7590/7592/7593, Set 4: 7594), with ChArUco boards on the screen. Everything below was made with the
commands shown; the outputs are in this folder. The photos themselves are not in the repo (about 9 MB each).

## Inputs
| File | What |
|---|---|
| [`targets_1210.json`](targets_1210.json) | two reference points per photo, in full-frame pixels. The 12-10 photos have no FARO targets, so these are **stand-ins**: two points 4.05 m apart along the line of a string that was in the photos |
| [`settings_1210.csv`](settings_1210.csv) | which setting each photo belongs to |
| [`encoder_1210.csv`](encoder_1210.csv) | the rotator's encoder readings, **for comparison only** (never used in the analysis) |

## 1. Calibration
```
P=/path/to/upenn12-10
spectrotation calibrate $P/IMG_7581.JPG $P/IMG_7582.JPG $P/IMG_7588.JPG $P/IMG_7589.JPG \
    --reference $P/IMG_7586.JPG --f-px 8800 --screen-offset-mm 60 -o examples/earlier_1210/calibration.json
```
`--f-px 8800`: focal length in pixels (50 mm lens, 5.75 µm pixels, plus a little for the focus distance).
`--screen-offset-mm 60`: the screen surface is 60 mm in front of the boards.

![calibration](calibration.png)

Three boards are found (A, B, C, with their corner counts); their mean plane is the screen. The table gives the fitted
geometry: the grid is 2.4 m from the screen and the camera 4.5 m, looking at it 31° off square. Check that every board you
expect is found and used, and that the distances are roughly what you measured in the room.

## 2. One photo
```
spectrotation measure examples/earlier_1210/calibration.json $P/IMG_7588.JPG --targets examples/earlier_1210/targets_1210.json \
    -o examples/earlier_1210/single_image_7588
```
Result: **grid angle vs chord +0.2038° ± 0.0050° (fit) ± 0.0315° (geometry)**, no flags.

![single photo](single_image_7588/m1_single_photo_IMG_7588.png)

- **(a)** The photo re-projected face-on onto the screen. Every detected spot (circles) should sit on the model curve
  (blue); the red diamonds are the targets and the dashed line their chord. The spectrum is tilted against the chord by
  the grid angle; the 0th order (×) is saturated and not used.
- **(b)** Model − spot position for each order. Scatter of about 1 mm with no trend means the fit is good; a step or a
  slope would point to a misnumbered order or a wrong geometry.
- **(c)** The result. 25 of 44 spots are saturated: fine (their position is the centre of the saturated core), but above
  75% a flag asks for a lower exposure.

![absolute budget](single_image_7588/m6_budget_absolute.png)

The absolute angle's error is dominated by geometry the photo cannot pin down: the screen's orientation (from the
boards), the grid's horizontal tilt, and the targets' depths. Measuring the screen with the FARO would remove the largest
term.

## 3. Several photos
```
spectrotation measure examples/earlier_1210/calibration.json $P/IMG_75{81..90}.JPG $P/IMG_759{2,3,4}.JPG \
    --targets examples/earlier_1210/targets_1210.json --settings examples/earlier_1210/settings_1210.csv --encoder examples/earlier_1210/encoder_1210.csv \
    -o examples/earlier_1210/multiple_images
```
Results ([`settings.csv`](multiple_images/settings.csv)):

| Setting | Photos used | Grid angle vs chord | Rotation w.r.t. Set 1 | Encoder (comparison) |
|---|---|---|---|---|
| Set 1 | 2 | +0.023° ± 0.031° | 0 | 0 |
| Set 2 | 4 | +0.204° ± 0.031° | **+0.1812° ± 0.0043°** | +0.1809° |
| Set 3 | 2 | −0.202° ± 0.031° | **−0.2247° ± 0.0057°** | −0.2196° |
| Set 4 | 1 | +0.023° ± 0.031° | **+0.0005° ± 0.0057°** | +0.0089° |

Rotations are ten times more precise than absolute angles: comparing photos directly cancels most of the geometry.

![photo angles](multiple_images/m2_photo_angles.png)

Every photo's angle: the combined value (filled) and the photo's own single-image value (open). Four photos are flagged
(red) and left out of the means ([`photos.csv`](multiple_images/photos.csv) says why):
- 7583, 7585 and 7590 were re-saved at lower resolution (not camera originals); 7585 and 7590 also disagree with the
  combined value by more than 3σ.
- 7584 is much weaker than the others and lacks the outer orders used to compare photos. Its own single-image value
  (+0.022°) agrees with the rest of Set 1; it just can't be compared precisely.

![rotations](multiple_images/m3_rotations.png)

Rotations w.r.t. Set 1, with the encoder in red. Sets 2 and 3 agree with the encoder within 1σ; Set 4 differs by
0.008° (1.5σ). The single-image angles alone give the same rotations within 0.003°, so this is not a feature of one
method.

![measured minus encoder](multiple_images/m4_measured_minus_encoder.png)

Measured − encoder for every pair of settings (only three of the six are independent).

Each rotation's error budget, e.g. Set 3:

![budget set 3](multiple_images/m6_budget_Set_3.png)

The largest terms are the image-to-grid conversion (a model quantity: how much the spectrum turns in the photo per
degree of grid rotation) and the centroid method. The full numbers for every setting are in
[`results.json`](multiple_images/results.json).

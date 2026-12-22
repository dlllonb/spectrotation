# Real photos: the 12-17 high-bay test

On 12-17 the grid's diffraction row fell on a door across the hall, about 4 m away, and a string was hung by eye on
the row. Ten photos (IMG_8097-8106, Canon EOS RP, 50 mm, JPEG) were taken from one tripod pose. The door's window is
the "square" for perspective. The photos themselves are not in the repo.

```
spectrotation string IMG_8097.JPG ... IMG_8106.JPG --marks marks.json -o string_50b
spectrotation encoder <FARO export> --encoder <encoder readings> -o encoder
```

## The string vs the wire normal
**+0.0158 ± 0.0022°** ([`string_50b/results.json`](string_50b/results.json)). The frozen 12-17 analysis of the same
photos gave 0.0162 ± 0.0038°; its larger error carries screen-flatness and view-angle terms that the package leaves to
the site budget.

![string](string_50b/string_vs_wire_normal.png)

The row curves by about 1.5 px over 5000 px (beam tilt psi 0.12°); the conical model follows the curve, and its
straight part (dashed) is the wire normal.

![budget](string_50b/string_budget.png)

What the checks said, and why:
- **bad: string 3 px from the row.** It was hung on the spots, not 20 px beside them; on the spots it pulls their
  centres (estimated 0.001-0.002° here, not in the error). At the site, hang it beside the row.
- **warn: 78 % of the spots saturated.** Lower the exposure.
- **warn: camera 17° / 6° off square.** Corrected from the window, but squaring up makes the perspective term smaller.

## The encoder map
The FARO measured the grid's four SMRs at 73 encoder settings. FARO minus encoder follows two harmonics
(0.068° peak to peak); after the map the settings scatter by **0.0034° rms**, tested on settings left out of the fit.
One setting (test34) sits 0.054° off the map and is flagged, not used (with it: 0.0073° rms).

![encoder](encoder/encoder_map.png)

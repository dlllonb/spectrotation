# Demo: a synthetic burst with a known answer

Made with the commands below (about 2 minutes; the demo makes 5 frames to keep it quick, the site takes 20). The synthetic photos are not kept here; `spectrotation demo` makes
them again. The true values are in [`inputs/truth.json`](inputs/truth.json): string vs wire normal +0.0200°, wires
vs gravity +0.3000°.

```
spectrotation demo -o demo --seed 0
spectrotation demo -o demo2 --seed 1          # the same scene, other noise
spectrotation string demo/SYN_*.png --marks demo/marks.json --camera demo/camera.json -o burst1
spectrotation string demo2/SYN_*.png --marks demo2/marks.json --camera demo2/camera.json -o burst2
spectrotation wires demo/faro.csv --photos burst1/results.json --string string_low string_high \
    --smrs grid1 grid2 grid3 grid4 --screen screen1 screen2 screen3 screen4 --beam-spot beam_spot -o burst1
    (and the same for burst2)
spectrotation combine burst1/wires.json burst2/wires.json -o combined
```

## 1. The photos: string vs wire normal
`burst1/`: **+0.0191 ± 0.0022°** (true +0.0200).

![string](burst1/string_vs_wire_normal.png)

Left: one photo in the view square to the screen, across direction stretched. The spots (green) follow the curved row
model; the dashed line is the wire normal the model gives; the string (black) is the line being measured. Right: the
value per photo, the mean, and the total error (band).

![budget](burst1/string_budget.png)

The error terms. Here the perspective term dominates: the camera is 8° off square and the string 32 px from the row.

## 2. Add the FARO: wires vs gravity
`burst1/wires.json`: **+0.3009 ± 0.0032°** vs gravity (true +0.3000); vs the SMRs +0.3009 ± 0.0048°. The hang
check passes: the string ends are equally far from the beam spot.

![budget gravity](burst1/budget_gravity.png)

Measured terms (photos, FARO points) and the site plan's estimates (marked "estimate").

## 3. Combine
`combined/`: **+0.3009 ± 0.0029°** vs gravity.

![combined](combined/combined_gravity.png)

The two bursts share the FARO string ends, so `combine` treats them as two cameras on one hang: one FARO error, and
a test that they agree on their photo errors. The terms that do not average down over hangs are listed on their own:
the lens and row-model terms, the perspective (the string stays on one side of the row) and the SMR points (the
same points). Both bursts here come from one camera pose, so they really share their perspective too; at the site,
combine separate cameras and hangs, not repeated bursts.

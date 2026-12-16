# Guided workflow: running spectrotation on a new set-up (design, 12-16)

Goal: someone with a laptop, two cameras and a new wall (e.g. a garage at the observatory) runs a calibration from start to
finish without editing code, even when the photos do not look like ours. The package keeps doing all the computing;
what is added is a fixed sequence of steps, each with a picture to confirm and a few clicks where automatic detection
can fail, and a session file that stores every choice so the result can be rerun without a person.

Status: design. Pieces that already exist (challenge_1214 scripts, to move into the package): checkerboard corner finder
without markers (s77), two-camera bundle wall fit with jackknife (s81, package `jointwall`), hand clicks with circle fits
(s84), line tracers for plumb and string (s05), nest locator (s74), the measurement itself (`spectrotation measure`).

## Session

    spectrotation guide <session-folder>        # interactive, resumes where it stopped
    spectrotation run <session-folder>          # non-interactive rerun from session.json

`session.json` holds: photo lists per role and camera, every click (pixel coordinates + which photo), every accepted or
rejected item, option values, and the package version. Results go in the same folder (calibration per camera, targets,
results.json, figures). A collaborator can rerun from the folder alone.

## Steps (each ends with a figure and accept / redo / skip)

1. **Photos.** Point at a folder; the photos are listed by time with EXIF (camera body, lens, exposure). Assign roles
   by time ranges or file names: boards (lit), spots per set (dark), reference set. Checks: same camera settings within
   a role, lens corrections off (warn if the lens is known to be corrected in camera), focus unchanged.
2. **Boards.** On the boards photo of each camera, drag a box around each board (once; the same boards in both cameras
   get the same name). Corners are found automatically (s77: paper, black squares, lattice, sub-pixel corners); the
   overlay shows them with the fit rms. Redo a board with another box, or drop it.
3. **Wall model.** Bundle fit of all boards and both cameras (focal length, k1, poses, shared layout). Shows per-board
   residuals on the photo (as s82), f vs nominal, k1, and the leave-one-board-out error on each chord. Warns when a
   board is warped (rms > 3x the median), when f is far from nominal (corrected lens?), or when the boards do not span
   the field (gravity link weak).
4. **Spots.** On the reference photo: click the 0th order (only if the automatic choice is wrong, shown with the
   brightness profile of orders -3..3) and optionally mask regions (tape, edges, reflections). The orders are numbered
   automatically; the overlay shows numbers and the fit residuals; outliers beyond 5 x 1.4826 x the median residual length are marked.
5. **References.** Click each target: nests/crosshairs by four limb clicks per ball (s84, repeated passes give the
   pixel error), plumb and string by a click at each end (the tracer follows the line and shows its residuals). Enter
   FARO target names and any measured depths off the wall.
6. **Run.** Measures all sets; shows the per-photo plot, the rotations, the error budget per chord, and the camera
   difference with its expected spread. Flags: saturated spots, photos far from their set, a camera difference beyond
   its errors.
7. **Report.** One folder with the numbers (json/csv), the figures, and a short text summary.

## Design choices

- **matplotlib for the interface** (click, drag, key presses in a figure window): works anywhere the conda environment
  works, no web stack or server. A browser front end can be added later on the same session file.
- **Clicks only where automation can fail** (board boxes, the 0th if wrong, targets); everything else is automatic and
  shown for confirmation. Every click is stored, so `run` needs no display.
- **Same schema for the challenge scripts**: the per-data-set inputs now in code (s05 seeds, s77 boxes, s74 column ranges)
  move into a session-like json, so the 12-14 analysis is itself a session.
- **Checks are part of each step**, not a separate stage: the figures a person would make to trust a step are shown
  before it is accepted.

## First prototype (when time allows)

Steps 2-3 as `spectrotation.guide`: board boxes -> corners -> bundle -> residual figure, writing session.json; then
`run` for the wall model only. Tested by recreating the 12-14 calibrations from a session built with the stored boxes.

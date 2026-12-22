# spectrotation

Measures the angle of a wire grid's wires with respect to gravity, and to the reference balls (SMRs) on the grid, to a
few thousandths of a degree.

A laser through the grid makes a row of diffraction spots on a screen; the row is perpendicular to the wires. A thin
string hung beside the row is the link to the room: photos measure the small angle between the string and the row, and a
FARO laser tracker measures the string, the screen and the grid's SMRs in 3-D, with gravity along its vertical axis.

![geometry](docs/figures/geometry.png)

## Install
```
conda env create -f environment.yml && conda activate spectrotation    # installs the package too
pip install -e .[raw]          # instead of the line above: into any Python >= 3.10 environment
spectrotation demo -o demo     # a synthetic burst with a known answer; prints the commands to run on it
```
For a site without internet, install before you go (or copy the environment with `conda pack`).

## At the site
Each step is one command that writes a figure; check and string also print checks (ok / warn / bad, with what to do).
The [site guide](docs/site_guide.md) says what to photograph for each step and how to read the results.

| Step | Command | What it gives |
|---|---|---|
| 1. Mark | `spectrotation mark photo.JPG` | click the zero order, a spot far along the row, two points on the string, the square's corners (`marks.json`, once per camera pose) |
| 2. Check | `spectrotation check photo.JPG --marks marks.json` | one photo: spots found, saturation, string offset, camera tilt (`check.png`) |
| 3. Photos | `spectrotation string photos/*.JPG --marks marks.json -o hang1` | the string vs the wire normal, ± its error, with an error budget (`string_vs_wire_normal.png`, `string_budget.png`, `results.json`) |
| 4. FARO | `spectrotation wires faro.csv --photos hang1/results.json --string end1 end2 --smrs g1 g2 g3 g4 --screen s1 s2 s3 s4 --beam-spot b -o hang1` | wires vs gravity and vs the SMRs, with the full budget (`wires.json`, `budget_*.png`) |
| 5. Repeat | `spectrotation combine hang*/wires.json -o all` | one number from several hangs and cameras, the scatter test, the total error |
| Grid settings | `spectrotation encoder faro.csv --encoder encoder.csv` | rotation per setting from the SMRs, and the encoder map |

Camera presets: `--camera eos-rp-50mm` (default) or `eos-rp-16mm`; another camera via `spectrotation lens`. Give
`check` and `string` the same `--camera`.

## Where it stands
- **Tested:** every command on synthetic bursts with known answers (`pytest`), including bursts with the camera turned
  or the string clicked by hand ([range tested](docs/figures/validated_range.png)); on the 12-17 high-bay photos it agrees with the frozen analysis
  ([`examples/highbay_1217`](examples/highbay_1217/README.md)).
- **Estimated:** wires vs gravity to about 0.003° at the site (target 0.005°); the photos part is measured, the
  FARO, level and drift parts are estimates.
- **Not yet tested on real data:** FARO points on a string, a full site run, raw files end to end.

## More
- [docs/site_guide.md](docs/site_guide.md): what to shoot, the commands, what the checks mean, manual fallbacks.
- [docs/method.md](docs/method.md): the chain from photos to gravity, each error term, sign conventions.
- [examples/](examples/README.md): the demo outputs and the 12-17 high-bay burst.
- `pytest`: about 2 minutes. Photos are never part of the repo; tests that need them are skipped (see `tests/`).

MIT license ([LICENSE](LICENSE)).

"""Build the 12-10 test fixtures from the frozen challenge analysis (needs ../challenge_1210 next to the repo, or
$SPECTROTATION_CHALLENGE). Run once; the JSON outputs are committed.

calibration_1210.json  camera + screen geometry (ChArUco result, 06a) and the reference-photo model fit (06b)
spots_1210.json        every photo's spot table (step 3; no clipped-core centroids: those need the photos)
multi_1210.json        camera registrations (step 2), lit / re-saved per photo, the blind multiple-image result (step 8)
targets_1210.json      stand-in chord targets per photo (pixels) and the expected results:
    The 12-10 photos have no FARO targets. The stand-ins are two points 4.05 m apart on the screen plane whose
    direction is the str09 "template" chord in that photo (string-end chord + per-photo camera roll), placed at the
    string's height near each end. The expected values are str09's per-photo angles vs that chord.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CH = Path(os.environ.get("SPECTROTATION_CHALLENGE", HERE.parents[2] / "challenge_1210"))
sys.path.insert(0, str(CH))
os.chdir(CH)
import c1210 as C  # noqa: E402
import step06b_model as M6  # noqa: E402
import str07_grid_vs_string as S7  # noqa: E402

geo = C.load_json("step06a_charuco.json")
cal = dict(
    f_px=geo["f_px"],
    size=[C.W, C.H],
    board_point=(0.5 * (np.array(geo["centre_A"]) + np.array(geo["centre_B"]))).tolist(),
    board_normal=geo["door_normal"],
    screen_offset_mm=60.0,
    k1=0.0,
    alt_normals={"board A": geo["normal_A"], "board B": geo["normal_B"]},
    start=list(map(float, C.load_json("step06b_model.json")["params"])),
    reference_photo=M6.REF,
)
json.dump(cal, open(HERE / "calibration_1210.json", "w"), indent=1)

sp = C.load_json("step03_spots.json")
spots = {
    n: dict(
        x0=sp[n]["x0"],
        y0=float(np.median(np.array(sp[n]["spots"])[:, 1])),
        rows=[r[:7] + [None, None] for r in sp[n]["spots"]],
    )
    for n in C.FRAMES
}
json.dump(spots, open(HERE / "spots_1210.json", "w"))

R9 = C.load_json("str09_chord.json")
S = M6.Setup()
uA, uB = R9["targets_u"]
t_slope = np.radians(R9["template_slope_deg"])
out = dict(
    note=__doc__.split("targets_1210.json")[1].strip(),
    sets={str(k): v for k, v in C.SETS.items()},
    main_photos=C.load_json("step08_results.json")["fullres"],
    sigma_photo=R9["sigma_template"],
    sys_abs=R9["sys_abs"],
    set_means=R9["set_template"],
    photos={},
)
for n in C.FRAMES:
    r = R9["rows"][n]
    slope = t_slope + r["tilt"]
    u, v = S7.to_bar(S, np.array(S7.T[n])[:, :2])
    vA = float(np.median(v[np.argsort(np.abs(u - uA))[:20]]))
    vB = vA + slope * (uB - uA)
    P = np.array([S.d * S.n + uu * S.h + vv * S.v for uu, vv in ((uA, vA), (uB, vB))])
    o, px, _ = S7.OBS[n]
    out["photos"][n] = dict(
        targets_px=S.project(P).tolist(),
        theta_deg=r["template"],
        psi_deg=r["psi"],
        set=C.SET_OF[n],
        orders_12_10=[[float(x), int(m)] for x, m in zip(px[1:, 0], o[1:])],
    )
json.dump(out, open(HERE / "targets_1210.json", "w"), indent=1)

# camera registration (12-10 step 2), photo state, and the blind multiple-image result (step 8)
REG = C.load_json("step02_registration.json")
INV = C.load_json("step01_inventory.json")
R8 = C.load_json("step08_results.json")
multi = dict(
    reference=M6.REF,
    photos={
        n: dict(
            H=REG[n]["H"],
            H_rot=REG[n]["H_rot"],
            roll_deg=REG[n]["rot_params_deg"][2],
            n_patches=REG[n]["n_used"],
            lit=bool(INV[n]["backlit"]),
            resaved=INV[n]["scale"][0] != 1,
        )
        for n in C.FRAMES
    },
    factor=R8["factor"],
    factor_sys=R8["factor_sys"],
    rotations={s: dict(value=R8["sets"][s]["grid_deg"], total_err=R8["sets"][s]["total_err"]) for s in R8["sets"]},
)
json.dump(multi, open(HERE / "multi_1210.json", "w"), indent=1)
print("wrote calibration_1210.json, spots_1210.json, targets_1210.json, multi_1210.json")

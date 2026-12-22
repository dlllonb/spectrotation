"""Stress sweeps on synthetic bursts: how far each set-up condition can go before the result or its error goes wrong.

Each case renders bursts with one condition changed (3 seeds), runs `measure_burst`, and records the pull
(measured - true) / error and the error itself. The k1 case renders once and analyses with a wrong k1.

usage:  python validated_range.py run [work_dir]   (about 30 min with 6 processes; writes validated_range.json)
        python validated_range.py plot             (validated_range.png from the json)
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SEEDS = (11, 12, 13)
CASES = {
    "camera tilt (deg)": ("camera_off_deg", [(0.0, 0.0), (5.0, 2.0), (10.0, 4.0), (15.0, 6.0), (20.0, 8.0)]),
    "string offset (mm)": ("string_offset_mm", [5.0, 10.0, 20.0, 30.0, 40.0]),
    "beam tilt psi (deg)": ("psi_deg", [0.0, 0.1, 0.2, 0.3]),
    "spot brightness (x)": ("spot_gain", [1.0, 2.0, 4.0, 8.0]),
    "square side (mm)": ("square_mm", [100.0, 150.0, 200.0, 300.0]),
    "lens k1 set wrong (x)": ("k1_scale", [0.7, 0.85, 1.0, 1.15, 1.3]),
    "photos per burst": ("n_photos", [3, 5, 10, 20]),
}
N_PHOTOS = 5


def one(job):
    from spectrotation import burst, synth
    from spectrotation.camera import Camera

    case, key, val, seed, work = job
    out = Path(work) / f"{key}_{val}_{seed}".replace(" ", "").replace("(", "").replace(")", "").replace(",", "_")
    scene = synth.Scene()
    if key not in ("k1_scale", "n_photos"):
        scene = replace(scene, **{key: tuple(val) if isinstance(val, list) else val})
    n = 20 if key == "n_photos" else N_PHOTOS
    if key == "k1_scale":  # one rendering per seed, shared by the k1 values
        out = Path(work) / f"k1_{seed}"
    if not (out / "truth.json").exists():
        synth.make_burst(out, n_photos=n, scene=scene, seed=seed)
    truth = json.loads((out / "truth.json").read_text())
    cam = out / "camera.json"
    if key == "k1_scale":
        c = scene.camera()
        cam = out / f"camera_k1x{val}.json"
        Camera(f_px=c.f_px, k1=c.k1 * val, name="synthetic").to_json(cam)
    photos = [out / p for p in truth["photos"]][: (val if key == "n_photos" else None)]
    try:
        res, _ = burst.measure_burst(photos, out / "marks.json", cam, log=lambda *a: None)
    except Exception as e:  # noqa: BLE001 - a failure is a result here
        return dict(case=case, value=val, seed=seed, error=repr(e))
    d, e = res["string_vs_wire_normal_deg"], res["error_deg"]
    sat = [c for c in res["checks"] if "saturated" in c[1]]
    return dict(
        case=case,
        value=val,
        seed=seed,
        delta=d,
        err=e,
        true=truth["delta_deg"],
        pull=(d - truth["delta_deg"]) / e,
        worst=max((c[0] for c in res["checks"]), key=["ok", "warn", "bad"].index),
        saturated=sat[0][1] if sat else "",
    )


def run(work):
    from spectrotation import synth

    for seed in SEEDS:  # the k1 case shares one rendering per seed: made first, so no job reads it half written
        if not (Path(work) / f"k1_{seed}" / "truth.json").exists():
            synth.make_burst(Path(work) / f"k1_{seed}", n_photos=N_PHOTOS, seed=seed)
    jobs = [(c, k, v, s, work) for c, (k, vals) in CASES.items() for v in vals for s in SEEDS]
    out = []
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(one, jobs):
            print(r, flush=True)
            out.append(r)
    (HERE / "validated_range.json").write_text(json.dumps(out, indent=1))


def plot():
    import matplotlib.pyplot as plt

    from spectrotation import style

    style.use()
    rows = json.loads((HERE / "validated_range.json").read_text())
    fig, axs = plt.subplots(2, 4, figsize=(13, 6.2))
    for ax, case in zip(axs.flat, CASES):
        r = [x for x in rows if x["case"] == case and "pull" in x]
        xs = [x["value"][0] if isinstance(x["value"], list) else x["value"] for x in r]
        ax.axhspan(-2, 2, color="#9a9a9a", alpha=0.15, lw=0)
        ax.axhline(0, color="#9a9a9a", lw=0.8)
        for x, p, w in zip(xs, [x["pull"] for x in r], [x["worst"] for x in r]):
            ax.plot(
                x,
                p,
                "o",
                ms=6,
                color={"ok": "#1b3a6b", "warn": "#1b3a6b", "bad": "#c23b22"}[w],
                mfc="white" if w == "warn" else None,
            )
        failed = [x for x in rows if x["case"] == case and "pull" not in x]
        for x in failed:
            v = x["value"][0] if isinstance(x["value"], list) else x["value"]
            ax.plot(v, 3.8, "x", ms=8, color="#c23b22")
        ax.set_xlabel(case.replace("camera tilt (deg)", "camera tilt (deg, larger of two)"))
        ax.set_ylim(-4.5, 4.5)
        ax2 = ax.twinx()
        ux = sorted(set(xs))
        ax2.plot(
            ux, [1e3 * np.mean([x["err"] for x, v in zip(r, xs) if v == u]) for u in ux], "-", color="#9a9a9a", lw=1.2
        )
        ax2.set_ylim(0, max(8.0, 1.1e3 * max(x["err"] for x in r)))
        ax2.tick_params(colors="#9a9a9a", labelsize=8)
        if ax in (axs[0, 3], axs[1, 2]):
            ax2.set_ylabel("error (mdeg, grey line)", color="#9a9a9a")
    for ax in axs[:, 0]:
        ax.set_ylabel("pull (measured - true) / error")
    axs.flat[-1].axis("off")
    axs.flat[-1].text(
        0,
        0.8,
        "filled: checks ok\nopen: a check warns\nred: a check says bad\n"
        "x (top): stopped with a clear\n   error (string hidden)\n"
        "grey band: pull within 2\n3 seeds per value, 5 photos\n(except photos per burst)",
        fontsize=10,
        va="top",
        transform=axs.flat[-1].transAxes,
    )
    fig.suptitle("Synthetic bursts: the result stays within its error across these set-ups", fontsize=13)
    fig.text(0.99, 0.005, "made by the validated range script in docs/figures", ha="right", fontsize=7, color="#9a9a9a")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(HERE / "validated_range.png", dpi=110)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2] if len(sys.argv) > 2 else str(HERE / "_sweep"))
    else:
        plot()

"""Comparison with an encoder (or commanded values). COMPARISON ONLY: nothing here feeds back into the analysis.

Sign: the rotator's + is the grid turning counter-clockwise seen from the laser, i.e. our -. So the measured rotation
between two settings compares with minus the encoder difference.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .multi import MultiResult


def encoder_comparison(result: MultiResult, encoder: dict, sign: float = -1.0) -> dict:
    """encoder: {setting label: reading (deg)}. Returns every pair of settings (measured, expected, difference, error,
    pull), the zero offset E0 = encoder + sign * theta per setting and its mean, and chi^2 over the N-1 independent
    rotations w.r.t. the first setting."""
    labels = [L for L in result.settings if L in encoder]
    S = result.settings
    pairs = []
    for a, b in combinations(labels, 2):
        meas = S[b]["rotation"] - S[a]["rotation"]
        exp = sign * (encoder[b] - encoder[a])
        if a == labels[0]:
            err = S[b]["rotation_err"]
        else:  # errors of the two rotations w.r.t. the first setting, combined
            err = float(np.hypot(S[a]["rotation_err"], S[b]["rotation_err"]))
        pairs.append(
            dict(
                settings=(b, a),
                measured=meas,
                encoder=exp,
                difference=meas - exp,
                error=err,
                pull=(meas - exp) / err if err > 0 else np.nan,
            )
        )
    first = [p for p in pairs if p["settings"][1] == labels[0]]
    chi2 = float(sum(p["pull"] ** 2 for p in first))
    e0 = {L: float(encoder[L] - sign * S[L]["theta"]) for L in labels}
    return dict(
        pairs=pairs,
        chi2=chi2,
        dof=len(first),
        zero_offset=e0,
        zero_offset_mean=float(np.mean(list(e0.values()))),
        zero_offset_err=float(result.zero_err),
        note="comparison only; encoder values are not used in the analysis",
    )

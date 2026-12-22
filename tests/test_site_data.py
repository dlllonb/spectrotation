"""On the 12-17 high-bay photos (skipped unless SPECTROTATION_DATA_1217 points at the folder holding cam50mm/).

Regression values come from this package on the same photos. They agree with the frozen 12-17 analysis:
50b string vs wire normal +0.0158 +- 0.0022 deg (frozen: 0.0162 +- 0.0038, signed there as string minus row, with
screen-curvature and view-angle terms the package leaves to the site budget); 50c beam tilt psi 0.079 +- 0.026 deg
(frozen 0.072 +- 0.027)."""

import os
from pathlib import Path

import pytest

from spectrotation import burst

DATA = os.environ.get("SPECTROTATION_DATA_1217")
FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def highbay():
    if not DATA or not (Path(DATA) / "cam50mm").is_dir():
        pytest.skip("12-17 photos not available (set SPECTROTATION_DATA_1217)")
    return Path(DATA) / "cam50mm"


def _paths(folder, first, last):
    return [str(folder / f"IMG_{n}.JPG") for n in range(first, last + 1)]


def test_50b_string_vs_wire_normal(highbay):
    res, _ = burst.measure_burst(_paths(highbay, 8097, 8106), str(FIX / "marks_50b_1217.json"), "eos-rp-50mm")
    assert res["string_vs_wire_normal_deg"] == pytest.approx(0.01585, abs=2e-4)
    assert res["error_deg"] == pytest.approx(0.0022, abs=2e-4)


def test_50c_row_only_psi(highbay):
    res, _ = burst.measure_burst(_paths(highbay, 8107, 8116), str(FIX / "marks_50c_1217.json"), "eos-rp-50mm")
    assert res["psi_deg"] == pytest.approx(0.0793, abs=0.002)
    assert abs(res["psi_deg"] - 0.0718) < res["psi_err_deg"]  # the frozen 12-17 value, same photos
    assert not [c for c in res["checks"] if c[0] == "bad"]

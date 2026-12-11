import os
from pathlib import Path

import pytest

DATA = os.environ.get("SPECTROTATION_DATA")


@pytest.fixture
def data_dir():
    """Folder with the 12-10 photos; tests that need it are skipped when SPECTROTATION_DATA isn't set."""
    if not DATA or not Path(DATA).is_dir():
        pytest.skip("photos not available (set SPECTROTATION_DATA)")
    return Path(DATA)


@pytest.fixture
def fixtures():
    return Path(__file__).parent / "fixtures"

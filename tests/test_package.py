import matplotlib

import spectrotation
from spectrotation import style
from spectrotation.__main__ import main


def test_version():
    assert spectrotation.__version__


def test_cli_help(capsys):
    assert main([]) == 0
    assert "spectrotation" in capsys.readouterr().out


def test_style_applies():
    with style.context():
        assert matplotlib.rcParams["xtick.direction"] == "in"
        assert matplotlib.rcParams["savefig.dpi"] == 300

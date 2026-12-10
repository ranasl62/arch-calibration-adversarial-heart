from arch import __version__
from arch.cli import main


def test_version():
    assert __version__ == "0.1.0"


def test_smoke_cli():
    assert main(["smoke"]) == 0

"""Test the ``swiftsnap`` command line tool."""

import pytest
from swiftsimio import load
from swiftsimio.swiftsnap import swiftsnap


def test_swiftsnap(cosmological_volume_only_single_local, monkeypatch, capsys):
    """Check that the default output includes the scale factor and redshift."""
    metadata = load(cosmological_volume_only_single_local).metadata
    monkeypatch.setattr(
        "sys.argv", ["swiftsnap", cosmological_volume_only_single_local]
    )
    swiftsnap()
    assert (
        f"z={metadata.redshift:.4g}, a={metadata.scale_factor:.4g}"
        in capsys.readouterr().out
    )


@pytest.mark.parametrize("flag, name", (("-r", "redshift"), ("-a", "scale_factor")))
def test_swiftsnap_single_value(
    flag, name, cosmological_volume_only_single_local, monkeypatch, capsys
):
    """Check that we can print only the redshift or scale factor."""
    metadata = load(cosmological_volume_only_single_local).metadata
    monkeypatch.setattr(
        "sys.argv", ["swiftsnap", flag, cosmological_volume_only_single_local]
    )
    with pytest.raises(SystemExit) as exit_info:
        swiftsnap()
    assert exit_info.value.code == 0
    assert capsys.readouterr().out == f"{getattr(metadata, name):.4g}\n"

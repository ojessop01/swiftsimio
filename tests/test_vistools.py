"""Tests the utilities for the visualisation tools."""

from swiftsimio.visualisation.tools.cmaps import (
    LinearSegmentedCmap2D,
    LinearSegmentedCmap2DHSV,
)
import numpy as np
import pytest
from swiftsimio.visualisation._vistools import _get_projection_field
from swiftsimio import load


@pytest.mark.parametrize("cmap_type", (LinearSegmentedCmap2D, LinearSegmentedCmap2DHSV))
def test_2d_axis_order(cmap_type):
    """Check that we get the color that was placed at the given coordinates."""
    colors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    coordinates = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    cmap = cmap_type(colors=colors, coordinates=coordinates)
    horizontal, vertical = np.array(coordinates).T
    assert np.allclose(cmap(horizontal, vertical)[:, :3], colors, atol=1e-3)


def test_basic_linear_2d():
    """Just check that we don't crash when creating a 2D color map."""
    x = LinearSegmentedCmap2D(
        colors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
        coordinates=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    )

    x.color_map_grid

    return


def test_apply_to_data_2d():
    """Just check that we don't crash when creating a non-linear 2D color map."""
    bower = LinearSegmentedCmap2D(
        colors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
        coordinates=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    )

    bower_hsv = LinearSegmentedCmap2DHSV(
        colors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
        coordinates=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    )

    def vertical_func(x: np.array) -> np.array:
        """Sample function to applied vertically."""
        return abs(1.0 - 2.0 * x)

    def horizontal_func(y: np.array) -> np.array:
        """Sample function applied horizontally."""
        return y**2

    raster_at = np.linspace(0, 1, 1024)

    x, y = np.meshgrid(horizontal_func(raster_at), vertical_func(raster_at))

    bower(x, y)
    bower_hsv(x, y)

    return


def test_get_projection_field(cosmological_volume_only_single):
    """
    Check that we get the data that we asked for.

    Covers both regular field and namedcolumn cases.
    """
    sd = load(cosmological_volume_only_single)
    expected_dataset = sd.gas.masses
    obtained_dataset = _get_projection_field(sd.gas, "masses")
    assert np.allclose(expected_dataset, obtained_dataset)
    expected_namedcolumn = sd.gas.element_mass_fractions.carbon
    obtained_namedcolumn = _get_projection_field(
        sd.gas, "element_mass_fractions.carbon"
    )
    assert np.allclose(expected_namedcolumn, obtained_namedcolumn)
